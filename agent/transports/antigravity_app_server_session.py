"""One Antigravity app-server and the ACP sessions it hosts.

``agy acp`` is a long-lived peer: ``initialize`` once, then ``session/new`` (or
``session/resume``) per conversation — verified against 1.5.30, where two ``session/new``
calls on one process return two ids and ``sessionCapabilities`` advertises
``resume`` / ``close`` / ``load`` / ``list``. So the runtime mirrors Codex's app-server
shape: one process per Hermes profile, one ACP session per Hermes session.

A turn is ``session/prompt`` (a *request*: it returns ``stopReason`` + ``usage`` when the turn
ends) while the agent streams ``session/update`` notifications and may ask the client for
permission mid-turn. That is exactly the blocking-with-callbacks shape
``agent/transports/codex_app_server_session.py`` drives, so the loop here follows the same
priorities: interrupt first, then liveness, then answer agent requests (approvals block the
agent), then absorb one notification.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from agent.transports.antigravity_app_server import (
    AcpError,
    AcpTransportError,
    AntigravityAppServerClient,
)
from agent.transports.antigravity_event_projector import AntigravityEventProjector

logger = logging.getLogger(__name__)

#: Levels agy accepts in ``session/set_config_option`` for thinking effort.
EFFORT_CONFIG_ID = "reasoning_effort"

#: Permission option kinds, in the order we prefer them.
_ALLOW_KINDS = ("allow_once", "allow_always")
_REJECT_KINDS = ("reject_once", "reject_always")


@dataclass(slots=True)
class TurnResult:
    """Outcome of one ``session/prompt``."""

    session_id: Optional[str] = None
    stop_reason: Optional[str] = None
    final_text: Optional[str] = None
    thought: str = ""
    projected_messages: list[dict[str, Any]] = field(default_factory=list)
    tool_iterations: int = 0
    usage: dict[str, Any] = field(default_factory=dict)
    cancelled: bool = False
    error: Optional[str] = None
    submitted_prompt: str = ""

    @property
    def ok(self) -> bool:
        return self.error is None and not self.cancelled


def _prompt_parts(prompt: Any) -> tuple[list[dict[str, Any]], str]:
    """``str`` → one ACP text block; a list is passed through. Also returns the echoed text."""
    if isinstance(prompt, str):
        return [{"type": "text", "text": prompt}], prompt
    if isinstance(prompt, (list, tuple)):
        parts = [dict(part) for part in prompt if isinstance(part, dict)]
        echoed = "\n".join(
            str(part.get("text") or "") for part in parts if part.get("type") == "text"
        ).strip()
        return parts, echoed
    return [{"type": "text", "text": str(prompt)}], str(prompt)


class AntigravityAppServerSession:
    """Owns the ``agy acp`` child for one Hermes session (or profile, when shared)."""

    def __init__(
        self,
        *,
        agy_bin: str = "agy",
        extra_args: Optional[list[str]] = None,
        cwd: Optional[str] = None,
        model: Optional[str] = None,
        effort: Optional[str] = None,
        mcp_servers: Optional[list[dict[str, Any]]] = None,
        resume_session_id: Optional[str] = None,
        hermes_session_id: Optional[str] = None,
        on_event: Optional[Callable[[dict[str, Any]], None]] = None,
        approval_callback: Optional[Callable[[dict[str, Any]], bool]] = None,
        client_factory: Optional[Callable[..., AntigravityAppServerClient]] = None,
        client: Optional[AntigravityAppServerClient] = None,
    ) -> None:
        self._agy_bin = agy_bin
        self._extra_args = list(extra_args or ())
        self._cwd = cwd
        self._model = model
        self._effort = effort
        self._mcp_servers = list(mcp_servers or ())
        self._resume_session_id = resume_session_id
        self.hermes_session_id = hermes_session_id
        self._on_event = on_event
        self._approval_callback = approval_callback
        self._client_factory = client_factory or (lambda **kw: AntigravityAppServerClient(**kw))
        self._client: Optional[AntigravityAppServerClient] = client

        self._session_id: Optional[str] = None
        self._start_lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._closed = False
        self._turn_lock = threading.Lock()
        self._model_applied: Optional[str] = None
        self._effort_applied: Optional[str] = None

    # ── lifecycle ─────────────────────────────────────────────────────────────────────
    @property
    def session_id(self) -> Optional[str]:
        return self._session_id

    @property
    def cwd(self) -> Optional[str]:
        """Working directory this session was opened in (the runtime reuses by cwd)."""
        return self._cwd

    def ensure_started(self) -> str:
        """Spawn + initialize + ``session/new|resume`` (idempotent); returns the ACP session id."""
        with self._start_lock:
            if self._session_id:
                return self._session_id
            if self._closed:
                raise AcpTransportError(message="antigravity session is closed")
            if self._client is None:
                self._client = self._client_factory(
                    agy_bin=self._agy_bin, extra_args=self._extra_args, cwd=self._cwd
                )
            # No optional client capabilities: agy keeps its own shell/fs tools, so we are never
            # obliged to serve fs/* or terminal/*. The only client-side duty left is approvals.
            # ``initialize`` is per process, not per session: a shared client is already handshaken.
            if not self._client.initialized:
                self._client.initialize(capabilities={})

            if self._resume_session_id:
                wanted, self._resume_session_id = self._resume_session_id, None
                result = self._client.request(
                    "session/resume", {"sessionId": wanted, "cwd": self._cwd or ""}, timeout=30
                )
                session_id = str(result.get("sessionId") or wanted)
                logger.info("antigravity acp session resumed: %s", session_id[:8])
            else:
                params: dict[str, Any] = {"cwd": self._cwd or "", "mcpServers": self._mcp_servers}
                result = self._client.request("session/new", params, timeout=30)
                session_id = str(result.get("sessionId") or "").strip()
                if not session_id:
                    raise AcpError(
                        code=-32603,
                        message=f"session/new returned no sessionId (keys: {sorted(result.keys())})",
                    )
                logger.info("antigravity acp session started: %s cwd=%s", session_id[:8], self._cwd)

            self._session_id = session_id
            self._apply_model_and_effort()
            return session_id

    def _apply_model_and_effort(self) -> None:
        """Push a Hermes-selected model/effort onto the session (agy stores both per session)."""
        assert self._client is not None and self._session_id
        if self._model and self._model != self._model_applied:
            try:
                self._client.request(
                    "session/set_model", {"sessionId": self._session_id, "modelId": self._model}, timeout=20
                )
                self._model_applied = self._model
            except (AcpError, TimeoutError) as exc:
                # A model name the agent does not offer must not kill the turn: agy keeps its
                # previous choice and the user sees the agent's own default model.
                logger.warning("antigravity set_model(%s) rejected: %s", self._model, exc)
                self._model_applied = self._model  # don't retry every turn
        if self._effort and self._effort != self._effort_applied:
            try:
                self._client.request(
                    "session/set_config_option",
                    {"sessionId": self._session_id, "configId": EFFORT_CONFIG_ID, "value": self._effort},
                    timeout=20,
                )
                self._effort_applied = self._effort
            except (AcpError, TimeoutError) as exc:
                logger.debug("antigravity set_config_option(%s) rejected: %s", self._effort, exc)
                self._effort_applied = self._effort

    def close(self) -> None:
        """Close the ACP session (best effort), then the child process. Idempotent."""
        if self._closed:
            return
        self._closed = True
        client = self._client
        if client is not None and self._session_id:
            with contextlib.suppress(Exception):
                client.request("session/close", {"sessionId": self._session_id}, timeout=5)
        if client is not None:
            client.close()

    def __enter__(self) -> AntigravityAppServerSession:
        self.ensure_started()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ── turn ──────────────────────────────────────────────────────────────────────────
    def request_cancel(self) -> None:
        """Ask the running turn to stop (idempotent, safe from another thread)."""
        self._cancel_event.set()

    def run_turn(
        self,
        prompt: Any,
        *,
        timeout: float = 600.0,
        poll: float = 0.2,
        interrupt_check: Optional[Callable[[], bool]] = None,
    ) -> TurnResult:
        """Send one prompt and drive it to completion, bridging approvals and projecting events."""
        result = TurnResult()
        parts, echoed = _prompt_parts(prompt)
        result.submitted_prompt = echoed
        self._cancel_event.clear()

        with self._turn_lock:  # one turn at a time per ACP session
            try:
                result.session_id = self.ensure_started()
            except (AcpError, TimeoutError, OSError) as exc:
                result.error = f"antigravity session start failed: {exc}"
                return result

            client = self._client
            assert client is not None
            projector = AntigravityEventProjector()

            # ``session/prompt`` blocks until the turn ends, so it runs off-thread while this
            # loop answers the agent's permission requests and absorbs its notifications.
            outcome: dict[str, Any] = {}
            done = threading.Event()

            def run_prompt() -> None:
                try:
                    outcome["reply"] = client.request(
                        "session/prompt",
                        {"sessionId": result.session_id, "prompt": parts},
                        timeout=timeout,
                    )
                except (AcpError, TimeoutError, OSError) as exc:
                    outcome["error"] = exc
                finally:
                    done.set()

            worker = threading.Thread(target=run_prompt, name="agy-acp-prompt", daemon=True)
            worker.start()

            deadline = time.monotonic() + timeout
            while not done.is_set() and time.monotonic() < deadline:
                if self._cancel_event.is_set() or (interrupt_check is not None and interrupt_check()):
                    self._cancel(result)
                    break
                if not client.is_alive():
                    result.error = "antigravity agy process exited during the turn"
                    break
                sreq = client.take_server_request(timeout=0)
                if sreq is not None:
                    self._handle_server_request(sreq)
                    continue
                note = client.take_notification(timeout=poll)
                if note is None:
                    continue
                self._absorb(note, projector, result)

            if not done.is_set():
                if result.error is None and not result.cancelled:
                    result.error = f"antigravity turn timed out after {timeout:.0f}s"
                self._cancel(result)

            worker.join(timeout=5)
            if "error" in outcome and result.error is None and not result.cancelled:
                result.error = f"antigravity turn failed: {outcome['error']}"
            reply = outcome.get("reply") or {}
            result.stop_reason = reply.get("stopReason")
            usage = reply.get("usage")
            if isinstance(usage, dict):
                from agent.transports.antigravity_event_projector import _usage_from

                result.usage.update(_usage_from(usage))
            result.usage.update(projector.usage)
            result.final_text = projector.final_text()
            result.thought = projector.thought
            return result

    def _absorb(self, note: dict[str, Any], projector: AntigravityEventProjector, result: TurnResult) -> None:
        """Fan one notification to the display bridge and the history projector."""
        if self._on_event is not None:
            try:
                self._on_event(note)
            except Exception:  # a UI callback must never break the turn
                logger.debug("antigravity on_event callback raised", exc_info=True)
        projection = projector.project(note)
        if projection.messages:
            result.projected_messages.extend(projection.messages)
        if projection.is_tool_iteration:
            result.tool_iterations += 1
        if projection.usage:
            result.usage.update(projection.usage)

    def _cancel(self, result: TurnResult) -> None:
        """``session/cancel`` is a notification in ACP; the prompt request then returns."""
        client = self._client
        if client is not None and self._session_id:
            with contextlib.suppress(Exception):
                client.notify("session/cancel", {"sessionId": self._session_id})
        result.cancelled = True

    def _handle_server_request(self, sreq: dict[str, Any]) -> None:
        """Answer an agent-initiated request. Approvals fail closed; anything else is refused."""
        client = self._client
        if client is None:
            return
        request_id = sreq.get("id")
        method = str(sreq.get("method") or "")
        raw_params = sreq.get("params")
        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}

        if method != "session/request_permission":
            # We advertise no fs/terminal capabilities, so this is an agent bug or a protocol
            # extension: refuse rather than guess, and let the agent fall back to its own tools.
            client.respond_error(request_id, -32601, f"unsupported client method: {method}")
            return

        approved = False
        if self._approval_callback is not None:
            try:
                approved = self._approval_callback(params) is True
            except Exception:
                logger.exception("antigravity approval callback failed; failing closed")
                approved = False

        options = [o for o in (params.get("options") or []) if isinstance(o, dict)]
        wanted = _ALLOW_KINDS if approved else _REJECT_KINDS
        chosen = next(
            (
                str(option.get("optionId"))
                for kind in wanted
                for option in options
                if option.get("kind") == kind and option.get("optionId")
            ),
            None,
        )
        if chosen is None:
            client.respond_error(request_id, -32602, "no matching permission option offered")
            return
        client.respond(request_id, {"outcome": {"outcome": "selected", "optionId": chosen}})
