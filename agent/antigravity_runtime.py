"""Dedicated Hermes turn runtime backed by the Antigravity app-server (``agy acp``).

``api_mode == "antigravity_app_server"``: Hermes keeps one ``agy acp`` child per (agent,
cwd) pair and one ACP session per Hermes session, then hands each turn to
``AntigravityAppServerSession.run_turn``. Mirrors ``agent/codex_runtime.py``'s contract — a
single dict return that ``agent/conversation_loop.py`` finalises exactly like the chat path —
and ``agent/antigravity_acp_runtime.py``'s storage/interrupt conventions, so the two
Antigravity runtimes stay interchangeable at the seam level.

What Hermes still owns on this runtime (the agent loop lives in agy): the transcript, the
session→ACP-session binding for resume across restarts, the approval bridge, interrupts, and
the post-turn hooks (output transform, persistence, memory/skill counters).
"""

from __future__ import annotations

import logging
import os
import shutil
from contextlib import suppress
from typing import Any, Optional

from agent.transports.antigravity_app_server import AcpError
from agent.transports.antigravity_app_server_session import (
    AntigravityAppServerSession,
    TurnResult,
)

logger = logging.getLogger(__name__)

#: ``model_config`` key holding the ACP session id used for ``session/resume``.
ANTIGRAVITY_SESSION_ID_KEY = "antigravity_app_server_session_id"

_RESUME_NOTICE = "Antigravity session could not be resumed; starting a new one."

#: Hermes approval choices that mean "let it run".
_ALLOWING_CHOICES = frozenset({"once", "session", "always"})


# ── session binding ──────────────────────────────────────────────────────────────────────
def _stored_session_id(agent: Any) -> Optional[str]:
    db = getattr(agent, "_session_db", None)
    session_id = getattr(agent, "session_id", None)
    if db is None or not session_id:
        return None
    try:
        from agent.agent_init_session import agent_interface

        store = agent_interface(agent)
        getter = (
            store.sessions.get_model_config_value
            if store is not None
            else db.get_session_model_config_value
        )
        value = getter(session_id, ANTIGRAVITY_SESSION_ID_KEY)
        return value if isinstance(value, str) and value.strip() else None
    except Exception:
        logger.debug("failed to read stored %s", ANTIGRAVITY_SESSION_ID_KEY, exc_info=True)
        return None


def _store_session_id(agent: Any, acp_session_id: Optional[str]) -> None:
    db = getattr(agent, "_session_db", None)
    session_id = getattr(agent, "session_id", None)
    if db is None or not session_id:
        return
    try:
        from agent.agent_init_session import agent_interface

        store = agent_interface(agent)
        patcher = (
            store.sessions.patch_model_config
            if store is not None
            else db.patch_session_model_config
        )
        patcher(session_id, {ANTIGRAVITY_SESSION_ID_KEY: acp_session_id})
    except Exception:
        logger.warning("%s could not be stored on the session row", ANTIGRAVITY_SESSION_ID_KEY, exc_info=True)


def close_antigravity_app_server(agent: Any) -> None:
    """Close the ACP session + child process if this agent owns one."""
    session = getattr(agent, "_antigravity_app_server_session", None)
    if session is not None:
        agent._antigravity_app_server_session = None
        with suppress(Exception):
            session.close()


# ── resolution ──────────────────────────────────────────────────────────────────────────
def _resolve_cwd(agent: Any) -> str:
    for attr in ("antigravity_workspace_dir", "workspace_dir"):
        value = getattr(agent, attr, None)
        if isinstance(value, str) and value.strip():
            return os.path.realpath(value.strip())
    with suppress(Exception):
        from hermes_cli.config import load_config

        model_cfg = (load_config() or {}).get("model")
        if isinstance(model_cfg, dict):
            workspace = model_cfg.get("antigravity_workspace")
            if isinstance(workspace, str) and workspace.strip():
                return os.path.realpath(workspace.strip())
    with suppress(Exception):
        from agent.runtime_cwd import resolve_agent_cwd

        cwd = resolve_agent_cwd()
        if cwd:
            return os.path.realpath(cwd)
    value = getattr(agent, "cwd", None)
    if isinstance(value, str) and value.strip():
        return os.path.realpath(value.strip())
    return os.path.realpath(os.getcwd())


def _resolve_agy_bin(agent: Any) -> str:
    explicit = (
        getattr(agent, "antigravity_agy_bin", None)
        or os.environ.get("HERMES_ANTIGRAVITY_AGY_BIN")
    )
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    with suppress(Exception):
        from hermes_cli.config import load_config

        model_cfg = (load_config() or {}).get("model")
        if isinstance(model_cfg, dict):
            configured = model_cfg.get("antigravity_bin")
            if isinstance(configured, str) and configured.strip():
                return configured.strip()
    return shutil.which("agy") or os.path.expanduser("~/.local/bin/agy")


def _ensure_session(agent: Any) -> AntigravityAppServerSession:
    """One ACP session per (Hermes session, cwd); reused across turns."""
    cwd = _resolve_cwd(agent)
    hermes_sid = str(getattr(agent, "session_id", None) or "")
    existing = getattr(agent, "_antigravity_app_server_session", None)
    if existing is not None:
        if existing.hermes_session_id == hermes_sid and existing.cwd == cwd:
            return existing
        close_antigravity_app_server(agent)

    session = AntigravityAppServerSession(
        agy_bin=_resolve_agy_bin(agent),
        cwd=cwd,
        model=getattr(agent, "model", None),
        effort=_reasoning_effort(agent),
        resume_session_id=_stored_session_id(agent),
        hermes_session_id=hermes_sid,
        on_event=_make_event_bridge(agent),
        approval_callback=_make_approval_handler(agent),
    )
    agent._antigravity_app_server_session = session
    return session


_AGY_EFFORT_LEVELS = frozenset({"none", "low", "medium", "high", "xhigh", "max"})


def _reasoning_effort(agent: Any) -> Optional[str]:
    """agy takes effort as ``session/set_config_option``; ``none`` is agy's own off value.

    ``none``/``false``/``disabled`` and ``enabled: False`` map to ``"none"`` (send it — omitting
    the option leaves agy's default thinking on). ``minimal`` (Hermes-only) folds to ``low``.
    """
    config = getattr(agent, "reasoning_config", None)
    if not isinstance(config, dict):
        return None
    effort = config.get("effort")
    level = effort.strip().lower() if isinstance(effort, str) else ""
    if level in {"none", "false", "disabled"} or (not level and config.get("enabled") is False):
        return "none"
    if level == "minimal":
        return "low"
    if level in _AGY_EFFORT_LEVELS:
        return level
    return None


# ── bridges ─────────────────────────────────────────────────────────────────────────────
def _make_approval_handler(agent: Any) -> Any:
    """``session/request_permission`` → the shared Hermes approval prompt (fail-closed)."""

    def handle(params: dict[str, Any]) -> bool:
        tool_call = params.get("toolCall")
        tool_call = tool_call if isinstance(tool_call, dict) else {}
        title = str(tool_call.get("title") or "").strip() or "Antigravity requests a tool action"
        raw_input = tool_call.get("rawInput")
        detail = ", ".join(sorted(raw_input)) if isinstance(raw_input, dict) else ""

        with suppress(Exception):
            from approval.gate import is_approval_bypass_active

            if is_approval_bypass_active():
                return True

        callback = None
        with suppress(Exception):
            from approval.context import _no_user_can_answer
            from tools.terminal_tool import _get_approval_callback

            if not _no_user_can_answer():
                callback = _get_approval_callback()
        if callback is None:
            # No surface can answer (cron, headless, gateway without a prompt): deny.
            return False

        try:
            choice = callback(title, f"Antigravity requests: {detail or title}", allow_permanent=False)
        except Exception:
            logger.exception("antigravity approval callback raised; failing closed")
            return False
        return str(choice or "").strip().lower() in _ALLOWING_CHOICES

    return handle


def _make_event_bridge(agent: Any) -> Any:
    """Forward streamed text deltas to the agent's display callbacks, best-effort."""
    stream_callback = getattr(agent, "_stream_callback", None)
    interim = getattr(agent, "_emit_interim_assistant_message", None)
    if not callable(stream_callback) and not callable(interim):
        return None

    def bridge(note: dict[str, Any]) -> None:
        raw_params = note.get("params")
        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
        raw_update = params.get("update")
        update: dict[str, Any] = raw_update if isinstance(raw_update, dict) else {}
        kind = str(update.get("sessionUpdate") or "")
        if kind not in {"agent_message_chunk", "agent_thought_chunk"}:
            return
        content = update.get("content")
        text = content.get("text") if isinstance(content, dict) else None
        if not isinstance(text, str) or not text:
            return
        if callable(stream_callback):
            with suppress(Exception):
                stream_callback(text)

    return bridge


# ── turn ────────────────────────────────────────────────────────────────────────────────
def _consume_user_interrupt(agent: Any, active: bool = True) -> tuple[bool, Any]:
    interrupted = bool(active and getattr(agent, "_interrupt_requested", False))
    message = getattr(agent, "_interrupt_message", None) if interrupted else None
    if interrupted:
        with suppress(Exception):
            agent.clear_interrupt()
    return interrupted, message


def _turn_result(
    interrupt: tuple[bool, Any],
    messages: list[dict[str, Any]],
    *,
    api_calls: int,
    completed: bool,
    error: Any,
    final_response: Any,
    **extra: Any,
) -> dict[str, Any]:
    user_interrupted, interrupt_message = interrupt
    return {
        "final_response": final_response,
        "messages": messages,
        "api_calls": api_calls,
        "completed": completed,
        "partial": not completed,
        "interrupted": user_interrupted,
        **({"interrupt_message": interrupt_message} if interrupt_message else {}),
        "error": error,
        **extra,
    }


def _persist_projected_messages(
    agent: Any, turn: TurnResult, messages: list[dict[str, Any]], *, final_text: Any = None
) -> bool:
    """Append the projected tool rows AND the assistant reply that ends the turn.

    A text-only turn projects no messages at all (the reply accumulates as deltas), so the
    final assistant row is added here — otherwise the transcript loses the answer while the
    live stream showed it.
    """
    rows = list(turn.projected_messages)
    if isinstance(final_text, str) and final_text.strip():
        rows.append({"role": "assistant", "content": final_text})
    if not rows:
        return False
    try:
        from agent.message_metadata import append_message

        for message in rows:
            append_message(messages, message)
    except Exception:
        messages.extend(rows)
    db = getattr(agent, "_session_db", None)
    flush = getattr(agent, "_flush_messages_to_session_db", None)
    if db is None or not callable(flush):
        return False
    try:
        return flush(messages) is True
    except Exception:
        logger.warning("antigravity app-server projected-message flush failed", exc_info=True)
        return False


def run_antigravity_app_server_turn(
    agent: Any,
    *,
    user_message: str,
    original_user_message: Any,
    messages: list[dict[str, Any]],
    effective_task_id: str = "",
    should_review_memory: bool = False,
    turn_id: Any = None,
    stream_callback: Any = None,
) -> dict[str, Any]:
    """Execute one complete turn through the Antigravity app-server runtime."""
    _ = (original_user_message, effective_task_id, should_review_memory)
    session = _ensure_session(agent)
    try:
        try:
            session.ensure_started()
        except AcpError as exc:
            # A stored ACP session that agy no longer has: drop the binding and start fresh.
            logger.warning("%s (%s)", _RESUME_NOTICE, exc)
            _store_session_id(agent, None)
            emit = getattr(agent, "_emit_diagnostic_status", None)
            if callable(emit):
                with suppress(Exception):
                    emit(_RESUME_NOTICE)
            close_antigravity_app_server(agent)
            session = _ensure_session(agent)
            session.ensure_started()

        turn = session.run_turn(
            str(user_message),
            interrupt_check=lambda: bool(getattr(agent, "_interrupt_requested", False)),
        )
    except Exception as exc:
        logger.exception("antigravity app-server turn failed")
        close_antigravity_app_server(agent)
        return _turn_result(
            _consume_user_interrupt(agent),
            messages,
            api_calls=0,
            completed=False,
            error=str(exc),
            final_response=f"Antigravity turn failed: {exc}",
        )

    interrupt = _consume_user_interrupt(agent, turn.cancelled)

    final_response = turn.final_text
    reply_extra: dict[str, Any] = {}
    if turn.final_text and not turn.cancelled:
        with suppress(Exception):
            from agent.turn_finalizer import apply_llm_output_transform, public_pre_transform

            final_response, transformed, pre_transform = apply_llm_output_transform(
                agent, turn.final_text, turn_id=turn_id
            )
            if transformed:
                for row in reversed(turn.projected_messages):
                    if row.get("role") == "assistant" and row.get("content") == turn.final_text:
                        row["content"] = final_response
                        break
            reply_extra = {
                "response_transformed": transformed,
                "pre_transform_response": public_pre_transform(agent, pre_transform),
            }

    persisted = _persist_projected_messages(
        agent, turn, messages, final_text=None if turn.cancelled else final_response
    )
    if persisted and turn.session_id:
        _store_session_id(agent, turn.session_id)

    return _turn_result(
        interrupt,
        messages,
        api_calls=1,
        completed=turn.ok,
        error=turn.error,
        final_response=final_response,
        agent_persisted=persisted,
        antigravity_session_id=turn.session_id,
        antigravity_usage=turn.usage,
        **reply_extra,
    )
