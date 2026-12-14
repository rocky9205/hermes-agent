"""Dedicated Antigravity ACP transport and session lifecycle for Hermes core."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

logger = logging.getLogger(__name__)

_INITIALIZE_PARAMS = {
    "protocolVersion": 1,
    "clientCapabilities": {
        "fs": {"readTextFile": False, "writeTextFile": False},
        "terminal": False,
    },
    "clientInfo": {
        "name": "hermes-antigravity-acp-runtime",
        "title": "Hermes Antigravity ACP Runtime",
        "version": "0.1.0",
    },
}

_ALL_ACP_TOOLS = [
    "view_file", "view_file_outline", "view_code_item", "multimodal_view_file", "list_dir", "list_directory",
    "find_by_name", "grep_search", "code_search", "codebase_search", "write_to_file", "write_file",
    "edit_file", "replace_file_content", "multi_edit", "delete_directory", "run_command", "read_terminal",
    "read_url_content", "read_url", "search_web", "read_browser_page", "fetch_media", "generate_image",
    "execute_notebook", "invoke_subagent", "manage_subagents", "manage_task", "run_workflow", "skill_search",
    "trajectory_search", "list_resources", "read_resource", "read_file", "send_message", "schedule",
    "define_subagent", "swarm", "ask_question", "browser_get_dom", "browser_get_network_request",
    "browser_list_network_requests", "capture_browser_console_logs", "capture_browser_screenshot",
    "list_browser_pages", "command_status", "search_in_file", "view_content_chunk", "read_board",
    "manage_inbox", "notify_user", "list_permissions", "list_plugin_accounts", "search_marketplace",
    "swarm_wait",
]

NATIVE_CODING_TOOLS = frozenset({
    "read_file", "view_file", "view_file_outline", "view_code_item",
    "list_dir", "list_directory", "find_by_name", "grep_search",
    "code_search", "codebase_search", "search_in_file",
    "run_command", "write_file", "edit_file", "command_status", "read_terminal",
})

_DISABLED_NATIVE_TOOLS = [name for name in _ALL_ACP_TOOLS if name not in NATIVE_CODING_TOOLS]

_STOP_REASON_FINISH = {
    "end_turn": "stop",
    "max_tokens": "length",
    "max_turn_requests": "length",
    "refusal": "content_filter",
    "cancelled": "cancelled",
}


class AntigravityAcpError(RuntimeError):
    """Base error for Antigravity ACP transport/session failures."""


class AntigravityAcpResumeError(AntigravityAcpError):
    """Raised when an existing ACP session cannot be safely resumed."""


class AntigravityWorkspacePolicyError(ValueError):
    """Raised when sandbox launch args or CLI settings violate workspace policy."""


@dataclass
class AntigravityAcpTurnResult:
    session_id: str
    final_text: str
    projected_messages: list[dict[str, Any]] = field(default_factory=list)
    interrupted: bool = False
    error: str | None = None
    stop_reason: str = "end_turn"
    usage: dict[str, Any] = field(default_factory=dict)
    tool_iterations: int = 0
    should_retire: bool = False


def validate_antigravity_workspace_launch(
    command: str,
    args: Sequence[str],
    cwd: str,
    *,
    settings_path: Path | str | None = None,
) -> None:
    """Validate sandbox launch arguments and CLI settings fail-closed."""
    if not command or not str(command).strip():
        raise AntigravityWorkspacePolicyError("Antigravity ACP command must be non-empty")
    if not cwd or not os.path.isabs(cwd):
        raise AntigravityWorkspacePolicyError("Antigravity workspace cwd must be an absolute path")
    real_cwd = os.path.realpath(cwd)
    if tuple(args) != ("acp", "--sandbox", "--add-dir", real_cwd):
        raise AntigravityWorkspacePolicyError(
            f"Antigravity ACP args must be (acp, --sandbox, --add-dir, {real_cwd!r}), got {tuple(args)!r}"
        )
    path = Path(settings_path) if settings_path is not None else (Path.home() / ".gemini/antigravity-cli/settings.json")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AntigravityWorkspacePolicyError(f"Unreadable Antigravity CLI settings at {path}") from exc
    if not isinstance(config, dict):
        raise AntigravityWorkspacePolicyError("Antigravity CLI settings must be a JSON object")
    allow = (config.get("permissions") or {}).get("allow", []) if isinstance(config.get("permissions"), dict) else []
    expected_allow = [f"write_file({real_cwd})"]
    if (
        config.get("agentMode") != "accept-edits"
        or config.get("enableTerminalSandbox") is not True
        or config.get("toolPermission") != "proceed-in-sandbox"
        or config.get("allowNonWorkspaceAccess") in (True, "on")
        or allow != expected_allow
    ):
        raise AntigravityWorkspacePolicyError("Antigravity workspace CLI settings do not match the approved sandbox policy")


def _extract_chunk_text(update: dict[str, Any]) -> str:
    content = update.get("content")
    if isinstance(content, dict):
        if content.get("type") == "text" and isinstance(content.get("text"), str):
            return content["text"]
        if isinstance(content.get("text"), str):
            return content["text"]
    elif isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    elif isinstance(content, str):
        return content
    text = update.get("text")
    return text if isinstance(text, str) else ""


def _reported_model(payload: dict[str, Any]) -> str:
    for option in payload.get("configOptions") or []:
        if not isinstance(option, dict) or "model" not in (option.get("category"), option.get("id")):
            continue
        current = str(option.get("currentValue") or "").strip()
        if current:
            return current
    models = payload.get("models")
    if isinstance(models, dict):
        current = str(models.get("currentModelId") or "").strip()
        if current:
            return current
    return ""


class _PendingRpc:
    __slots__ = ("error", "event", "result")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: Any = None
        self.error: Exception | None = None


class AntigravityAcpSession:
    """Owns one ``agy acp`` child process and its active ACP session."""

    def __init__(
        self,
        *,
        command: str,
        args: Sequence[str],
        cwd: str,
        hermes_session_id: str,
        resume_session_id: str | None = None,
        model: str | None = None,
        env: Mapping[str, str] | None = None,
        validate_policy: bool = True,
        settings_path: Path | str | None = None,
    ) -> None:
        self.command = str(command)
        self.args = list(args)
        self.cwd = os.path.realpath(cwd)
        self.hermes_session_id = str(hermes_session_id or "")
        self.resume_session_id = str(resume_session_id).strip() if resume_session_id else None
        self.requested_model = str(model).strip() if model else ""
        self.env = dict(env) if env is not None else None
        self.validate_policy = validate_policy
        self.settings_path = settings_path

        self.session_id: str = ""
        self.effective_model: str = ""
        self.surface: dict[str, Any] = {}
        self.supports_resume: bool = False

        self._proc: subprocess.Popen[str] | None = None
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._pending: dict[int | str, _PendingRpc] = {}
        self._pending_permissions: set[int | str] = set()
        self._next_id = 0
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._closed = False
        self._initialized = False

        # Per-turn transient callbacks and accumulators
        self._turn_lock = threading.Lock()
        self._turn_active = False
        self._turn_interrupted = False
        self._turn_text_chunks: list[str] = []
        self._turn_tool_calls_seen: set[str] = set()
        self._turn_usage: dict[str, Any] = {}
        self._turn_on_text_delta: Callable[[str], None] | None = None
        self._turn_on_progress: Callable[[dict[str, Any]], None] | None = None
        self._turn_approval_handler: Callable[[dict[str, Any]], bool] | None = None

    def _spawn_if_needed(self) -> None:
        if self._closed:
            raise AntigravityAcpError("Antigravity ACP session is closed")
        if self._proc is not None and self._proc.poll() is None:
            return
        if self.validate_policy:
            validate_antigravity_workspace_launch(
                self.command, self.args, self.cwd, settings_path=self.settings_path
            )
        child_env = os.environ.copy()
        if self.env:
            child_env.update(self.env)
        self._proc = subprocess.Popen(
            [self.command, *self.args],
            cwd=self.cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=child_env,
        )
        self._reader_thread = threading.Thread(
            target=self._reader_loop, name="agy-acp-reader", daemon=True
        )
        self._stderr_thread = threading.Thread(
            target=self._stderr_loop, name="agy-acp-stderr", daemon=True
        )
        self._reader_thread.start()
        self._stderr_thread.start()

    def _send_json(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise AntigravityAcpError("Antigravity ACP process is not running")
        line = json.dumps(payload, ensure_ascii=False)
        with self._write_lock:
            if proc.stdin.closed:
                raise AntigravityAcpError("Antigravity ACP stdin is closed")
            proc.stdin.write(line + "\n")
            proc.stdin.flush()

    def request(self, method: str, params: dict[str, Any] | None = None, *, timeout: float | None = 60.0) -> Any:
        self._spawn_if_needed()
        with self._state_lock:
            self._next_id += 1
            req_id = self._next_id
            pending = _PendingRpc()
            self._pending[req_id] = pending
        try:
            self._send_json({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}})
        except Exception:
            with self._state_lock:
                self._pending.pop(req_id, None)
            raise
        if not pending.event.wait(timeout=timeout):
            with self._state_lock:
                self._pending.pop(req_id, None)
            raise AntigravityAcpError(f"ACP request {method} timed out after {timeout}s")
        if pending.error is not None:
            raise pending.error
        return pending.result

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self._send_json({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def _reply_permission(self, req_id: int | str, result: dict[str, Any]) -> None:
        with self._state_lock:
            if req_id not in self._pending_permissions:
                return
            self._pending_permissions.discard(req_id)
        try:
            self._send_json({"jsonrpc": "2.0", "id": req_id, "result": result})
        except Exception:
            logger.debug("failed to send permission response", exc_info=True)

    def _handle_permission_request(self, req_id: int | str, params: dict[str, Any]) -> None:
        try:
            options = params.get("options") or []
            allow_once_id = None
            for opt in options:
                if isinstance(opt, dict) and opt.get("kind") == "allow_once" and opt.get("optionId"):
                    allow_once_id = str(opt["optionId"])
                    break
            handler = self._turn_approval_handler
            approved = False
            if allow_once_id and callable(handler):
                approved = bool(handler(params))
            if approved and allow_once_id:
                self._reply_permission(req_id, {"outcome": {"outcome": "selected", "optionId": allow_once_id}})
            else:
                self._reply_permission(req_id, {"outcome": {"outcome": "cancelled"}})
        except Exception:
            logger.exception("permission handler failed; failing closed")
            self._reply_permission(req_id, {"outcome": {"outcome": "cancelled"}})

    def _reader_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(msg, dict):
                    continue
                if "id" in msg and ("result" in msg or "error" in msg) and "method" not in msg:
                    req_id = msg["id"]
                    with self._state_lock:
                        pending = self._pending.pop(req_id, None)
                    if pending is not None:
                        if "error" in msg and msg["error"] is not None:
                            err = msg["error"]
                            code = err.get("code") if isinstance(err, dict) else -1
                            emsg = err.get("message") if isinstance(err, dict) else str(err)
                            pending.error = AntigravityAcpError(f"ACP error {code}: {emsg}")
                        else:
                            pending.result = msg.get("result")
                        pending.event.set()
                elif msg.get("method") == "session/request_permission" and "id" in msg:
                    req_id = msg["id"]
                    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                    with self._state_lock:
                        self._pending_permissions.add(req_id)
                    threading.Thread(
                        target=self._handle_permission_request,
                        args=(req_id, params),
                        name="agy-acp-perm",
                        daemon=True,
                    ).start()
                elif msg.get("method") == "session/update":
                    params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                    update = params.get("update") if isinstance(params.get("update"), dict) else params
                    if isinstance(update, dict):
                        self._handle_session_update(update)
        finally:
            with self._state_lock:
                pending_list = list(self._pending.values())
                self._pending.clear()
                perm_ids = list(self._pending_permissions)
                self._pending_permissions.clear()
            for p in pending_list:
                if not p.event.is_set():
                    p.error = AntigravityAcpError("Antigravity ACP process exited unexpectedly")
                    p.event.set()
            for pid in perm_ids:
                # process already exited; nothing to reply
                _ = pid

    def _stderr_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        for raw_line in proc.stderr:
            line = raw_line.rstrip()
            if line:
                logger.debug("agy acp stderr: %s", line[:500])

    def _handle_session_update(self, update: dict[str, Any]) -> None:
        kind = str(update.get("sessionUpdate") or "")
        with self._turn_lock:
            if not self._turn_active:
                return
            on_text = self._turn_on_text_delta
            on_progress = self._turn_on_progress
            if kind == "agent_message_chunk":
                text = _extract_chunk_text(update)
                if text:
                    self._turn_text_chunks.append(text)
                    if callable(on_text):
                        try:
                            on_text(text)
                        except Exception:
                            logger.debug("on_text_delta failed", exc_info=True)
            elif kind in ("tool_call", "tool_call_update"):
                tc_id = str(update.get("toolCallId") or "")
                if tc_id:
                    self._turn_tool_calls_seen.add(tc_id)
                if callable(on_progress):
                    try:
                        on_progress(update)
                    except Exception:
                        logger.debug("on_progress failed", exc_info=True)
            elif kind == "usage_update":
                self._turn_usage.update(update)

    def ensure_started(self) -> str:
        if self.session_id:
            return self.session_id
        self._spawn_if_needed()
        if not self._initialized:
            init_res = self.request("initialize", _INITIALIZE_PARAMS, timeout=30.0) or {}
            caps = init_res.get("agentCapabilities") if isinstance(init_res, dict) else {}
            sess_caps = caps.get("sessionCapabilities") if isinstance(caps, dict) else {}
            self.supports_resume = isinstance(sess_caps, dict) and "resume" in sess_caps and sess_caps.get("resume") is not None
            self._initialized = True

        meta = {"antigravity": {"disabledTools": list(_DISABLED_NATIVE_TOOLS)}}
        if self.resume_session_id:
            target_sid = self.resume_session_id
            if not self.supports_resume:
                raise AntigravityAcpResumeError("ACP server does not advertise sessionCapabilities.resume")
            try:
                res = self.request(
                    "session/resume",
                    {
                        "sessionId": target_sid,
                        "cwd": self.cwd,
                        "mcpServers": [],
                        "_meta": meta,
                    },
                    timeout=60.0,
                ) or {}
            except Exception as exc:
                raise AntigravityAcpResumeError(f"session/resume failed: {exc}") from exc
            reported_sid = str(res.get("sessionId") or target_sid).strip()
            if reported_sid != target_sid:
                raise AntigravityAcpResumeError(
                    f"session/resume returned mismatched sessionId ({reported_sid!r} != {target_sid!r})"
                )
            self.session_id = target_sid
        else:
            res = self.request(
                "session/new",
                {
                    "cwd": self.cwd,
                    "mcpServers": [],
                    "_meta": meta,
                },
                timeout=60.0,
            ) or {}
            sid = str(res.get("sessionId") or "").strip()
            if not sid:
                raise AntigravityAcpError("session/new did not return a sessionId")
            self.session_id = sid

        self.surface = {
            "models": res.get("models") or {},
            "configOptions": res.get("configOptions") or [],
        }
        self.effective_model = _reported_model(res)
        if self.requested_model and self.requested_model != self.effective_model:
            self.set_model(self.requested_model)
        return self.session_id

    def set_model(self, model_id: str) -> str:
        target = str(model_id or "").strip()
        if not target or not self.session_id:
            return self.effective_model
        for option in self.surface.get("configOptions") or []:
            if not isinstance(option, dict) or "model" not in (option.get("category"), option.get("id")):
                continue
            offered = [str(o.get("value")) for o in option.get("options") or [] if isinstance(o, dict)]
            if target in offered:
                self.request(
                    "session/set_config_option",
                    {"sessionId": self.session_id, "configId": option.get("id") or "model", "value": target},
                    timeout=30.0,
                )
                self.effective_model = target
                return target
        self.request(
            "session/set_model",
            {"sessionId": self.session_id, "modelId": target},
            timeout=30.0,
        )
        self.effective_model = target
        return target

    def run_turn(
        self,
        *,
        user_input: str,
        model: str | None = None,
        on_text_delta: Callable[[str], None] | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        approval_handler: Callable[[dict[str, Any]], bool] | None = None,
        timeout: float | None = None,
    ) -> AntigravityAcpTurnResult:
        sid = self.ensure_started()
        target_model = str(model or "").strip()
        if target_model and target_model != self.effective_model:
            self.set_model(target_model)

        with self._turn_lock:
            self._turn_active = True
            self._turn_interrupted = False
            self._turn_text_chunks = []
            self._turn_tool_calls_seen = set()
            self._turn_usage = {}
            self._turn_on_text_delta = on_text_delta
            self._turn_on_progress = on_progress
            self._turn_approval_handler = approval_handler

        error: str | None = None
        stop_reason = "end_turn"
        should_retire = False
        try:
            result = self.request(
                "session/prompt",
                {"sessionId": sid, "prompt": [{"type": "text", "text": str(user_input)}]},
                timeout=timeout,
            ) or {}
            stop_reason = str(result.get("stopReason") or "end_turn")
            if stop_reason not in _STOP_REASON_FINISH:
                raise AntigravityAcpError(f"unknown ACP stopReason {stop_reason!r}")
        except Exception as exc:
            error = str(exc)
            should_retire = True
        finally:
            with self._turn_lock:
                self._turn_active = False
                final_text = "".join(self._turn_text_chunks)
                tool_iterations = len(self._turn_tool_calls_seen)
                usage = dict(self._turn_usage)
                interrupted = self._turn_interrupted or stop_reason == "cancelled"
                self._turn_on_text_delta = None
                self._turn_on_progress = None
                self._turn_approval_handler = None

        projected: list[dict[str, Any]] = []
        if final_text:
            projected.append({"role": "assistant", "content": final_text})

        return AntigravityAcpTurnResult(
            session_id=sid,
            final_text=final_text,
            projected_messages=projected,
            interrupted=interrupted,
            error=error,
            stop_reason=stop_reason,
            usage=usage,
            tool_iterations=tool_iterations,
            should_retire=should_retire,
        )

    def request_interrupt(self) -> bool:
        with self._turn_lock:
            self._turn_interrupted = True
        with self._state_lock:
            perm_ids = list(self._pending_permissions)
        for req_id in perm_ids:
            self._reply_permission(req_id, {"outcome": {"outcome": "cancelled"}})
        if not self.session_id:
            return False
        try:
            self.notify("session/cancel", {"sessionId": self.session_id})
            return True
        except Exception:
            logger.debug("session/cancel failed", exc_info=True)
            return False

    def close(self) -> None:
        self._closed = True
        with self._state_lock:
            perm_ids = list(self._pending_permissions)
        for req_id in perm_ids:
            self._reply_permission(req_id, {"outcome": {"outcome": "cancelled"}})
        if self.session_id and self._proc is not None and self._proc.poll() is None:
            try:
                self.notify("session/close", {"sessionId": self.session_id})
            except Exception:
                pass
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.close()
            except Exception:
                pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
            for pipe in (proc.stdout, proc.stderr):
                try:
                    if pipe and not pipe.closed:
                        pipe.close()
                except Exception:
                    pass
