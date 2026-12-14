"""Dedicated Hermes turn runtime backed by official ``agy acp``."""

from __future__ import annotations

import contextvars
import logging
import os
import shutil
from contextlib import suppress
from typing import Any

from agent.transports.antigravity_acp_session import (
    AntigravityAcpResumeError,
    AntigravityAcpSession,
    AntigravityAcpTurnResult,
)

logger = logging.getLogger(__name__)

ANTIGRAVITY_ACP_SESSION_ID_KEY = "antigravity_acp_session_id"
_RESUME_NOTICE = "Antigravity ACP session could not be resumed; starting a new one."


def _stored_antigravity_session_id(agent: Any) -> str | None:
    db = getattr(agent, "_session_db", None)
    session_id = getattr(agent, "session_id", None)
    if db is None or not session_id:
        return None
    try:
        from agent.agent_init_session import agent_interface
        store = agent_interface(agent)
        getter = store.sessions.get_model_config_value if store is not None else db.get_session_model_config_value
        val = getter(session_id, ANTIGRAVITY_ACP_SESSION_ID_KEY)
        return val if isinstance(val, str) and val.strip() else None
    except Exception:
        logger.debug("failed to read stored antigravity_acp_session_id", exc_info=True)
        return None


def _store_antigravity_session_id(agent: Any, acp_session_id: str | None) -> None:
    db = getattr(agent, "_session_db", None)
    session_id = getattr(agent, "session_id", None)
    if db is None or not session_id:
        return
    try:
        from agent.agent_init_session import agent_interface
        store = agent_interface(agent)
        patcher = store.sessions.patch_model_config if store is not None else db.patch_session_model_config
        patcher(session_id, {ANTIGRAVITY_ACP_SESSION_ID_KEY: acp_session_id})
    except Exception:
        logger.warning("antigravity_acp_session_id could not be stored on session row", exc_info=True)


def close_antigravity_acp_session(agent: Any) -> None:
    session = getattr(agent, "_antigravity_acp_session", None)
    if session is not None:
        agent._antigravity_acp_session = None
        with suppress(Exception):
            session.close()


def _resolve_cwd(agent: Any) -> str:
    for attr in ("antigravity_workspace_dir", "workspace_dir"):
        val = getattr(agent, attr, None)
        if isinstance(val, str) and val.strip():
            return os.path.realpath(val.strip())
    with suppress(Exception):
        from hermes_cli.config import load_config
        cfg = load_config() or {}
        model_cfg = cfg.get("model") if isinstance(cfg, dict) else None
        if isinstance(model_cfg, dict):
            ws = model_cfg.get("antigravity_workspace")
            if isinstance(ws, str) and ws.strip():
                return os.path.realpath(ws.strip())
    with suppress(Exception):
        from gateway.session_context import get_session_env
        env_cwd = get_session_env("HERMES_ANTIGRAVITY_NATIVE_CWD", "")
        if isinstance(env_cwd, str) and env_cwd.strip():
            return os.path.realpath(env_cwd.strip())
    env_cwd = os.environ.get("HERMES_ANTIGRAVITY_NATIVE_CWD", "")
    if isinstance(env_cwd, str) and env_cwd.strip():
        return os.path.realpath(env_cwd.strip())
    with suppress(Exception):
        from agent.runtime_cwd import resolve_agent_cwd
        cwd = resolve_agent_cwd(agent)
        if cwd:
            return os.path.realpath(cwd)
    val = getattr(agent, "cwd", None)
    if isinstance(val, str) and val.strip():
        return os.path.realpath(val.strip())
    return os.path.realpath(os.getcwd())


def _resolve_command_and_args(agent: Any, cwd: str) -> tuple[str, list[str]]:
    cmd = (
        getattr(agent, "antigravity_acp_command", None)
        or getattr(agent, "acp_command", None)
        or os.environ.get("HERMES_ANTIGRAVITY_ACP_COMMAND")
        or shutil.which("agy")
        or os.path.expanduser("~/.local/bin/agy")
    )
    explicit_args = getattr(agent, "antigravity_acp_args", None)
    if isinstance(explicit_args, (list, tuple)) and explicit_args:
        args = [str(a) for a in explicit_args]
    else:
        args = ["acp", "--sandbox", "--add-dir", cwd]
    return str(cmd), args


def _resolve_gateway_session_key(agent: Any) -> str:
    with suppress(Exception):
        from gateway.session_context import bound_session_key, get_session_env
        key = bound_session_key() or get_session_env("HERMES_SESSION_KEY", "")
        if key:
            return str(key).strip()
    for attr in ("session_key", "_gateway_session_key"):
        val = getattr(agent, attr, None)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _ensure_antigravity_session(agent: Any) -> AntigravityAcpSession:
    cwd = _resolve_cwd(agent)
    hermes_sid = str(getattr(agent, "session_id", None) or "")
    existing = getattr(agent, "_antigravity_acp_session", None)
    if existing is not None:
        if existing.hermes_session_id == hermes_sid and existing.cwd == cwd and not existing._closed:
            return existing
        close_antigravity_acp_session(agent)

    cmd, args = _resolve_command_and_args(agent, cwd)
    resume_sid = _stored_antigravity_session_id(agent)
    validate_policy = bool(getattr(agent, "_antigravity_validate_policy", True))
    settings_path = getattr(agent, "_antigravity_settings_path", None)
    env = getattr(agent, "_antigravity_env", None)

    session = AntigravityAcpSession(
        command=cmd,
        args=args,
        cwd=cwd,
        hermes_session_id=hermes_sid,
        resume_session_id=resume_sid,
        model=getattr(agent, "model", None),
        env=env,
        validate_policy=validate_policy,
        settings_path=settings_path,
    )
    agent._antigravity_acp_session = session
    return session


def _consume_interrupt(agent: Any, runtime_interrupted: bool = False) -> tuple[bool, Any]:
    with suppress(Exception):
        from agent.interrupt_control import consume_turn_interrupt
        return consume_turn_interrupt(agent, runtime_interrupted)
    return bool(runtime_interrupted or getattr(agent, "_interrupted", False)), None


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


def _persist_projected_messages(agent: Any, turn: AntigravityAcpTurnResult, messages: list[dict[str, Any]]) -> bool:
    if not turn.projected_messages:
        return False
    try:
        from agent.message_metadata import append_message
        for msg in turn.projected_messages:
            append_message(messages, msg)
    except Exception:
        messages.extend(turn.projected_messages)
    db = getattr(agent, "_session_db", None)
    if db is None:
        return False
    flush_fn = getattr(agent, "_flush_messages_to_session_db", None)
    if not callable(flush_fn):
        return False
    try:
        return flush_fn(messages) is True
    except Exception:
        logger.warning("antigravity_acp projected-message flush failed", exc_info=True)
        return False


def _make_approval_handler(agent: Any) -> Any:
    ctx = contextvars.copy_context()
    session_key = _resolve_gateway_session_key(agent)

    def handle_permission(params: dict[str, Any]) -> bool:
        call = params.get("toolCall")
        if not isinstance(call, dict):
            return False
        call_id = str(call.get("toolCallId") or "").strip()
        title = str(call.get("title") or "").strip()
        raw = call.get("rawInput")
        if not call_id or not title or not isinstance(raw, dict):
            return False

        def ask() -> bool:
            from approval import request_external_runtime_approval
            res = request_external_runtime_approval(
                session_key=session_key,
                request_id=call_id,
                title=title,
                arguments=raw,
                runtime_name="antigravity_acp",
                description="Antigravity requests a native tool action",
            )
            return res.get("approved") is True

        return bool(ctx.copy().run(ask))

    return handle_permission


def run_antigravity_acp_turn(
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
    """Execute one complete turn via the dedicated Antigravity ACP runtime."""
    _ = (original_user_message, effective_task_id, should_review_memory)
    session = _ensure_antigravity_session(agent)
    try:
        try:
            session.ensure_started()
        except AntigravityAcpResumeError as exc:
            logger.warning("%s; starting fresh session (session=%s)", exc, getattr(agent, "session_id", None))
            _store_antigravity_session_id(agent, None)
            emit = getattr(agent, "_emit_diagnostic_status", None)
            if callable(emit):
                with suppress(Exception):
                    emit(_RESUME_NOTICE)
            close_antigravity_acp_session(agent)
            session = _ensure_antigravity_session(agent)
            session.ensure_started()

        cb = stream_callback if callable(stream_callback) else getattr(agent, "_stream_callback", None)
        turn = session.run_turn(
            user_input=str(user_message),
            model=getattr(agent, "model", None),
            on_text_delta=cb if callable(cb) else None,
            approval_handler=_make_approval_handler(agent),
        )
    except Exception as exc:
        logger.exception("antigravity_acp turn failed")
        close_antigravity_acp_session(agent)
        return _turn_result(
            _consume_interrupt(agent),
            messages,
            api_calls=0,
            completed=False,
            error=str(exc),
            final_response=f"Antigravity ACP turn failed: {exc}",
        )

    interrupt = _consume_interrupt(agent, turn.interrupted)
    if turn.should_retire:
        logger.warning("antigravity_acp session retired (error=%s)", turn.error)
        close_antigravity_acp_session(agent)

    final_response = turn.final_text
    reply_extra: dict[str, Any] = {}
    held = getattr(agent, "_hold_stream", False)
    if turn.final_text and (not turn.interrupted or held):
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

    persisted = _persist_projected_messages(agent, turn, messages)
    if persisted and not turn.should_retire:
        _store_antigravity_session_id(agent, turn.session_id)

    return _turn_result(
        interrupt,
        messages,
        api_calls=1,
        completed=not turn.interrupted and turn.error is None,
        error=turn.error,
        final_response=final_response,
        agent_persisted=persisted,
        antigravity_acp_session_id=turn.session_id,
        **reply_extra,
    )
