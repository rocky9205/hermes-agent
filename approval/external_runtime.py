"""Public one-time host approval bridge for external agent runtimes."""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from typing import Any

logger = logging.getLogger("approval.external_runtime")


def _deny(reason: str, *, resolved: bool = False, choice: str | None = None, **extra: Any) -> dict[str, Any]:
    return {
        "approved": False,
        "resolved": resolved,
        "choice": choice,
        "reason": reason,
        **extra,
    }


def request_external_runtime_approval(
    *,
    session_key: str,
    request_id: str,
    title: str,
    arguments: dict[str, Any],
    runtime_name: str = "antigravity_acp",
    description: str | None = None,
    max_argument_chars: int = 12000,
) -> dict[str, Any]:
    """Request a one-time human approval for an external runtime tool call.

    Fail-closed on missing session_key, malformed fields, oversized arguments,
    redaction failure, missing gateway notifier, timeout, interruption, or any
    decision other than an explicit ``once``.
    """
    if (
        not isinstance(session_key, str)
        or not session_key.strip()
        or not isinstance(request_id, str)
        or not request_id.strip()
        or not isinstance(title, str)
        or not title.strip()
        or not isinstance(arguments, dict)
    ):
        return _deny("invalid_request")

    norm_session_key = session_key.strip()
    norm_request_id = request_id.strip()
    norm_title = title.strip()
    norm_runtime = str(runtime_name or "external_runtime").strip() or "external_runtime"

    try:
        detail = json.dumps(arguments, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        return _deny("invalid_arguments")

    if len(detail) > max_argument_chars:
        return _deny("arguments_too_large")

    raw_command = f"{norm_runtime} native tool: {norm_title}\nArguments: {detail}"
    raw_description = description or f"{norm_runtime} requests a native tool action"
    identity = f"{norm_runtime}\0{norm_session_key}\0{norm_request_id}\0{detail}"

    try:
        from agent.redact import redact_approval_display

        display_command = redact_approval_display(raw_command, force=True)
        display_description = redact_approval_display(raw_description, force=True)
    except Exception:
        logger.warning("external runtime approval redaction failed", exc_info=True)
        return _deny("redaction_failed")

    from approval import gate as _gate
    from approval import gateway_wait as _gateway_wait

    notify = _gate._gateway_notify_cb(norm_session_key)
    if notify is None:
        logger.warning("external runtime approval denied: no gateway notifier (session=%s)", norm_session_key)
        return _deny("no_approval_transport")

    fingerprint = hashlib.sha256(identity.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    pattern_key = f"{norm_runtime}:{fingerprint}:{uuid.uuid4().hex}"

    try:
        decision = _gateway_wait._await_gateway_decision(
            norm_session_key,
            notify,
            {
                "request_id": norm_request_id,
                "command": display_command,
                "description": display_description,
                "pattern_key": pattern_key,
                "pattern_keys": [pattern_key],
                "allow_permanent": False,
                "allow_session": False,
            },
            identity=identity,
        )
    except Exception:
        logger.exception("external runtime approval wait failed")
        return _deny("approval_wait_failed")

    resolved = decision.get("resolved") is True
    choice = decision.get("choice")
    approved = resolved and choice == "once"
    if approved:
        return {
            "approved": True,
            "resolved": True,
            "choice": "once",
            "reason": decision.get("reason"),
            "request_id": norm_request_id,
        }
    return _deny(
        str(decision.get("reason") or ("notify_failed" if decision.get("notify_failed") else "denied")),
        resolved=resolved,
        choice=choice,
        request_id=norm_request_id,
    )
