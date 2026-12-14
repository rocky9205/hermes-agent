"""One-request Hermes approval bridge for Antigravity ACP native tools."""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import uuid
from typing import Any, Callable

from ._hermes_seam import get_runtime_session_env

log = logging.getLogger(__name__)


def make_native_approval() -> Callable[[dict[str, Any]], bool]:
    """Capture the Hermes turn context before ACP moves the request to its reader thread.

    A unique rule key prevents a session/permanent approval from matching a later
    native call. Missing Hermes identity or gateway notifier fails closed in Core.
    """
    context = contextvars.copy_context()
    try:
        _, session_key = context.run(get_runtime_session_env)
    except Exception:
        session_key = ""

    def approve(params: dict[str, Any]) -> bool:
        if not session_key:
            log.warning("native approval denied: no Hermes session key")
            return False
        call = params.get("toolCall")
        if not isinstance(call, dict):
            return False
        call_id = str(call.get("toolCallId") or "").strip()
        title = str(call.get("title") or "").strip()
        raw = call.get("rawInput")
        if not call_id or not title or not isinstance(raw, dict):
            log.warning("native approval denied: incomplete ACP toolCall fields=%s", sorted(call))
            return False
        options = params.get("options")
        if not isinstance(options, list) or not any(
            isinstance(item, dict) and item.get("kind") == "allow_once" for item in options
        ):
            return False

        # Include the full input in the request seen by the approval renderer.
        # Core redacts secrets before sending it to the client.
        detail = json.dumps(raw, ensure_ascii=False, sort_keys=True, default=str)
        if len(detail) > 12000:
            return False  # never approve a truncated command
        fingerprint = hashlib.sha256(
            (session_key + "\0" + call_id + "\0" + detail).encode()
        ).hexdigest()[:16]
        reason = f"Antigravity native tool: {title}\nArguments: {detail}"
        rule_key = f"antigravity_native:{fingerprint}:{uuid.uuid4().hex}"

        def ask() -> bool:
            from approval.gate import _gateway_notify_cb
            from approval.gateway_wait import _await_gateway_decision

            notify = _gateway_notify_cb(session_key)
            if notify is None:
                log.warning("native approval denied: no Hermes gateway notifier")
                return False
            decision = _await_gateway_decision(
                session_key,
                notify,
                {
                    "command": reason,
                    "description": "Antigravity requests a native tool action",
                    "pattern_key": rule_key,
                    "pattern_keys": [rule_key],
                    "allow_permanent": False,
                    "allow_session": False,
                },
                identity=reason,
            )
            log.warning("ACP native human decision: resolved=%s choice=%s", decision.get("resolved"), decision.get("choice"))
            return decision.get("resolved") is True and decision.get("choice") == "once"

        try:
            return context.copy().run(ask)
        except Exception:
            log.exception("native approval bridge failed")
            return False

    return approve
