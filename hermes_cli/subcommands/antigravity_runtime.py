"""``hermes antigravity-runtime`` — inspect and probe the Antigravity app-server runtime.

The runtime itself is selected by config (``model.antigravity_runtime: antigravity_app_server``)
and enabled per turn by ``api_mode``; this subcommand is the noninteractive way to answer the two
questions that otherwise need a live session:

    status   what would run: agy binary + version, provider/model/workspace, resolved api_mode
    check    does it actually work: real ``agy acp`` handshake, one ACP session, model catalog

``check`` spawns a real ``agy acp`` child and closes it again, so it is safe to run while a
gateway owns other sessions (agy serves many sessions per process; this one exits immediately).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any


def _model_config() -> dict[str, Any]:
    from hermes_cli.config import load_config

    model_cfg = (load_config() or {}).get("model")
    return model_cfg if isinstance(model_cfg, dict) else {}


def _resolve_bin(model_cfg: dict[str, Any]) -> str:
    configured = str(model_cfg.get("antigravity_bin") or "").strip()
    if configured:
        return configured
    return shutil.which("agy") or str(Path.home() / ".local" / "bin" / "agy")


def _resolved_api_mode(model_cfg: dict[str, Any]) -> tuple[str, str]:
    """``(api_mode, reason)`` exactly as ``resolve_runtime_provider`` would decide it."""
    from hermes_cli.runtime_provider import _maybe_apply_antigravity_app_server_runtime

    provider = str(model_cfg.get("provider") or "").strip().lower()
    base = str(model_cfg.get("api_mode") or "chat_completions").strip()
    mode = _maybe_apply_antigravity_app_server_runtime(
        provider=provider, api_mode=base, model_cfg=model_cfg, requested_provider=provider
    )
    if mode == "antigravity_app_server":
        return mode, "model.antigravity_runtime=antigravity_app_server (opt-in)"
    return base, "not enabled (set model.antigravity_runtime: antigravity_app_server)"


def _status_payload() -> dict[str, Any]:
    from agent.transports.antigravity_app_server import check_agy_binary

    model_cfg = _model_config()
    agy_bin = _resolve_bin(model_cfg)
    ok, detail = check_agy_binary(agy_bin)
    api_mode, reason = _resolved_api_mode(model_cfg)
    workspace = str(model_cfg.get("antigravity_workspace") or "").strip()
    return {
        "agy_bin": agy_bin,
        "agy_version": detail,
        "agy_ok": ok,
        "provider": model_cfg.get("provider"),
        "model": model_cfg.get("default"),
        "antigravity_runtime": model_cfg.get("antigravity_runtime"),
        "api_mode": api_mode,
        "enabled_reason": reason,
        "workspace": workspace or None,
        "workspace_exists": bool(workspace) and Path(workspace).expanduser().is_dir(),
        "effort": model_cfg.get("reasoning_effort"),
        "mcp_servers": len((_full_config().get("mcp_servers") or {}) or {}),
    }


def _full_config() -> dict[str, Any]:
    from hermes_cli.config import load_config

    return load_config() or {}


def cmd_antigravity_runtime_status(args: argparse.Namespace) -> int:
    payload = _status_payload()
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0 if payload["agy_ok"] else 1
    print(f"agy binary      : {payload['agy_bin']}")
    print(f"agy version     : {payload['agy_version']}  ({'ok' if payload['agy_ok'] else 'problem'})")
    print(f"provider / model: {payload['provider']} / {payload['model']}")
    print(f"runtime setting : {payload['antigravity_runtime'] or '(unset)'}")
    print(f"api_mode        : {payload['api_mode']}")
    print(f"                  {payload['enabled_reason']}")
    workspace_note = "" if payload["workspace_exists"] else "  [missing]"
    print(f"workspace       : {payload['workspace'] or '(unset)'}{workspace_note}")
    print(f"mcp_servers     : {payload['mcp_servers']} (passed to session/new)")
    return 0 if payload["agy_ok"] else 1


def cmd_antigravity_runtime_check(args: argparse.Namespace) -> int:
    """Spawn a real ``agy acp``, handshake, open one session, report the catalog, close."""
    from agent.transports.antigravity_app_server import (
        AcpError,
        AntigravityAppServerClient,
        check_agy_binary,
    )

    model_cfg = _model_config()
    agy_bin = _resolve_bin(model_cfg)
    ok, version = check_agy_binary(agy_bin)
    workspace = str(model_cfg.get("antigravity_workspace") or "").strip() or str(Path.home())
    payload: dict[str, Any] = {"agy_bin": agy_bin, "agy_version": version, "agy_ok": ok,
                               "workspace": workspace, "ok": False}
    if not ok:
        payload["error"] = f"agy unusable: {version}"
    else:
        client = None
        try:
            client = AntigravityAppServerClient(agy_bin=agy_bin)
            caps = client.initialize(capabilities={})
            payload["protocol_version"] = caps.get("protocolVersion")
            payload["agent_capabilities"] = sorted(caps.get("agentCapabilities") or {})
            session = client.request(
                "session/new", {"cwd": workspace, "mcpServers": []}, timeout=args.timeout
            )
            payload["session_id"] = session.get("sessionId")
            models = (session.get("models") or {}).get("availableModels") or []
            payload["models"] = len(models)
            payload["model_ids"] = [m.get("modelId") for m in models if isinstance(m, dict)][:8]
            client.request("session/close", {"sessionId": payload["session_id"]}, timeout=5)
            payload["ok"] = bool(payload["session_id"])
        except (AcpError, TimeoutError, OSError) as exc:
            payload["error"] = f"{type(exc).__name__}: {exc}"
            tail = getattr(client, "stderr_tail", None)
            if callable(tail):
                payload["stderr_tail"] = tail(6)
        finally:
            if client is not None:
                client.close()

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"agy            : {payload['agy_version']} ({payload['agy_bin']})")
        if payload["ok"]:
            print(f"handshake      : protocol {payload.get('protocol_version')} ok")
            print(f"session        : {payload.get('session_id')}")
            print(f"models offered : {payload.get('models')} (e.g. {', '.join(payload.get('model_ids') or [])})")
            print(f"workspace      : {workspace}")
        else:
            print(f"FAILED         : {payload.get('error')}")
            if payload.get("stderr_tail"):
                print("stderr tail    :\n" + payload["stderr_tail"])
    return 0 if payload["ok"] else 1


def build_antigravity_runtime_parser(subparsers) -> None:
    """Attach ``antigravity-runtime`` (``status`` / ``check``) to ``subparsers``."""
    parser = subparsers.add_parser(
        "antigravity-runtime",
        help="Inspect and probe the Antigravity app-server runtime (agy acp)",
        description="The runtime is selected with model.antigravity_runtime: antigravity_app_server. "
        "`status` shows what would run without starting anything; `check` performs a real "
        "`agy acp` handshake and opens one throwaway session to prove the install works.",
    )
    actions = parser.add_subparsers(dest="antigravity_runtime_action")

    status_parser = actions.add_parser(
        "status", help="Show the agy binary/version, provider/model/workspace and resolved api_mode")
    status_parser.add_argument("--json", action="store_true", help="Machine-readable output")
    status_parser.set_defaults(func=cmd_antigravity_runtime_status)

    check_parser = actions.add_parser(
        "check", help="Spawn agy acp, handshake, open one session, report the model catalog")
    check_parser.add_argument("--json", action="store_true", help="Machine-readable output")
    check_parser.add_argument("--timeout", type=float, default=30.0, help="Seconds for session/new")
    check_parser.set_defaults(func=cmd_antigravity_runtime_check)

    def _print_help(args):
        parser.print_help()
        return 0

    parser.set_defaults(func=_print_help)
