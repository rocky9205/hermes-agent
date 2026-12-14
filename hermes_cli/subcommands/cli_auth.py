"""``hermes cli-auth`` — account verbs for the vendor CLIs Hermes drives.

Codex and Antigravity keep their own credentials; this command asks the vendor
what it thinks (``codex login status`` / ``agy login --status``), triggers the
vendor's own login/logout, and reports the vendor's catalog and quota.

Exit codes: 0 ok · 1 vendor reported failure or not signed in · 2 verb the vendor
does not support · 3 vendor binary missing.
"""

from __future__ import annotations

import argparse
import json
import sys

from agent.vendor_cli import Unsupported, get_vendor

EXIT_OK = 0
EXIT_VENDOR_FAILURE = 1
EXIT_UNSUPPORTED = 2
EXIT_NOT_INSTALLED = 3


def _emit(payload: dict, as_json: bool, human: list[str]) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for line in human:
            print(line)


def _handle_unsupported(exc: Unsupported, vendor: str, as_json: bool) -> int:
    message = str(exc)
    if as_json:
        print(json.dumps({"vendor": vendor, "supported": False, "error": message}, indent=2))
    else:
        print(f"{vendor}: unsupported — {message}", file=sys.stderr)
    not_installed = "not installed" in message or "not on PATH" in message
    return EXIT_NOT_INSTALLED if not_installed else EXIT_UNSUPPORTED


def cmd_status(args: argparse.Namespace) -> int:
    try:
        adapter = get_vendor(args.vendor)
        status = adapter.status()
    except Unsupported as exc:
        return _handle_unsupported(exc, args.vendor, args.json)

    human = [
        f"vendor       : {status.vendor}",
        f"binary       : {status.binary or '(not found)'}",
        f"version      : {status.version or '(unknown)'}",
    ]
    if status.authenticated is None:
        human.append("authenticated: unknown")
    else:
        human.append(f"authenticated: {'yes' if status.authenticated else 'no'}")
    if status.account:
        human.append(f"account      : {status.account}")
    if status.detail:
        human.append(f"detail       : {status.detail}")

    _emit({"supported": True, **status.as_dict()}, args.json, human)
    return EXIT_OK if status.installed else EXIT_NOT_INSTALLED


def cmd_login(args: argparse.Namespace) -> int:
    try:
        adapter = get_vendor(args.vendor)
        result = adapter.login(no_browser=args.no_browser, timeout=args.timeout)
    except Unsupported as exc:
        return _handle_unsupported(exc, args.vendor, args.json)

    if not result.ok:
        _emit(
            {"vendor": args.vendor, "ok": False, "returncode": result.returncode,
             "output": result.text()},
            args.json,
            [f"{args.vendor}: login failed (exit {result.returncode})", result.text()],
        )
        return EXIT_VENDOR_FAILURE

    # The vendor owns the credential; report what it says *now* rather than the
    # command's own output, so a silent success cannot mask a failed sign-in.
    status = adapter.status()
    human = [f"{args.vendor}: login command succeeded"]
    if status.authenticated is False:
        human.append("  warning: the vendor still reports 'not signed in'")
    elif status.account:
        human.append(f"  signed in as {status.account}")
    _emit({"vendor": args.vendor, "ok": True, "status": status.as_dict()}, args.json, human)
    return EXIT_VENDOR_FAILURE if status.authenticated is False else EXIT_OK


def cmd_logout(args: argparse.Namespace) -> int:
    try:
        adapter = get_vendor(args.vendor)
        result = adapter.logout()
    except Unsupported as exc:
        return _handle_unsupported(exc, args.vendor, args.json)

    ok = result.ok
    _emit(
        {"vendor": args.vendor, "ok": ok, "returncode": result.returncode,
         "output": result.text()},
        args.json,
        [f"{args.vendor}: logout {'ok' if ok else f'failed (exit {result.returncode})'}",
         result.text()],
    )
    return EXIT_OK if ok else EXIT_VENDOR_FAILURE


def cmd_usage(args: argparse.Namespace) -> int:
    try:
        text = get_vendor(args.vendor).usage()
    except Unsupported as exc:
        return _handle_unsupported(exc, args.vendor, args.json)
    if args.json:
        print(json.dumps({"vendor": args.vendor, "usage": text}, indent=2, ensure_ascii=False))
    else:
        print(text)
    return EXIT_OK


def cmd_models(args: argparse.Namespace) -> int:
    try:
        catalog = get_vendor(args.vendor).models()
    except Unsupported as exc:
        return _handle_unsupported(exc, args.vendor, args.json)
    if args.json:
        print(json.dumps(
            {"vendor": args.vendor, "models": [{"id": i, "label": n} for i, n in catalog]},
            indent=2, ensure_ascii=False))
    else:
        width = max((len(i) for i, _ in catalog), default=0)
        for model_id, label in catalog:
            print(f"{model_id:<{width}}  {label}")
    return EXIT_OK


def build_cli_auth_parser(subparsers) -> None:
    """Attach ``cli-auth`` to ``subparsers``."""
    parser = subparsers.add_parser(
        "cli-auth",
        help="Account verbs for the vendor CLIs (codex, antigravity)",
        description="Ask the vendor CLI about its own signed-in state, trigger its login/logout, "
        "and read its model catalog / quota. Credentials stay owned by the vendor.",
    )
    actions = parser.add_subparsers(dest="cli_auth_action")

    def _common(sub, func):
        sub.add_argument("vendor", help="codex | antigravity")
        sub.add_argument("--json", action="store_true", help="Machine-readable output")
        sub.set_defaults(func=func)
        return sub

    _common(actions.add_parser("status", help="Show the vendor's real signed-in state"), cmd_status)

    login_parser = _common(actions.add_parser("login", help="Run the vendor's own login"), cmd_login)
    login_parser.add_argument(
        "--no-browser", action="store_true",
        help="Headless login: print a URL / accept a pasted code instead of opening a browser")
    login_parser.add_argument(
        "--timeout", type=float, default=None, help="Seconds to wait for the login to finish")

    _common(actions.add_parser("logout", help="Run the vendor's own logout"), cmd_logout)
    _common(actions.add_parser("usage", help="Print the vendor's quota report"), cmd_usage)
    _common(actions.add_parser("models", help="List the vendor's model catalog"), cmd_models)

    def _print_help(args):
        parser.print_help()
        return 0

    parser.set_defaults(func=_print_help)
