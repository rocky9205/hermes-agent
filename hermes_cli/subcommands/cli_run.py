"""``hermes cli-run`` / ``cli-review`` / ``cli-ext`` — execution and extension verbs.

* ``cli-run``     one-shot, non-interactive prompt (codex ``exec``, agy ``-p``)
* ``cli-review``  code review (codex ``review``; unsupported where the vendor has none)
* ``cli-ext``     read-only listings of MCP servers and plugins

All three are non-interactive: nothing here opens a TUI or waits on a keyboard.

Exit codes: 0 ok · 1 vendor reported failure · 2 verb the vendor lacks · 3 binary
missing.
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


def _handle_unsupported(exc: Unsupported, vendor: str, as_json: bool) -> int:
    message = str(exc)
    if as_json:
        print(json.dumps({"vendor": vendor, "supported": False, "error": message}, indent=2))
    else:
        print(f"{vendor}: unsupported — {message}", file=sys.stderr)
    not_installed = "not installed" in message or "not on PATH" in message
    return EXIT_NOT_INSTALLED if not_installed else EXIT_UNSUPPORTED


def _report(args, result) -> int:
    ok = bool(result.ok)
    text = result.text()
    if args.json:
        print(json.dumps({"vendor": args.vendor, "ok": ok, "returncode": result.returncode,
                          "output": text}, indent=2, ensure_ascii=False))
    else:
        if text:
            print(text)
        if not ok:
            print(f"{args.vendor}: exit {result.returncode}", file=sys.stderr)
    return EXIT_OK if ok else EXIT_VENDOR_FAILURE


def cmd_run(args: argparse.Namespace) -> int:
    try:
        result = get_vendor(args.vendor).run_prompt(
            args.prompt,
            model=args.model,
            sandbox=args.sandbox,
            cwd=args.cwd,
            json_events=args.events,
            timeout=args.timeout,
            extra=tuple(args.extra or ()),
        )
    except Unsupported as exc:
        return _handle_unsupported(exc, args.vendor, args.json)
    return _report(args, result)


def cmd_review(args: argparse.Namespace) -> int:
    try:
        result = get_vendor(args.vendor).review(
            base=args.base, commit=args.commit, uncommitted=args.uncommitted,
            prompt=args.prompt, timeout=args.timeout)
    except Unsupported as exc:
        return _handle_unsupported(exc, args.vendor, args.json)
    return _report(args, result)


def _listing(args: argparse.Namespace, method: str) -> int:
    try:
        text = getattr(get_vendor(args.vendor), method)()
    except Unsupported as exc:
        return _handle_unsupported(exc, args.vendor, args.json)
    if args.json:
        print(json.dumps({"vendor": args.vendor, "kind": method, "output": text},
                         indent=2, ensure_ascii=False))
    else:
        print(text or "(empty)")
    return EXIT_OK


def cmd_mcp_list(args: argparse.Namespace) -> int:
    return _listing(args, "list_mcp")


def cmd_plugin_list(args: argparse.Namespace) -> int:
    return _listing(args, "list_plugins")


def build_cli_run_parser(subparsers) -> None:
    """Attach ``cli-run``, ``cli-review`` and ``cli-ext`` to ``subparsers``."""
    # -- one-shot execution ------------------------------------------------
    run_parser = subparsers.add_parser(
        "cli-run",
        help="One-shot non-interactive prompt on a vendor CLI",
        description="codex `exec` / agy `-p`: run a single prompt, print the answer, exit.",
    )
    run_parser.add_argument("vendor", help="codex | antigravity")
    run_parser.add_argument("prompt", help="The prompt to run")
    run_parser.add_argument("--model", default=None)
    run_parser.add_argument("--sandbox", default=None, help="codex: -s value; antigravity: on")
    run_parser.add_argument("--cwd", default=None, help="codex -C / agy --add-dir")
    run_parser.add_argument("--events", action="store_true", help="JSONL events (codex) / JSON")
    run_parser.add_argument("--timeout", type=float, default=600.0)
    run_parser.add_argument("--extra", nargs="*", default=None, help="Extra vendor flags")
    run_parser.add_argument("--json", action="store_true")
    run_parser.set_defaults(func=cmd_run)

    # -- review ------------------------------------------------------------
    review_parser = subparsers.add_parser(
        "cli-review", help="Code review through the vendor (codex review)")
    review_parser.add_argument("vendor")
    review_parser.add_argument("--base", default=None)
    review_parser.add_argument("--commit", default=None)
    review_parser.add_argument("--uncommitted", action="store_true")
    review_parser.add_argument("prompt", nargs="?", default=None)
    review_parser.add_argument("--timeout", type=float, default=900.0)
    review_parser.add_argument("--json", action="store_true")
    review_parser.set_defaults(func=cmd_review)

    # -- extensions --------------------------------------------------------
    ext_parser = subparsers.add_parser(
        "cli-ext", help="List the vendor's MCP servers and plugins")
    ext_actions = ext_parser.add_subparsers(dest="cli_ext_action")
    for name, func, helptext in (
        ("mcp-list", cmd_mcp_list, "List configured MCP servers"),
        ("plugin-list", cmd_plugin_list, "List installed plugins"),
    ):
        sub = ext_actions.add_parser(name, help=helptext)
        sub.add_argument("vendor")
        sub.add_argument("--json", action="store_true")
        sub.set_defaults(func=func)

    def _print_help(args):
        ext_parser.print_help()
        return 0

    ext_parser.set_defaults(func=_print_help)
