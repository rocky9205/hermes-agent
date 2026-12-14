"""``hermes cli-session`` — stored conversations on the vendor CLIs.

Codex reports its threads through ``thread/list`` on its app-server; Antigravity
through ``agy conversations list``. Both are read here and normalised into one
row shape. Mutating verbs require ``--yes``: a wrong id deletes a real
conversation and neither vendor keeps a trash can.

Exit codes: 0 ok · 1 vendor reported failure · 2 verb the vendor lacks · 3 binary
missing · 4 refused (missing --yes on a destructive verb).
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
EXIT_REFUSED = 4


def _handle_unsupported(exc: Unsupported, vendor: str, as_json: bool) -> int:
    message = str(exc)
    if as_json:
        print(json.dumps({"vendor": vendor, "supported": False, "error": message}, indent=2))
    else:
        print(f"{vendor}: unsupported — {message}", file=sys.stderr)
    not_installed = "not installed" in message or "not on PATH" in message
    return EXIT_NOT_INSTALLED if not_installed else EXIT_UNSUPPORTED


def cmd_list(args: argparse.Namespace) -> int:
    try:
        sessions = get_vendor(args.vendor).sessions(limit=args.limit)
    except Unsupported as exc:
        return _handle_unsupported(exc, args.vendor, args.json)

    if args.json:
        print(json.dumps(
            {"vendor": args.vendor, "sessions": [s.as_dict() for s in sessions]},
            indent=2, ensure_ascii=False))
        return EXIT_OK

    if not sessions:
        print(f"{args.vendor}: no stored conversations")
        return EXIT_OK
    for session in sessions:
        title = (session.title or "").replace("\n", " ")[:60]
        print(f"{session.session_id}  {title}")
    print(f"\n{len(sessions)} shown (limit {args.limit})")
    return EXIT_OK


def cmd_fork(args: argparse.Namespace) -> int:
    try:
        forked = get_vendor(args.vendor).fork_session(args.session_id)
    except Unsupported as exc:
        return _handle_unsupported(exc, args.vendor, args.json)
    if args.json:
        print(json.dumps(forked.as_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"forked {args.session_id} -> {forked.session_id or '(vendor returned no id)'}")
    return EXIT_OK if forked.session_id or args.json else EXIT_VENDOR_FAILURE


def _mutation(args: argparse.Namespace, action: str, call) -> int:
    if not args.yes:
        message = f"{action} is destructive; pass --yes to confirm"
        if args.json:
            print(json.dumps({"vendor": args.vendor, "refused": message}, indent=2))
        else:
            print(f"{args.vendor}: {message}", file=sys.stderr)
        return EXIT_REFUSED
    try:
        result = call()
    except Unsupported as exc:
        return _handle_unsupported(exc, args.vendor, args.json)
    ok = bool(getattr(result, "ok", True))
    text = getattr(result, "text", lambda: "")()
    if args.json:
        print(json.dumps({"vendor": args.vendor, "action": action, "ok": ok, "output": text},
                         indent=2, ensure_ascii=False))
    else:
        print(text or f"{action}: {'ok' if ok else 'failed'}")
    return EXIT_OK if ok else EXIT_VENDOR_FAILURE


def cmd_archive(args: argparse.Namespace) -> int:
    adapter = get_vendor(args.vendor)
    return _mutation(args, f"archive {args.session_id}",
                     lambda: adapter.archive_session(args.session_id))


def cmd_delete(args: argparse.Namespace) -> int:
    adapter = get_vendor(args.vendor)
    return _mutation(args, f"delete {args.session_id}",
                     lambda: adapter.delete_session(args.session_id))


def cmd_compact(args: argparse.Namespace) -> int:
    adapter = get_vendor(args.vendor)
    ids = [args.session_id] if args.session_id else []
    return _mutation(args, "compact", lambda: adapter.compact_sessions(ids))


def cmd_clean(args: argparse.Namespace) -> int:
    adapter = get_vendor(args.vendor)
    cleaner = getattr(adapter, "clean_sessions", None)
    if cleaner is None:
        return _handle_unsupported(
            Unsupported(f"{args.vendor} has no bulk cleanup verb"), args.vendor, args.json)
    if not args.yes and not args.dry_run:
        return _mutation(argparse.Namespace(**{**vars(args), "yes": False}),
                         "clean", lambda: None)
    result = cleaner(older_than=args.older_than, min_size=args.min_size,
                     keep_recent=args.keep_recent, dry_run=not args.yes)
    if args.json:
        print(json.dumps({"vendor": args.vendor, "ok": result.ok, "output": result.text()},
                         indent=2, ensure_ascii=False))
    else:
        print(result.text() or ("clean: ok" if result.ok else "clean: failed"))
    return EXIT_OK if result.ok else EXIT_VENDOR_FAILURE


def build_cli_session_parser(subparsers) -> None:
    """Attach ``cli-session`` to ``subparsers``."""
    parser = subparsers.add_parser(
        "cli-session",
        help="List and manage stored conversations on the vendor CLIs",
        description="Codex threads come from its app-server (thread/list, thread/fork, …); "
        "Antigravity conversations come from `agy conversations`. Destructive verbs need --yes.",
    )
    actions = parser.add_subparsers(dest="cli_session_action")

    list_parser = actions.add_parser("list", help="List stored conversations")
    list_parser.add_argument("vendor")
    list_parser.add_argument("--limit", type=int, default=20)
    list_parser.add_argument("--json", action="store_true")
    list_parser.set_defaults(func=cmd_list)

    fork_parser = actions.add_parser("fork", help="Fork a conversation into a new one")
    fork_parser.add_argument("vendor")
    fork_parser.add_argument("session_id")
    fork_parser.add_argument("--json", action="store_true")
    fork_parser.set_defaults(func=cmd_fork)

    for name, func, helptext in (
        ("archive", cmd_archive, "Archive a conversation"),
        ("delete", cmd_delete, "Delete a conversation permanently"),
    ):
        sub = actions.add_parser(name, help=helptext)
        sub.add_argument("vendor")
        sub.add_argument("session_id")
        sub.add_argument("--yes", action="store_true", help="Confirm the destructive action")
        sub.add_argument("--json", action="store_true")
        sub.set_defaults(func=func)

    compact_parser = actions.add_parser("compact", help="Compact a conversation")
    compact_parser.add_argument("vendor")
    compact_parser.add_argument("session_id", nargs="?")
    compact_parser.add_argument("--yes", action="store_true")
    compact_parser.add_argument("--json", action="store_true")
    compact_parser.set_defaults(func=cmd_compact)

    clean_parser = actions.add_parser("clean", help="Bulk cleanup by age / size")
    clean_parser.add_argument("vendor")
    clean_parser.add_argument("--older-than", default=None, help="e.g. 30d, 2w, 24h")
    clean_parser.add_argument("--min-size", default=None, help="e.g. 50MB")
    clean_parser.add_argument("--keep-recent", type=int, default=None)
    clean_parser.add_argument("--dry-run", action="store_true", help="Preview only (default)")
    clean_parser.add_argument("--yes", action="store_true", help="Actually delete")
    clean_parser.add_argument("--json", action="store_true")
    clean_parser.set_defaults(func=cmd_clean)

    def _print_help(args):
        parser.print_help()
        return 0

    parser.set_defaults(func=_print_help)
