"""OpenAI Codex CLI adapter.

Two seams, deliberately:

* **Account** verbs shell out to the CLI (``codex login status``, ``codex login``,
  ``codex logout``) — the CLI owns ``~/.codex/auth.json`` and this adapter never
  opens that file.
* **Session and model** verbs speak JSON-RPC to ``codex app-server``
  (``thread/list``, ``thread/fork``, ``thread/archive``, ``thread/delete``,
  ``thread/compact/start``, ``model/list``), because the CLI only exposes those
  through an interactive TUI or not at all.

Runtime turns do not go through this adapter: they use the app-server seam in
``agent/transports/codex_app_server*.py`` (``api_mode=codex_app_server``).
"""

from __future__ import annotations

import contextlib
import re
from typing import TYPE_CHECKING, Iterator

from .base import (
    CommandResult,
    Unsupported,
    VendorCLI,
    VendorSession,
    VendorStatus,
    register,
)

if TYPE_CHECKING:  # annotation only; the client is imported lazily at call time
    from agent.transports.codex_app_server import CodexAppServerClient

_VERSION_RE = re.compile(r"(\d+\.\d+\.\d+[^\s]*)")
_LOGGED_IN_RE = re.compile(r"logged in", re.IGNORECASE)
_LOGGED_OUT_RE = re.compile(r"not logged in|no codex credentials", re.IGNORECASE)
_ID_KEYS = ("id", "threadId", "sessionId")
_TITLE_KEYS = ("preview", "title", "name", "summary")


@contextlib.contextmanager
def _app_server(codex_bin: str) -> Iterator["CodexAppServerClient"]:
    """One initialized ``codex app-server`` child, always closed."""
    from agent.transports.codex_app_server import CodexAppServerClient

    client = CodexAppServerClient(codex_bin=codex_bin)
    try:
        client.initialize()
        yield client
    finally:
        with contextlib.suppress(Exception):
            client.close()


def _first(entry: dict, keys) -> str | None:
    for key in keys:
        value = entry.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


class CodexCLI(VendorCLI):
    name = "codex"
    aliases = ("openai-codex",)
    extra_bin_dirs = ("~/.local/bin",)
    default_timeout = 900.0  # a browser login can sit open for a while

    # -- account (CLI) ---------------------------------------------------
    def version(self) -> str | None:
        result = self.run(["--version"], timeout=20.0)
        text = result.text()
        match = _VERSION_RE.search(text)
        return match.group(1) if match else (text.splitlines()[0] if text else None)

    def status(self) -> VendorStatus:
        binary = self.resolve_binary()
        if not binary:
            return VendorStatus(vendor=self.name, detail="codex is not installed")
        version = self.version()
        result = self.run(["login", "status"], timeout=30.0)
        text = result.text()
        authenticated = None
        if _LOGGED_OUT_RE.search(text):
            authenticated = False
        elif _LOGGED_IN_RE.search(text):
            authenticated = True
        return VendorStatus(
            vendor=self.name,
            binary=binary,
            version=version,
            authenticated=authenticated,
            account=self._account_from(text),
            detail=text.splitlines()[0] if text else None,
        )

    @staticmethod
    def _account_from(text: str) -> str | None:
        for line in text.splitlines():
            lowered = line.lower()
            if "@" in line and ("logged in" in lowered or "account" in lowered):
                return line.strip()
        return None

    def login(self, *, no_browser: bool = False, timeout: float | None = None) -> CommandResult:
        if no_browser:
            # Codex exposes no headless login flag in this build; the browser is the
            # only supported path and it must run where a browser exists.
            raise Unsupported(
                "codex has no --no-browser login; run `codex login` on a host with a browser"
            )
        return self.run(["login"], timeout=timeout or 600.0)

    def logout(self) -> CommandResult:
        return self.run(["logout"], timeout=60.0)

    # -- sessions + models (app-server) ----------------------------------
    def sessions(self, *, limit: int = 20) -> list[VendorSession]:
        with _app_server(self.require_binary()) as client:
            reply = client.request("thread/list", {"limit": max(1, int(limit))}, timeout=60.0)
        rows = reply.get("data") if isinstance(reply, dict) else None
        if not isinstance(rows, list):
            raise Unsupported(
                f"codex thread/list returned an unexpected shape: {type(reply).__name__}")
        sessions: list[VendorSession] = []
        for entry in rows:
            if not isinstance(entry, dict):
                continue
            session_id = _first(entry, _ID_KEYS)
            if not session_id:
                continue
            sessions.append(VendorSession(
                vendor=self.name,
                session_id=session_id,
                title=_first(entry, _TITLE_KEYS) or "",
                updated_at=entry.get("updatedAt") or entry.get("recencyAt"),
                model=entry.get("model") if isinstance(entry.get("model"), str) else None,
                path=entry.get("path") if isinstance(entry.get("path"), str) else None,
            ))
        return sessions

    def _thread_call(self, method: str, session_id: str, timeout: float = 60.0) -> dict:
        if not session_id:
            raise Unsupported(f"{method} needs a session id")
        with _app_server(self.require_binary()) as client:
            try:
                reply = client.request(method, {"threadId": session_id}, timeout=timeout)
            except Exception as exc:  # the vendor's error text is the useful part
                raise Unsupported(f"codex {method} failed: {exc}") from exc
        return reply if isinstance(reply, dict) else {}

    def fork_session(self, session_id: str) -> VendorSession:
        reply = self._thread_call("thread/fork", session_id)
        thread = reply.get("thread")
        if not isinstance(thread, dict):
            thread = reply
        new_id = _first(thread, _ID_KEYS) or ""
        return VendorSession(
            vendor=self.name,
            session_id=new_id,
            title=_first(thread, _TITLE_KEYS) or "",
            extra={"forked_from": session_id},
        )

    def archive_session(self, session_id: str) -> CommandResult:
        self._thread_call("thread/archive", session_id)
        return CommandResult(0, f"archived {session_id}")

    def delete_session(self, session_id: str) -> CommandResult:
        self._thread_call("thread/delete", session_id)
        return CommandResult(0, f"deleted {session_id}")

    def compact_sessions(self, session_ids=()) -> CommandResult:
        targets = list(session_ids)
        if len(targets) != 1:
            raise Unsupported("codex compacts one thread at a time; pass exactly one id")
        self._thread_call("thread/compact/start", targets[0], timeout=180.0)
        return CommandResult(0, f"compaction started for {targets[0]}")

    def models(self) -> list[tuple[str, str]]:
        with _app_server(self.require_binary()) as client:
            reply = client.request("model/list", {}, timeout=60.0)
        rows = reply.get("data") if isinstance(reply, dict) else None
        if not isinstance(rows, list):
            raise Unsupported(
                f"codex model/list returned an unexpected shape: {type(reply).__name__}")
        catalog: list[tuple[str, str]] = []
        for entry in rows:
            if not isinstance(entry, dict):
                continue
            model_id = _first(entry, ("id", "model", "slug"))
            if not model_id:
                continue
            catalog.append((model_id, _first(entry, ("displayName", "name", "title")) or ""))
        return catalog

    # -- run / review (CLI) ----------------------------------------------
    def run_prompt(self, prompt, *, model=None, sandbox=None, cwd=None,
                   json_events=False, timeout=600.0, extra=(), mode=None,
                   settings=None, project=None, new_project=False, remote_agent=False,
                   continue_last=False, conversation=None, config=()) -> CommandResult:
        if not str(prompt or "").strip():
            raise Unsupported("run needs a prompt")
        unsupported = [name for name, value in (
            ("mode", mode), ("settings", settings), ("project", project),
            ("new_project", new_project), ("remote_agent", remote_agent),
            ("continue_last", continue_last), ("conversation", conversation),
        ) if value not in (None, False, "")]
        if unsupported:
            raise Unsupported(
                f"codex has no {'/'.join(unsupported)}; use --config key=value or --extra")
        args = ["exec"]
        if json_events:
            args.append("--json")
        if model:
            args += ["-m", str(model)]
        if sandbox:
            args += ["-s", str(sandbox)]
        if cwd:
            args += ["-C", str(cwd)]
        for item in config or ():
            args += ["-c", str(item)]
        args += [str(a) for a in extra]
        args.append(str(prompt))
        return self.run(args, timeout=timeout)

    def review(self, *, base=None, commit=None, uncommitted=False, prompt=None,
               timeout=900.0) -> CommandResult:
        args = ["review"]
        if uncommitted:
            args.append("--uncommitted")
        if base:
            args += ["--base", str(base)]
        if commit:
            args += ["--commit", str(commit)]
        if prompt:
            args.append(str(prompt))
        return self.run(args, timeout=timeout)

    # -- extensions (CLI) ------------------------------------------------
    def list_mcp(self) -> str:
        result = self.run(["mcp", "list"], timeout=90.0)
        if not result.ok:
            raise Unsupported(f"codex mcp list failed: {result.text() or result.returncode}")
        return result.text()

    def list_plugins(self) -> str:
        result = self.run(["plugin", "list"], timeout=90.0)
        if not result.ok:
            raise Unsupported(f"codex plugin list failed: {result.text() or result.returncode}")
        return result.text()

    # -- diagnostics (CLI) -----------------------------------------------
    def doctor(self) -> str:
        result = self.run(["doctor"], timeout=180.0)
        if not result.ok:
            raise Unsupported(f"codex doctor failed: {result.text() or result.returncode}")
        return result.text()

    def features(self) -> str:
        result = self.run(["features", "list"], timeout=60.0)
        if not result.ok:
            raise Unsupported(f"codex features list failed: {result.text() or result.returncode}")
        return result.text()

    def self_update(self) -> CommandResult:
        return self.run(["update"], timeout=900.0)

    # -- device ----------------------------------------------------------
    # codex remote-control: start / stop / pair (no status subcommand)
    remote_control_actions = ("start", "stop", "pair")


register(CodexCLI())
