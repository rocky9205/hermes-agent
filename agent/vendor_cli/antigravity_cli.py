"""Google Antigravity (``agy``) CLI adapter.

Antigravity carries authorization itself: the vendor binary owns the credential
store (``~/.antigravity`` / ``~/.config/antigravity``, or an isolated ``HOME``
when the profile isolates children), and ACP ``authenticate``/``logout`` are the
protocol-level equivalents of ``agy login``/``agy logout``.

Verified vendor surface used here:

* ``agy login --status`` — exit 0 signed in / 1 signed out, prints the account
* ``agy login [--no-browser]`` / ``agy logout``
* ``agy usage`` — quota report
* ``agy models`` — ``<id>\\t<display name>`` per line

Runtime turns use the ACP seam (``api_mode=antigravity_app_server``); this
adapter covers account and catalog verbs, not prompts.
"""

from __future__ import annotations

import datetime as _dt
import re

from .base import (
    CommandResult,
    Unsupported,
    VendorCLI,
    VendorSession,
    VendorStatus,
    register,
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# ``cb9185b4-…  1.7 MB    2026-12-13 06:28  idle    Hermes, 我来接这个校验位。``
_ROW_RE = re.compile(
    r"^(?P<id>[0-9a-fA-F-]{8,})\s+(?P<size>[\d.]+\s*[KMG]B)\s+"
    r"(?P<modified>\d{4}-\d{2}-\d{2} \d{2}:\d{2})\s+(?P<status>\S+)\s*(?P<title>.*)$")


def _parse_modified(text: str) -> float | None:
    try:
        return _dt.datetime.strptime(text.strip(), "%Y-%m-%d %H:%M").timestamp()
    except (ValueError, AttributeError):
        return None


class AntigravityCLI(VendorCLI):
    name = "antigravity"
    binary_name = "agy"
    aliases = ("antigravity-acp", "agy")
    extra_bin_dirs = ("~/.local/bin",)
    default_timeout = 900.0  # a browser login can sit open for a while

    def version(self) -> str | None:
        result = self.run(["--version"], timeout=20.0)
        text = result.text()
        return text.splitlines()[0].strip() if text else None

    def status(self) -> VendorStatus:
        binary = self.resolve_binary()
        if not binary:
            return VendorStatus(vendor=self.name, detail="agy is not installed")
        version = self.version()
        result = self.run(["login", "--status"], timeout=60.0)
        text = result.text()
        account = None
        match = _EMAIL_RE.search(text)
        if match:
            account = match.group(0)
        return VendorStatus(
            vendor=self.name,
            binary=binary,
            version=version,
            authenticated=result.returncode == 0,
            account=account,
            detail=text.splitlines()[0] if text else None,
        )

    def login(self, *, no_browser: bool = False, timeout: float | None = None) -> CommandResult:
        args = ["login"] + (["--no-browser"] if no_browser else [])
        return self.run(args, timeout=timeout or 600.0)

    def logout(self) -> CommandResult:
        return self.run(["logout"], timeout=120.0)

    def usage(self) -> str:
        result = self.run(["usage"], timeout=90.0)
        if not result.ok:
            raise Unsupported(f"agy usage failed: {result.text() or result.returncode}")
        return result.text()

    def models(self) -> list[tuple[str, str]]:
        result = self.run(["models"], timeout=120.0)
        if not result.ok:
            raise Unsupported(f"agy models failed: {result.text() or result.returncode}")
        catalog: list[tuple[str, str]] = []
        for line in result.stdout.splitlines():
            line = line.strip()
            if not line or line.lower().startswith("fetching"):
                continue
            parts = re.split(r"\s{2,}|\t", line, maxsplit=1)
            model_id = parts[0].strip()
            label = parts[1].strip() if len(parts) > 1 else ""
            if model_id and not model_id.startswith("-"):
                catalog.append((model_id, label))
        return catalog

    # -- sessions (CLI: agy conversations) -------------------------------
    def sessions(self, *, limit: int = 20) -> list[VendorSession]:
        result = self.run(["conversations", "list"], timeout=120.0)
        if not result.ok:
            raise Unsupported(f"agy conversations list failed: {result.text() or result.returncode}")
        sessions: list[VendorSession] = []
        for line in result.stdout.splitlines():
            match = _ROW_RE.match(line)
            if not match:
                continue
            session_id, _size, modified, _status, title = match.groups()
            sessions.append(VendorSession(
                vendor=self.name,
                session_id=session_id,
                title=(title or "").strip(),
                updated_at=_parse_modified(modified),
            ))
            if len(sessions) >= max(1, int(limit)):
                break
        return sessions

    def delete_session(self, session_id: str) -> CommandResult:
        if not session_id:
            raise Unsupported("delete needs a conversation id")
        return self.run(["conversations", "clean", session_id, "-y"], timeout=180.0)

    def compact_sessions(self, session_ids=()) -> CommandResult:
        args = ["conversations", "compact", *[str(i) for i in session_ids if str(i).strip()]]
        return self.run(args, timeout=600.0)

    def clean_sessions(
        self, *, older_than: str | None = None, min_size: str | None = None,
        keep_recent: int | None = None, dry_run: bool = True,
    ) -> CommandResult:
        """Bulk cleanup; ``dry_run`` defaults to True so a caller must opt in to deleting."""
        args = ["conversations", "clean"]
        if older_than:
            args += ["--older-than", older_than]
        if min_size:
            args += ["--min-size", min_size]
        if keep_recent is not None:
            args += ["--keep-recent", str(int(keep_recent))]
        if dry_run:
            args.append("--dry-run")
        else:
            args.append("-y")
        return self.run(args, timeout=600.0)

    # -- run (print mode) ------------------------------------------------
    def run_prompt(self, prompt, *, model=None, sandbox=None, cwd=None,
                   json_events=False, timeout=600.0, extra=(), mode=None,
                   settings=None, project=None, new_project=False, remote_agent=False,
                   continue_last=False, conversation=None, config=()) -> CommandResult:
        """One-shot ``agy -p``. ``cwd`` is expressed as ``--add-dir`` (agy's workspace model)."""
        if not str(prompt or "").strip():
            raise Unsupported("run needs a prompt")
        if config:
            raise Unsupported(
                "agy has no -c key=value; use --settings '<json>' or --extra")
        args: list[str] = []
        if model:
            args += ["--model", str(model)]
        if sandbox:
            args.append("--sandbox")
        if cwd:
            args += ["--add-dir", str(cwd)]
        if mode:
            args += ["--mode", str(mode)]
        if settings:
            args += ["--settings", str(settings)]
        if project:
            args += ["--project", str(project)]
        if new_project:
            args.append("--new-project")
        if remote_agent:
            args.append("--remote-agent")
        if continue_last:
            args.append("--continue")
        if conversation:
            args += ["--conversation", str(conversation)]
        args += ["--output-format", "json" if json_events else "text"]
        args += [str(a) for a in extra]
        args += ["-p", str(prompt)]
        return self.run(args, timeout=timeout)

    def review(self, **_kwargs) -> CommandResult:
        # agy has no review subcommand; plan mode is the closest gesture and is
        # exposed through run_prompt(--mode plan), not faked here.
        raise Unsupported(
            "agy has no review verb; use `cli-run --extra '--mode=plan'` for a read-only pass")

    # -- extensions ------------------------------------------------------
    def list_mcp(self) -> str:
        result = self.run(["mcp", "list"], timeout=90.0)
        if not result.ok:
            raise Unsupported(f"agy mcp list failed: {result.text() or result.returncode}")
        return result.text()

    def list_plugins(self) -> str:
        result = self.run(["plugin", "list"], timeout=90.0)
        if not result.ok:
            raise Unsupported(f"agy plugin list failed: {result.text() or result.returncode}")
        return result.text()

    # -- diagnostics -----------------------------------------------------
    def changelog(self) -> str:
        result = self.run(["changelog"], timeout=90.0)
        if not result.ok:
            raise Unsupported(f"agy changelog failed: {result.text() or result.returncode}")
        return result.text()

    def self_update(self) -> CommandResult:
        return self.run(["update"], timeout=900.0)

    # -- device ----------------------------------------------------------
    # agy remote-control: start / status / stop (no pairing code)
    remote_control_actions = ("start", "status", "stop")

    def mic_serve(self, *, addr: str | None = None) -> CommandResult:
        # agy mic-serve is a foreground server serving this host's microphone over
        # HTTP; it does not daemonise, so it is not something a short-lived CLI call
        # should start. Report the supported flag instead of blocking a turn.
        raise Unsupported(
            "agy mic-serve is a foreground server (default 127.0.0.1:4713); "
            "run `agy mic-serve` in its own terminal")


register(AntigravityCLI())
