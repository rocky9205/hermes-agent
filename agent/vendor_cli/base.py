"""Shared interface for the vendor CLIs Hermes drives.

Design rules (see ``docs/design/vendor-cli-parity.md``):

* A verb the vendor does not offer raises :class:`Unsupported` — never a silent
  no-op, never a fabricated answer.
* Status is read from the vendor (its own status command or an ACP probe), never
  from Hermes' credential pool and never by opening vendor credential files.
* Every call is bounded by a timeout; a hung vendor binary must not hang a turn.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Optional, Sequence


class Unsupported(RuntimeError):
    """The vendor does not expose this operation, or cannot perform it here."""


@dataclass(frozen=True)
class VendorStatus:
    """What a vendor reports about itself. ``None`` means "the vendor said nothing"."""

    vendor: str
    binary: Optional[str] = None
    version: Optional[str] = None
    authenticated: Optional[bool] = None
    account: Optional[str] = None
    detail: Optional[str] = None

    @property
    def installed(self) -> bool:
        return self.binary is not None

    def as_dict(self) -> dict:
        return {
            "vendor": self.vendor,
            "installed": self.installed,
            "binary": self.binary,
            "version": self.version,
            "authenticated": self.authenticated,
            "account": self.account,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class VendorSession:
    """One stored conversation as the vendor reports it."""

    vendor: str
    session_id: str
    title: str = ""
    updated_at: Optional[float] = None
    model: Optional[str] = None
    path: Optional[str] = None
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "vendor": self.vendor,
            "id": self.session_id,
            "title": self.title,
            "updated_at": self.updated_at,
            "model": self.model,
            "path": self.path,
            "extra": self.extra,
        }


@dataclass
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def text(self) -> str:
        return (self.stdout or self.stderr or "").strip()


class VendorCLI:
    """Base adapter: binary resolution plus a bounded subprocess runner."""

    name: str = ""
    #: Executable name when it differs from the vendor id (``antigravity`` → ``agy``).
    binary_name: str = ""
    #: Names a user may type on the command line, all resolving to this adapter.
    aliases: Sequence[str] = ()
    #: Extra locations to look in before falling back to ``PATH``.
    extra_bin_dirs: Sequence[str] = ()
    default_timeout: float = 120.0

    # -- binary ---------------------------------------------------------
    @property
    def executable(self) -> str:
        return self.binary_name or self.name

    def resolve_binary(self) -> Optional[str]:
        for directory in self.extra_bin_dirs:
            candidate = os.path.join(os.path.expanduser(directory), self.executable)
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                return candidate
        return shutil.which(self.executable)

    def require_binary(self) -> str:
        binary = self.resolve_binary()
        if not binary:
            raise Unsupported(f"{self.executable} is not installed or not on PATH")
        return binary

    # -- process --------------------------------------------------------
    def run(
        self,
        args: Sequence[str],
        *,
        timeout: Optional[float] = None,
        env: Optional[dict] = None,
        stdin: Optional[str] = None,
    ) -> CommandResult:
        binary = self.require_binary()
        merged = dict(os.environ)
        if env:
            merged.update(env)
        try:
            done = subprocess.run(
                [binary, *args],
                capture_output=True,
                text=True,
                timeout=timeout or self.default_timeout,
                env=merged,
                input=stdin,
                stdin=None if stdin is not None else subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired as exc:
            raise Unsupported(
                f"{self.name} {' '.join(args)} timed out after {timeout or self.default_timeout}s"
            ) from exc
        except OSError as exc:
            raise Unsupported(f"{self.name} could not be started: {exc}") from exc
        return CommandResult(done.returncode, done.stdout or "", done.stderr or "")

    # -- verbs ----------------------------------------------------------
    def status(self) -> VendorStatus:
        raise NotImplementedError

    def login(self, *, no_browser: bool = False, timeout: Optional[float] = None) -> CommandResult:
        raise Unsupported(f"{self.name} has no login verb in this build")

    def logout(self) -> CommandResult:
        raise Unsupported(f"{self.name} has no logout verb in this build")

    def usage(self) -> str:
        raise Unsupported(f"{self.name} exposes no usage command")

    def models(self) -> list[tuple[str, str]]:
        raise Unsupported(f"{self.name} exposes no model catalog command")

    # -- sessions -------------------------------------------------------
    def sessions(self, *, limit: int = 20) -> list[VendorSession]:
        raise Unsupported(f"{self.name} exposes no session listing")

    def fork_session(self, session_id: str) -> VendorSession:
        raise Unsupported(f"{self.name} cannot fork a session")

    def archive_session(self, session_id: str) -> CommandResult:
        raise Unsupported(f"{self.name} cannot archive a session")

    def delete_session(self, session_id: str) -> CommandResult:
        raise Unsupported(f"{self.name} cannot delete a session")

    def compact_sessions(self, session_ids: Sequence[str] = ()) -> CommandResult:
        raise Unsupported(f"{self.name} cannot compact sessions")

    # -- run / review ---------------------------------------------------
    def run_prompt(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        sandbox: Optional[str] = None,
        cwd: Optional[str] = None,
        json_events: bool = False,
        timeout: float = 600.0,
        extra: Sequence[str] = (),
        mode: Optional[str] = None,
        settings: Optional[str] = None,
        project: Optional[str] = None,
        new_project: bool = False,
        remote_agent: bool = False,
        continue_last: bool = False,
        conversation: Optional[str] = None,
        config: Sequence[str] = (),
    ) -> CommandResult:
        raise Unsupported(f"{self.name} has no one-shot run verb")

    def review(
        self,
        *,
        base: Optional[str] = None,
        commit: Optional[str] = None,
        uncommitted: bool = False,
        prompt: Optional[str] = None,
        timeout: float = 900.0,
    ) -> CommandResult:
        raise Unsupported(f"{self.name} has no review verb")

    # -- extensions -----------------------------------------------------
    def list_mcp(self) -> str:
        raise Unsupported(f"{self.name} exposes no MCP listing")

    def list_plugins(self) -> str:
        raise Unsupported(f"{self.name} exposes no plugin listing")

    # -- diagnostics -----------------------------------------------------
    def doctor(self) -> str:
        raise Unsupported(f"{self.name} has no doctor verb")

    def features(self) -> str:
        raise Unsupported(f"{self.name} exposes no feature flags")

    def changelog(self) -> str:
        raise Unsupported(f"{self.name} has no changelog verb")

    def self_update(self) -> CommandResult:
        raise Unsupported(f"{self.name} cannot self-update from here")

    # -- device / remote control ------------------------------------------
    remote_control_actions: tuple[str, ...] = ()

    def remote_control(self, action: str, *, timeout: float = 120.0) -> CommandResult:
        if not action or action not in self.remote_control_actions:
            known = ", ".join(self.remote_control_actions) or "none"
            raise Unsupported(
                f"{self.name} remote-control has no {action!r} action (known: {known})")
        return self.run(["remote-control", action], timeout=timeout)

    def mic_serve(self, *, addr: str | None = None) -> CommandResult:
        raise Unsupported(f"{self.name} has no mic-serve verb")

    # -- helpers --------------------------------------------------------
    def version(self) -> Optional[str]:
        try:
            result = self.run(["--version"], timeout=20.0)
        except Unsupported:
            return None
        text = result.text()
        return text.splitlines()[0].strip() if text else None


_REGISTRY: dict[str, VendorCLI] = {}


def register(adapter: VendorCLI) -> VendorCLI:
    for key in (adapter.name, *adapter.aliases):
        _REGISTRY[key.lower()] = adapter
    return adapter


def get_vendor(name: str) -> VendorCLI:
    key = (name or "").strip().lower()
    if key not in _REGISTRY:
        _load_builtin()
    adapter = _REGISTRY.get(key)
    if adapter is None:
        raise Unsupported(
            f"unknown vendor {name!r}; known: {', '.join(vendor_names())}"
        )
    return adapter


def vendor_names() -> list[str]:
    if not _REGISTRY:
        _load_builtin()
    seen: list[str] = []
    for adapter in _REGISTRY.values():
        if adapter.name not in seen:
            seen.append(adapter.name)
    return seen


def _load_builtin() -> None:
    """Import the shipped adapters once, on first use (keeps import cost off startup)."""
    from . import antigravity_cli, codex_cli  # noqa: F401  (registration side effect)
