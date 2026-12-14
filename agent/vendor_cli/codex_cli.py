"""OpenAI Codex CLI adapter.

Codex owns its own auth (``~/.codex/auth.json``, written by ``codex login``) and
its own session store. This adapter only shells out to the CLI and parses exit
codes / first lines of output — it never opens the credential file.

Runtime turns do not go through here: they use the app-server seam
(``api_mode=codex_app_server``). This adapter covers the *account and catalog*
verbs the runtime seam does not carry.
"""

from __future__ import annotations

import re

from .base import CommandResult, Unsupported, VendorCLI, VendorStatus, register

_VERSION_RE = re.compile(r"(\d+\.\d+\.\d+[^\s]*)")
_LOGGED_IN_RE = re.compile(r"logged in", re.IGNORECASE)
_LOGGED_OUT_RE = re.compile(r"not logged in|no codex credentials", re.IGNORECASE)


class CodexCLI(VendorCLI):
    name = "codex"
    aliases = ("openai-codex",)
    extra_bin_dirs = ("~/.local/bin",)
    default_timeout = 900.0  # a browser login can sit open for a while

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


register(CodexCLI())
