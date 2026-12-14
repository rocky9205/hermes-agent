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

import re

from .base import CommandResult, Unsupported, VendorCLI, VendorStatus, register

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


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


register(AntigravityCLI())
