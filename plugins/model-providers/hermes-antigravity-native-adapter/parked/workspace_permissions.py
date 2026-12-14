"""Fail-closed launch contract for the opt-in workspace permission mode."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path


def workspace_mode_for_args(
    args: Sequence[str], *, native_tools: bool, native_cwd: str
) -> bool:
    if not native_tools or not native_cwd or not os.path.isabs(native_cwd):
        return False
    return tuple(args) == ("acp", "--sandbox", "--add-dir", os.path.realpath(native_cwd))


def require_workspace_settings(cwd: str, path: Path | None = None) -> None:
    """Refuse automatic execution if the shared CLI policy drifts."""
    settings = path or Path.home() / ".gemini/antigravity-cli/settings.json"
    try:
        config = json.loads(settings.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError("Antigravity workspace permissions require readable CLI settings") from exc
    allow = (config.get("permissions") or {}).get("allow", [])
    expected_allow = [f"write_file({os.path.realpath(cwd)})"]
    if (
        config.get("agentMode") != "accept-edits"
        or config.get("enableTerminalSandbox") is not True
        or config.get("toolPermission") != "proceed-in-sandbox"
        or config.get("allowNonWorkspaceAccess") in (True, "on")
        or allow != expected_allow
    ):
        raise ValueError("Antigravity workspace CLI settings are not the approved sandbox policy")
