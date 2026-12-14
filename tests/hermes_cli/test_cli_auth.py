"""Tests for the vendor CLI adapters and ``hermes cli-auth``.

Every test drives a fake vendor binary placed on PATH, so nothing here touches a
real Codex or Antigravity install and no credentials are read.
"""

from __future__ import annotations

import argparse
import json
import os
import stat

import pytest

from agent.vendor_cli import Unsupported, get_vendor
from agent.vendor_cli.antigravity_cli import AntigravityCLI
from agent.vendor_cli.codex_cli import CodexCLI
from hermes_cli.subcommands import cli_auth


def _fake_binary(directory, name, body: str):
    path = directory / name
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


@pytest.fixture
def bin_dir(tmp_path, monkeypatch):
    directory = tmp_path / "bin"
    directory.mkdir()
    monkeypatch.setenv("PATH", f"{directory}:/usr/bin:/bin")
    monkeypatch.setenv("HOME", str(tmp_path))
    return directory


def _adapter(cls):
    adapter = cls()
    adapter.extra_bin_dirs = ("__nonexistent__",)  # force PATH lookup
    return adapter


# -- codex -----------------------------------------------------------------

def test_codex_status_signed_in(bin_dir):
    _fake_binary(bin_dir, "codex", """
if [ "$1" = "--version" ]; then echo "codex-cli 9.9.9"; exit 0; fi
if [ "$1" = "login" ] && [ "$2" = "status" ]; then echo "Logged in using ChatGPT"; exit 0; fi
exit 0
""")
    status = _adapter(CodexCLI).status()
    assert status.installed and status.version == "9.9.9"
    assert status.authenticated is True


def test_codex_status_signed_out(bin_dir):
    _fake_binary(bin_dir, "codex", """
if [ "$1" = "login" ] && [ "$2" = "status" ]; then
  echo "Not logged in. Run 'codex login'."; exit 1; fi
exit 0
""")
    status = _adapter(CodexCLI).status()
    assert status.authenticated is False


def test_codex_usage_is_unsupported(bin_dir):
    _fake_binary(bin_dir, "codex", "exit 0\n")
    with pytest.raises(Unsupported):
        _adapter(CodexCLI).usage()


def test_codex_login_no_browser_is_refused(bin_dir):
    _fake_binary(bin_dir, "codex", "exit 0\n")
    with pytest.raises(Unsupported):
        _adapter(CodexCLI).login(no_browser=True)


def test_missing_binary_reports_not_installed(bin_dir):
    status = _adapter(CodexCLI).status()
    assert status.installed is False
    assert status.binary is None
    assert cli_auth.cmd_status(argparse.Namespace(vendor="codex", json=False)) == cli_auth.EXIT_NOT_INSTALLED


# -- antigravity -----------------------------------------------------------

def test_antigravity_status_signed_in(bin_dir):
    _fake_binary(bin_dir, "agy", """
if [ "$1" = "--version" ]; then echo "1.5.30"; exit 0; fi
if [ "$1" = "login" ] && [ "$2" = "--status" ]; then
  echo "Signed in as rocky@example.com"; exit 0; fi
exit 0
""")
    status = _adapter(AntigravityCLI).status()
    assert status.version == "1.5.30"
    assert status.authenticated is True
    assert status.account == "rocky@example.com"


def test_antigravity_status_signed_out(bin_dir):
    _fake_binary(bin_dir, "agy", """
if [ "$1" = "login" ] && [ "$2" = "--status" ]; then echo "Not signed in"; exit 1; fi
exit 0
""")
    status = _adapter(AntigravityCLI).status()
    assert status.authenticated is False
    assert status.account is None


def test_antigravity_models_parses_catalog(bin_dir):
    _fake_binary(bin_dir, "agy", """
if [ "$1" = "models" ]; then
  echo "Fetching available models..."
  echo "gemini-4-neon-high\\tGemini 4 Neon (High)"
  echo "gemini-4-carbon-medium\\tGemini 4 Carbon (Medium)"
  exit 0; fi
exit 0
""")
    catalog = _adapter(AntigravityCLI).models()
    assert catalog == [
        ("gemini-4-neon-high", "Gemini 4 Neon (High)"),
        ("gemini-4-carbon-medium", "Gemini 4 Carbon (Medium)"),
    ]


def test_antigravity_login_passes_no_browser(bin_dir, tmp_path):
    record = tmp_path / "argv.txt"
    _fake_binary(bin_dir, "agy", f'echo "$@" > {record}\nexit 0\n')
    _adapter(AntigravityCLI).login(no_browser=True)
    assert record.read_text().strip() == "login --no-browser"


def test_antigravity_logout_runs_vendor_command(bin_dir, tmp_path):
    record = tmp_path / "argv.txt"
    _fake_binary(bin_dir, "agy", f'echo "$@" > {record}\nexit 0\n')
    assert _adapter(AntigravityCLI).logout().ok
    assert record.read_text().strip() == "logout"


# -- registry + CLI --------------------------------------------------------

def test_registry_aliases_resolve_to_the_same_adapter():
    assert get_vendor("codex") is get_vendor("openai-codex")
    assert get_vendor("antigravity") is get_vendor("agy")
    with pytest.raises(Unsupported):
        get_vendor("nope")


def test_cli_status_json(bin_dir, capsys):
    _fake_binary(bin_dir, "agy", """
if [ "$1" = "--version" ]; then echo "1.5.30"; exit 0; fi
if [ "$1" = "login" ] && [ "$2" = "--status" ]; then echo "Signed in as a@b.co"; exit 0; fi
exit 0
""")
    code = cli_auth.cmd_status(argparse.Namespace(vendor="antigravity", json=True))
    payload = json.loads(capsys.readouterr().out)
    assert code == cli_auth.EXIT_OK
    assert payload["authenticated"] is True
    assert payload["account"] == "a@b.co"


def test_cli_login_warns_when_vendor_still_signed_out(bin_dir, capsys):
    _fake_binary(bin_dir, "agy", """
if [ "$1" = "login" ] && [ "$2" = "--status" ]; then exit 1; fi
exit 0
""")
    code = cli_auth.cmd_login(
        argparse.Namespace(vendor="antigravity", json=False, no_browser=True, timeout=5))
    assert code == cli_auth.EXIT_VENDOR_FAILURE
    assert "still reports" in capsys.readouterr().out


def test_cli_usage_unsupported_exit_code(bin_dir):
    _fake_binary(bin_dir, "codex", "exit 0\n")
    code = cli_auth.cmd_usage(argparse.Namespace(vendor="codex", json=False))
    assert code == cli_auth.EXIT_UNSUPPORTED
