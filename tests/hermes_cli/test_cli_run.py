"""Tests for ``hermes cli-run`` / ``cli-review`` / ``cli-ext``.

Argument construction is asserted against fake binaries, so the exact vendor
flags stay pinned without spending quota on a real turn.
"""

from __future__ import annotations

import argparse
import json
import stat

import pytest

from agent.vendor_cli import Unsupported
from agent.vendor_cli.antigravity_cli import AntigravityCLI
from agent.vendor_cli.codex_cli import CodexCLI
from hermes_cli.subcommands import cli_run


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


def _argv_recording(bin_dir, tmp_path, name, stdout="ok"):
    record = tmp_path / "argv.txt"
    _fake_binary(bin_dir, name, f'echo "$@" > {record}\necho "{stdout}"\nexit 0\n')
    return record


def _codex():
    adapter = CodexCLI()
    adapter.extra_bin_dirs = ("__none__",)
    return adapter


def _agy():
    adapter = AntigravityCLI()
    adapter.extra_bin_dirs = ("__none__",)
    return adapter


# -- codex ----------------------------------------------------------------

def test_codex_run_builds_exec_argv(bin_dir, tmp_path):
    record = _argv_recording(bin_dir, tmp_path, "codex")
    result = _codex().run_prompt("fix the bug", model="gpt-6-sol",
                                 sandbox="danger-full-access", cwd="/tmp",
                                 json_events=True)
    assert result.ok
    assert record.read_text().strip() == (
        "exec --json -m gpt-6-sol -s danger-full-access -C /tmp fix the bug")


def test_codex_run_requires_prompt(bin_dir):
    _fake_binary(bin_dir, "codex", "exit 0\n")
    with pytest.raises(Unsupported):
        _codex().run_prompt("   ")


def test_codex_review_flags(bin_dir, tmp_path):
    record = _argv_recording(bin_dir, tmp_path, "codex")
    _codex().review(uncommitted=True)
    assert record.read_text().strip() == "review --uncommitted"
    _codex().review(base="main", prompt="focus on auth")
    assert record.read_text().strip() == "review --base main focus on auth"


def test_codex_mcp_and_plugin_listing(bin_dir):
    _fake_binary(bin_dir, "codex", 'echo "listing-ok"\nexit 0\n')
    assert _codex().list_mcp() == "listing-ok"
    assert _codex().list_plugins() == "listing-ok"


# -- antigravity ----------------------------------------------------------

def test_agy_run_builds_print_argv(bin_dir, tmp_path):
    record = _argv_recording(bin_dir, tmp_path, "agy")
    result = _agy().run_prompt("hello", model="gemini-4-neon-high", sandbox=True,
                               cwd="/work", json_events=True)
    assert result.ok
    assert record.read_text().strip() == (
        "--model gemini-4-neon-high --sandbox --add-dir /work "
        "--output-format json -p hello")


def test_agy_run_text_output_by_default(bin_dir, tmp_path):
    record = _argv_recording(bin_dir, tmp_path, "agy")
    _agy().run_prompt("hello")
    assert "--output-format text" in record.read_text()


def test_agy_review_is_unsupported(bin_dir):
    _fake_binary(bin_dir, "agy", "exit 0\n")
    with pytest.raises(Unsupported) as excinfo:
        _agy().review()
    assert "plan" in str(excinfo.value)


# -- CLI surface ----------------------------------------------------------

def _run_args(**over):
    base = dict(vendor="antigravity", prompt="hi", model=None, sandbox=None, cwd=None,
                events=False, timeout=30.0, extra=None, json=False, mode=None,
                settings=None, project=None, new_project=False, remote_agent=False,
                continue_last=False, conversation=None, config=None)
    base.update(over)
    return argparse.Namespace(**base)


def test_cli_run_passes_through(bin_dir, capsys):
    _fake_binary(bin_dir, "agy", 'echo "收到"\nexit 0\n')
    code = cli_run.cmd_run(_run_args())
    assert code == cli_run.EXIT_OK
    assert "收到" in capsys.readouterr().out


def test_cli_run_failure_exit_code(bin_dir):
    _fake_binary(bin_dir, "agy", 'echo "boom" >&2\nexit 1\n')
    assert cli_run.cmd_run(_run_args()) == cli_run.EXIT_VENDOR_FAILURE


def test_agy_run_carries_session_parameters(bin_dir, tmp_path):
    record = _argv_recording(bin_dir, tmp_path, "agy")
    _agy().run_prompt("go", mode="plan", settings='{"a":1}', project="p1",
                      new_project=True, remote_agent=True, continue_last=True,
                      conversation="c1")
    argv = record.read_text()
    for flag in ("--mode plan", "--settings", "--project p1", "--new-project",
                 "--remote-agent", "--continue", "--conversation c1"):
        assert flag in argv


def test_codex_rejects_agy_only_parameters(bin_dir):
    _fake_binary(bin_dir, "codex", "exit 0\n")
    with pytest.raises(Unsupported) as excinfo:
        _codex().run_prompt("go", mode="plan")
    assert "mode" in str(excinfo.value)


def test_codex_config_flag(bin_dir, tmp_path):
    record = _argv_recording(bin_dir, tmp_path, "codex")
    _codex().run_prompt("go", config=["model_reasoning_effort=high"])
    assert "-c model_reasoning_effort=high" in record.read_text()


def test_diag_readonly_passthrough(bin_dir, capsys):
    _fake_binary(bin_dir, "codex", 'echo "doctor-ok"\nexit 0\n')
    code = cli_run.cmd_diag(argparse.Namespace(vendor="codex", json=False,
                                               diag_action="doctor"))
    assert code == cli_run.EXIT_OK
    assert "doctor-ok" in capsys.readouterr().out


def test_diag_update_requires_yes(bin_dir, capsys):
    _fake_binary(bin_dir, "codex", "exit 0\n")
    code = cli_run.cmd_diag(argparse.Namespace(vendor="codex", json=False,
                                               diag_action="update", yes=False))
    assert code == cli_run.EXIT_UNSUPPORTED
    assert "destructive" in capsys.readouterr().err


def test_cli_ext_json(bin_dir, capsys):
    _fake_binary(bin_dir, "agy", 'echo "No MCP servers configured."\nexit 0\n')
    code = cli_run.cmd_mcp_list(argparse.Namespace(vendor="antigravity", json=True))
    payload = json.loads(capsys.readouterr().out)
    assert code == cli_run.EXIT_OK
    assert payload["output"].startswith("No MCP")


def test_cli_review_unsupported_exit_code(bin_dir):
    _fake_binary(bin_dir, "agy", "exit 0\n")
    code = cli_run.cmd_review(argparse.Namespace(
        vendor="antigravity", base=None, commit=None, uncommitted=False,
        prompt=None, timeout=10.0, json=False))
    assert code == cli_run.EXIT_UNSUPPORTED
