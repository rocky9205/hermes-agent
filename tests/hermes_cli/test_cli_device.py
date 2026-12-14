"""Tests for the ``cli-device`` family (remote-control / mic-serve)."""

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


def _adapter(cls):
    adapter = cls()
    adapter.extra_bin_dirs = ("__none__",)
    return adapter


def test_codex_remote_control_start_argv(bin_dir, tmp_path):
    record = tmp_path / "argv.txt"
    _fake_binary(bin_dir, "codex", f'echo "$@" > {record}\necho "started"\nexit 0\n')
    result = _adapter(CodexCLI).remote_control("start")
    assert result.ok
    assert record.read_text().strip() == "remote-control start"


def test_codex_has_no_remote_control_status(bin_dir):
    _fake_binary(bin_dir, "codex", "exit 0\n")
    with pytest.raises(Unsupported) as excinfo:
        _adapter(CodexCLI).remote_control("status")
    assert "known:" in str(excinfo.value)


def test_agy_remote_control_status_allowed(bin_dir, tmp_path):
    record = tmp_path / "argv.txt"
    _fake_binary(bin_dir, "agy", f'echo "$@" > {record}\necho "daemon: stopped"\nexit 0\n')
    result = _adapter(AntigravityCLI).remote_control("status")
    assert result.text() == "daemon: stopped"
    assert record.read_text().strip() == "remote-control status"


def test_agy_has_no_pair_action(bin_dir):
    _fake_binary(bin_dir, "agy", "exit 0\n")
    with pytest.raises(Unsupported):
        _adapter(AntigravityCLI).remote_control("pair")


def test_mic_serve_is_refused_with_guidance(bin_dir):
    _fake_binary(bin_dir, "agy", "exit 0\n")
    with pytest.raises(Unsupported) as excinfo:
        _adapter(AntigravityCLI).mic_serve()
    assert "foreground" in str(excinfo.value)
    with pytest.raises(Unsupported):
        _adapter(CodexCLI).mic_serve()


def test_cli_device_start_requires_yes(bin_dir, capsys):
    _fake_binary(bin_dir, "codex", "exit 0\n")
    code = cli_run.cmd_device(argparse.Namespace(
        vendor="codex", device_action="remote-control", action="start", yes=False, json=False))
    assert code == cli_run.EXIT_UNSUPPORTED
    assert "confirm" in capsys.readouterr().err


def test_cli_device_start_runs_with_yes(bin_dir, capsys):
    _fake_binary(bin_dir, "codex", 'echo "daemon up"\nexit 0\n')
    code = cli_run.cmd_device(argparse.Namespace(
        vendor="codex", device_action="remote-control", action="start", yes=True, json=True))
    payload = json.loads(capsys.readouterr().out)
    assert code == cli_run.EXIT_OK
    assert payload["ok"] is True


def test_cli_device_status_needs_no_yes(bin_dir, capsys):
    _fake_binary(bin_dir, "agy", 'echo "running"\nexit 0\n')
    code = cli_run.cmd_device(argparse.Namespace(
        vendor="antigravity", device_action="remote-control", action="status", yes=False,
        json=False))
    assert code == cli_run.EXIT_OK
    assert "running" in capsys.readouterr().out
