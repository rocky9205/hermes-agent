"""Tests for ``hermes cli-session`` and the session verbs on both adapters.

Codex is exercised through a fake app-server client (no binary, no JSON-RPC);
Antigravity through a fake ``agy`` binary on PATH.
"""

from __future__ import annotations

import argparse
import json
import stat

import pytest

from agent.vendor_cli import codex_cli as codex_module
from agent.vendor_cli.antigravity_cli import AntigravityCLI
from agent.vendor_cli.codex_cli import CodexCLI
from hermes_cli.subcommands import cli_session

AGY_LIST = """Saved conversations: 3 (total 2.1 MB)

ID                                    SIZE      MODIFIED          STATUS  TITLE
cb9185b4-cf4a-4c67-b2a0-4b7cd2e3743b  1.7 MB    2026-12-13 06:28  idle    Hermes, 我来接这个校验位。
6a5724cb-05a7-411a-9ace-624478f31d73  928.0 KB  2026-12-13 09:55  idle    Checking AI Availability
0b2318f7-42af-423b-96ab-842c15aed5d9  896.0 KB  2026-12-13 06:13  idle    我这边使用的是 Antigravity 模型
"""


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


def _agy():
    adapter = AntigravityCLI()
    adapter.extra_bin_dirs = ("__none__",)
    return adapter


class _FakeClient:
    """Stands in for CodexAppServerClient; records the requests it receives."""

    def __init__(self, replies, calls):
        self._replies = replies
        self._calls = calls

    def initialize(self):
        self._calls.append(("initialize", None))

    def request(self, method, params=None, timeout=30.0):
        self._calls.append((method, params))
        reply = self._replies.get(method);
        if isinstance(reply, Exception):
            raise reply
        return reply if reply is not None else {}

    def close(self):
        self._calls.append(("close", None))


@pytest.fixture
def fake_codex(monkeypatch):
    """Patch the app-server factory so codex verbs run without a binary."""
    calls: list = []

    def install(replies):
        import contextlib

        @contextlib.contextmanager
        def _ctx(_bin):
            yield _FakeClient(replies, calls)

        monkeypatch.setattr(codex_module, "_app_server", _ctx)
        monkeypatch.setattr(CodexCLI, "require_binary", lambda self: "/fake/codex")
        return calls

    return install


# -- antigravity session parsing ------------------------------------------

def test_antigravity_sessions_parsed(bin_dir):
    _fake_binary(bin_dir, "agy", f"cat <<'EOF'\n{AGY_LIST}EOF\nexit 0\n")
    sessions = _agy().sessions(limit=10)
    assert [s.session_id for s in sessions] == [
        "cb9185b4-cf4a-4c67-b2a0-4b7cd2e3743b",
        "6a5724cb-05a7-411a-9ace-624478f31d73",
        "0b2318f7-42af-423b-96ab-842c15aed5d9",
    ]
    assert sessions[0].title.startswith("Hermes")
    assert sessions[0].updated_at is not None


def test_antigravity_sessions_respect_limit(bin_dir):
    _fake_binary(bin_dir, "agy", f"cat <<'EOF'\n{AGY_LIST}EOF\nexit 0\n")
    assert len(_agy().sessions(limit=2)) == 2


def test_antigravity_delete_passes_yes_flag(bin_dir, tmp_path):
    record = tmp_path / "argv.txt"
    _fake_binary(bin_dir, "agy", f'echo "$@" > {record}\nexit 0\n')
    _agy().delete_session("abc-123")
    assert record.read_text().strip() == "conversations clean abc-123 -y"


def test_antigravity_clean_defaults_to_dry_run(bin_dir, tmp_path):
    record = tmp_path / "argv.txt"
    _fake_binary(bin_dir, "agy", f'echo "$@" > {record}\nexit 0\n')
    _agy().clean_sessions(older_than="30d")
    assert "--dry-run" in record.read_text()
    _agy().clean_sessions(older_than="30d", dry_run=False)
    assert "-y" in record.read_text()


# -- codex session verbs ---------------------------------------------------

def test_codex_sessions_normalised(fake_codex):
    calls = fake_codex({"thread/list": {"data": [
        {"id": "t1", "preview": "hello", "updatedAt": 100, "model": "gpt-6-sol",
         "path": "/x/rollout.jsonl"},
        {"sessionId": "t2", "name": "second"},
        {"no_id": True},
    ]}})
    sessions = CodexCLI().sessions(limit=5)
    assert [s.session_id for s in sessions] == ["t1", "t2"]
    assert sessions[0].title == "hello"
    assert sessions[0].model == "gpt-6-sol"
    assert ("thread/list", {"limit": 5}) in calls


def test_codex_fork_returns_new_id(fake_codex):
    fake_codex({"thread/fork": {"id": "new-thread"}})
    forked = CodexCLI().fork_session("old")
    assert forked.session_id == "new-thread"
    assert forked.extra["forked_from"] == "old"


def test_codex_archive_and_delete(fake_codex):
    calls = fake_codex({"thread/archive": {}, "thread/delete": {}})
    assert CodexCLI().archive_session("t1").ok
    assert CodexCLI().delete_session("t1").ok
    assert ("thread/archive", {"threadId": "t1"}) in calls
    assert ("thread/delete", {"threadId": "t1"}) in calls


def test_codex_compact_requires_one_id(fake_codex):
    fake_codex({"thread/compact/start": {}})
    from agent.vendor_cli import Unsupported
    with pytest.raises(Unsupported):
        CodexCLI().compact_sessions([])
    assert CodexCLI().compact_sessions(["t1"]).ok


def test_codex_vendor_error_becomes_unsupported(fake_codex):
    fake_codex({"thread/fork": RuntimeError("no such thread")})
    from agent.vendor_cli import Unsupported
    with pytest.raises(Unsupported) as excinfo:
        CodexCLI().fork_session("missing")
    assert "no such thread" in str(excinfo.value)


# -- CLI surface -----------------------------------------------------------

def test_cli_list_json(bin_dir, capsys):
    _fake_binary(bin_dir, "agy", f"cat <<'EOF'\n{AGY_LIST}EOF\nexit 0\n")
    code = cli_session.cmd_list(argparse.Namespace(vendor="antigravity", limit=3, json=True))
    payload = json.loads(capsys.readouterr().out)
    assert code == cli_session.EXIT_OK
    assert len(payload["sessions"]) == 3


def test_cli_destructive_requires_yes(bin_dir, capsys):
    _fake_binary(bin_dir, "agy", "exit 0\n")
    code = cli_session.cmd_delete(
        argparse.Namespace(vendor="antigravity", session_id="x", yes=False, json=False))
    assert code == cli_session.EXIT_REFUSED
    assert "destructive" in capsys.readouterr().err


def test_cli_unsupported_verb_exit_code(fake_codex):
    fake_codex({})
    code = cli_session.cmd_fork(
        argparse.Namespace(vendor="antigravity", session_id="x", json=False))
    # antigravity has no fork in this build -> binary missing path returns 2 or 3
    assert code in (cli_session.EXIT_UNSUPPORTED, cli_session.EXIT_NOT_INSTALLED)
