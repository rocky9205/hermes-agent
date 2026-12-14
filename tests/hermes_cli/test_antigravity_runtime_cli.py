"""``hermes antigravity-runtime`` — status/check wiring, without touching a real agy."""

from __future__ import annotations

import argparse
import json

import pytest

from hermes_cli import main as hermes_main
from hermes_cli.subcommands import antigravity_runtime as cli


class FakeConfig:
    def __init__(self, model=None, mcp=None):
        self._cfg = {"model": model or {}, "mcp_servers": mcp or {}}

    def __call__(self):
        return self._cfg


@pytest.fixture()
def model_cfg(monkeypatch):
    def _install(**model):
        cfg = FakeConfig(model=model, mcp={"fs": {"command": "x"}})
        monkeypatch.setattr(cli, "_model_config", lambda: cfg()["model"])
        monkeypatch.setattr(cli, "_full_config", lambda: cfg())
        return model
    return _install


class TestResolvedMode:
    def test_opted_in_for_antigravity_provider(self):
        mode, reason = cli._resolved_api_mode(
            {"provider": "antigravity-acp", "antigravity_runtime": "antigravity_app_server"}
        )
        assert mode == "antigravity_app_server"
        assert "opt-in" in reason

    def test_unset_keeps_the_configured_mode(self):
        mode, reason = cli._resolved_api_mode({"provider": "antigravity-acp"})
        assert mode == "chat_completions"
        assert "not enabled" in reason

    def test_other_providers_are_not_rewritten(self):
        mode, _ = cli._resolved_api_mode(
            {"provider": "deepseek", "antigravity_runtime": "antigravity_app_server"}
        )
        assert mode == "chat_completions"


class TestStatus:
    def test_payload_reports_the_resolved_wiring(self, model_cfg, monkeypatch, capsys):
        model_cfg(provider="antigravity-acp", default="gemini-4-neon-high",
                  antigravity_runtime="antigravity_app_server",
                  antigravity_workspace="/tmp/ws-here")
        monkeypatch.setattr("agent.transports.antigravity_app_server.check_agy_binary",
                            lambda *_a, **_k: (True, "1.5.30"))

        rc = cli.cmd_antigravity_runtime_status(argparse.Namespace(json=True))
        payload = json.loads(capsys.readouterr().out)

        assert rc == 0
        assert payload["agy_version"] == "1.5.30"
        assert payload["api_mode"] == "antigravity_app_server"
        assert payload["model"] == "gemini-4-neon-high"
        assert payload["mcp_servers"] == 1

    def test_a_broken_binary_is_a_nonzero_status(self, model_cfg, monkeypatch, capsys):
        model_cfg(provider="antigravity-acp")
        monkeypatch.setattr("agent.transports.antigravity_app_server.check_agy_binary",
                            lambda *_a, **_k: (False, "agy CLI not found"))
        rc = cli.cmd_antigravity_runtime_status(argparse.Namespace(json=False))
        assert rc == 1
        assert "not found" in capsys.readouterr().out


class TestCheck:
    def test_check_reports_the_catalog_and_closes(self, model_cfg, monkeypatch, capsys):
        model_cfg(antigravity_workspace="/tmp/ws-here")
        closed = {"n": 0}

        class FakeClient:
            def __init__(self, agy_bin="agy", **_kw):
                self.calls = []

            def initialize(self, capabilities=None):
                self.calls.append(("initialize", capabilities))
                return {"protocolVersion": 1, "agentCapabilities": {"loadSession": True}}

            def request(self, method, params=None, timeout=30.0):
                self.calls.append((method, params))
                if method == "session/new":
                    return {"sessionId": "sess-1",
                            "models": {"availableModels": [{"modelId": "gemini-4-neon-high"}]}}
                return {}

            def stderr_tail(self, n=6):
                return ""

            def close(self):
                closed["n"] += 1

        monkeypatch.setattr("agent.transports.antigravity_app_server.check_agy_binary",
                            lambda *_a, **_k: (True, "1.5.30"))
        monkeypatch.setattr("agent.transports.antigravity_app_server.AntigravityAppServerClient", FakeClient)

        rc = cli.cmd_antigravity_runtime_check(argparse.Namespace(json=True, timeout=10))
        payload = json.loads(capsys.readouterr().out)

        assert rc == 0 and payload["ok"] is True
        assert payload["session_id"] == "sess-1" and payload["models"] == 1
        assert closed["n"] == 1

    def test_check_fails_when_the_handshake_errors(self, model_cfg, monkeypatch, capsys):
        model_cfg(antigravity_workspace="/tmp/ws-here")

        class BoomClient:
            def __init__(self, agy_bin="agy", **_kw):
                pass

            def initialize(self, capabilities=None):
                raise OSError("cannot spawn")

            def close(self):
                pass

        monkeypatch.setattr("agent.transports.antigravity_app_server.check_agy_binary",
                            lambda *_a, **_k: (True, "1.5.30"))
        monkeypatch.setattr("agent.transports.antigravity_app_server.AntigravityAppServerClient", BoomClient)

        rc = cli.cmd_antigravity_runtime_check(argparse.Namespace(json=False, timeout=5))
        assert rc == 1
        assert "FAILED" in capsys.readouterr().out


class TestParser:
    def test_subcommand_is_registered_as_builtin(self):
        assert "antigravity-runtime" in hermes_main._BUILTIN_SUBCOMMANDS

    def test_parser_attaches_actions(self):
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest="command")
        cli.build_antigravity_runtime_parser(sub)
        args = parser.parse_args(["antigravity-runtime", "status", "--json"])
        assert args.antigravity_runtime_action == "status"
        assert args.json is True and callable(args.func)
        assert parser.parse_args(["antigravity-runtime"]).func is not None  # help fallback
