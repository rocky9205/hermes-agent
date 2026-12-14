"""Transport-level tests for the Antigravity ACP client (no real ``agy`` needed).

The interesting behaviour is routing (reply vs notification vs agent-initiated request) and
liveness under a dead/silent child, so most tests drive a tiny in-repo ACP shim over real
stdio instead of mocking the process away.
"""

from __future__ import annotations

import json
import sys
import textwrap

import pytest

from agent.transports.antigravity_app_server import (
    AcpError,
    AntigravityAppServerClient,
    check_agy_binary,
    _argv,
)

SHIM = textwrap.dedent(
    """
    import json, sys

    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\\n")
        sys.stdout.flush()

    _prompt_id = [None]
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        method, mid = msg.get("method"), msg.get("id")

        if method == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": 1,
                "agentCapabilities": {"loadSession": True, "promptCapabilities": {"image": True}},
            }})
        elif method == "session/new":
            send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "sess-1"}})
        elif method == "session/prompt":
            # a streamed chunk, then an agent-initiated permission request; the terminal
            # result only goes out once the client answers that request.
            _prompt_id[0] = mid
            send({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": "sess-1",
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "OK"}},
            }})
            send({"jsonrpc": "2.0", "id": 900, "method": "session/request_permission", "params": {
                "sessionId": "sess-1", "toolCall": {"kind": "run_command", "title": "echo hi"},
            }})
        elif method is None and msg.get("id") == 900:
            send({"jsonrpc": "2.0", "id": _prompt_id[0] or mid, "result": {"stopReason": "end_turn",
                  "usage": {"inputTokens": 10, "outputTokens": 2, "thoughtTokens": 1}}})
        elif method == "session/silent":
            pass  # never answers: exercises the request timeout
    """
)

DEAD_SHIM = textwrap.dedent(
    """
    import sys
    sys.exit(3)
    """
)


@pytest.fixture()
def shim(tmp_path):
    path = tmp_path / "agy_shim.py"
    path.write_text(SHIM, encoding="utf-8")
    return [sys.executable, str(path)]


@pytest.fixture()
def client(shim):
    client = AntigravityAppServerClient(command=shim)
    yield client
    client.close()


class TestArgv:
    def test_default_is_acp_stdio(self):
        assert _argv("agy") == ["agy", "acp", "--stdio"]

    def test_caller_flags_ride_after_stdio_without_duplication(self):
        assert _argv("agy", ["--stdio", "--sandbox"]) == ["agy", "acp", "--stdio", "--sandbox"]
        assert _argv("/opt/agy", ["--add-dir", "/work"]) == [
            "/opt/agy", "acp", "--stdio", "--add-dir", "/work"
        ]


class TestRouting:
    @pytest.mark.parametrize(
        "msg,expected",
        [
            ({"jsonrpc": "2.0", "id": 1, "result": {}}, "reply"),
            ({"jsonrpc": "2.0", "id": 1, "error": {"code": -1}}, "reply"),
            ({"jsonrpc": "2.0", "id": 7, "method": "session/request_permission"}, "server_request"),
            ({"jsonrpc": "2.0", "method": "session/update"}, "notification"),
            ({"jsonrpc": "2.0"}, "unknown"),
            ("not-a-dict", "unknown"),
        ],
    )
    def test_route(self, msg, expected):
        assert AntigravityAppServerClient.route(msg) == expected


class TestAgainstShim:
    def test_initialize_returns_agent_capabilities(self, client):
        result = client.initialize()
        assert result["protocolVersion"] == 1
        assert result["agentCapabilities"]["loadSession"] is True

    def test_initialize_is_single_shot(self, client):
        client.initialize()
        with pytest.raises(RuntimeError):
            client.initialize()

    def test_prompt_streams_updates_and_surfaces_permission_request(self, client):
        import threading

        client.initialize()
        assert client.request("session/new", {"cwd": "/tmp", "mcpServers": []})["sessionId"] == "sess-1"

        # ``session/prompt`` blocks until the turn ends, and the agent asks for permission
        # mid-turn — exactly the blocking shape the real runtime has to bridge.
        out: dict = {}

        def run_prompt():
            try:
                out["reply"] = client.request(
                    "session/prompt",
                    {"sessionId": "sess-1", "prompt": [{"type": "text", "text": "hi"}]},
                    timeout=20,
                )
            except Exception as exc:  # pragma: no cover - surfaced below
                out["error"] = exc

        worker = threading.Thread(target=run_prompt, daemon=True)
        worker.start()

        note = client.take_notification(timeout=5)
        assert note["method"] == "session/update"
        assert note["params"]["update"]["sessionUpdate"] == "agent_message_chunk"

        sreq = client.take_server_request(timeout=5)
        assert sreq["method"] == "session/request_permission"
        client.respond(sreq["id"], {"outcome": {"outcome": "approved"}})

        worker.join(timeout=20)
        assert "error" not in out, out.get("error")
        assert out["reply"]["stopReason"] == "end_turn"
        assert out["reply"]["usage"]["thoughtTokens"] == 1

    def test_request_times_out(self, client):
        client.initialize()
        with pytest.raises(TimeoutError):
            client.request("session/silent", {}, timeout=0.3)

    def test_close_is_idempotent(self, client):
        client.close()
        client.close()
        assert client.is_alive() is False
        with pytest.raises(AcpError):
            client.request("session/new", {})


class TestFailureModes:
    def test_dead_child_fails_inflight_requests(self, tmp_path):
        path = tmp_path / "dead.py"
        path.write_text(DEAD_SHIM, encoding="utf-8")
        client = AntigravityAppServerClient(command=[sys.executable, str(path)])
        try:
            with pytest.raises(AcpError):
                client.initialize(timeout=5)
        finally:
            client.close()

    def test_stderr_tail_is_kept_for_hints(self, shim):
        client = AntigravityAppServerClient(command=shim)
        try:
            assert isinstance(client.stderr_tail(), str)
        finally:
            client.close()


class TestBinaryCheck:
    def test_present_binary(self):
        ok, detail = check_agy_binary(sys.executable)
        assert ok is True
        assert detail

    def test_missing_binary(self):
        ok, detail = check_agy_binary("/nonexistent/agy-definitely-not-here")
        assert ok is False
        assert "not found" in detail
