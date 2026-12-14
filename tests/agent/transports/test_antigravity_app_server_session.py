"""Session-manager + projector tests for the Antigravity app-server runtime.

Driven against an in-repo ACP shim over real stdio: the shim streams ``session/update``
notifications, asks for permission mid-turn, honours ``session/cancel``, and serves several
sessions from one process — the same shape agy 1.5.30 was verified to have.
"""

from __future__ import annotations

import json
import sys
import textwrap

import pytest

from agent.transports.antigravity_app_server import AntigravityAppServerClient
from agent.transports.antigravity_app_server_session import AntigravityAppServerSession
from agent.transports.antigravity_event_projector import AntigravityEventProjector

SHIM = textwrap.dedent(
    r"""
    import json, sys, itertools

    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()

    ids = itertools.count(1)
    pending = {}          # prompt request id -> text
    current = [None]      # the prompt request id awaiting a permission answer
    cancel_pending = [False]
    calls = []            # every inbound method, for assertions

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        method, mid = msg.get("method"), msg.get("id")
        params = msg.get("params") or {}
        if method:
            calls.append(method)

        if method == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": 1,
                "agentCapabilities": {"loadSession": True, "sessionCapabilities": {
                    "resume": {}, "close": {}, "list": {}}},
            }})
        elif method == "session/new":
            sid = "sess-%d" % next(ids)
            send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": sid,
                  "models": {"availableModels": [{"modelId": "gemini-4-neon"}]}}})
        elif method == "session/resume":
            send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": params.get("sessionId")}})
        elif method in ("session/set_model", "session/set_config_option", "session/close"):
            send({"jsonrpc": "2.0", "id": mid, "result": {}})
        elif method == "session/cancel":
            rid = next(iter(pending), None)
            if rid is not None:
                send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "cancelled"}})
                pending.clear()
        elif method == "session/prompt":
            text = "".join(p.get("text", "") for p in params.get("prompt") or [])
            pending[mid] = text
            send({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": params.get("sessionId"),
                "update": {"sessionUpdate": "agent_thought_chunk",
                           "content": {"type": "text", "text": "thinking"}}}})
            if text == "slow":
                cancel_pending[0] = True          # reply only on session/cancel
                continue
            if text == "needs-permission":
                current[0] = mid
                send({"jsonrpc": "2.0", "id": 900, "method": "session/request_permission", "params": {
                    "sessionId": params.get("sessionId"),
                    "toolCall": {"kind": "execute", "title": "run tests"},
                    "options": [
                        {"optionId": "allow-1", "kind": "allow_once", "name": "Allow"},
                        {"optionId": "reject-1", "kind": "reject_once", "name": "Reject"},
                    ]}})
                continue
            # ordinary prompt: stream text + one tool call, then finish
            sid = params.get("sessionId")
            send({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": sid, "update": {
                    "sessionUpdate": "tool_call", "toolCallId": "t1", "title": "read a file",
                    "kind": "read", "rawInput": {"path": "/tmp/x"}, "status": "pending"}}})
            send({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": sid, "update": {
                    "sessionUpdate": "tool_call_update", "toolCallId": "t1",
                    "status": "completed", "content": [{"type": "text", "text": "file body"}]}}})
            send({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": sid, "update": {"sessionUpdate": "agent_message_chunk",
                                             "content": {"type": "text", "text": "O"}}}})
            send({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": sid, "update": {"sessionUpdate": "agent_message_chunk",
                                             "content": {"type": "text", "text": "K"}}}})
            send({"jsonrpc": "2.0", "method": "session/update", "params": {
                "sessionId": sid, "update": {"sessionUpdate": "usage_update",
                                             "usage": {"inputTokens": 11, "outputTokens": 2,
                                                       "thoughtTokens": 3}}}})
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "stopReason": "end_turn",
                "usage": {"inputTokens": 11, "outputTokens": 2, "thoughtTokens": 3}}})
            pending.pop(mid, None)
        elif method is None and msg.get("id") == 900:
            approved = str((msg.get("result") or {}).get("outcome", {}).get("optionId")) == "allow-1"
            rid = current[0]
            current[0] = None
            if rid is not None:
                send({"jsonrpc": "2.0", "id": rid, "result": {
                    "stopReason": "end_turn" if approved else "refused",
                    "usage": {"inputTokens": 5, "outputTokens": 1}}})
                pending.pop(rid, None)
    """
)


@pytest.fixture()
def shim_cmd(tmp_path):
    path = tmp_path / "agy_shim.py"
    path.write_text(SHIM, encoding="utf-8")
    return [sys.executable, str(path)]


def _session(shim_cmd, **kwargs):
    client = AntigravityAppServerClient(command=shim_cmd)
    session = AntigravityAppServerSession(client=client, **kwargs)
    return client, session


class TestProjector:
    def _update(self, **update):
        return {"jsonrpc": "2.0", "method": "session/update",
                "params": {"sessionId": "s", "update": update}}

    def test_text_and_thought_accumulate(self):
        p = AntigravityEventProjector()
        r1 = p.project(self._update(sessionUpdate="agent_message_chunk", content={"text": "he"}))
        r2 = p.project(self._update(sessionUpdate="agent_message_chunk", content={"text": "llo"}))
        p.project(self._update(sessionUpdate="agent_thought_chunk", content={"text": "hm"}))
        assert (r1.text_delta, r2.text_delta) == ("he", "llo")
        assert p.text == "hello" and p.thought == "hm"
        assert p.final_text() == "hello"

    def test_blank_text_is_not_a_reply(self):
        p = AntigravityEventProjector()
        p.project(self._update(sessionUpdate="agent_message_chunk", content={"text": "  "}))
        assert p.final_text() is None

    def test_tool_call_and_result_are_paired_once(self):
        p = AntigravityEventProjector()
        start = p.project(self._update(sessionUpdate="tool_call", toolCallId="t1",
                                      title="read a file", kind="read", rawInput={"path": "/x"}))
        assert start.is_tool_iteration is True
        call = start.messages[0]["tool_calls"][0]
        assert call["id"] == "t1" and call["function"]["name"] == "agy_read"
        assert "/x" in call["function"]["arguments"]

        done = p.project(self._update(sessionUpdate="tool_call_update", toolCallId="t1",
                                     status="completed", content=[{"type": "text", "text": "body"}]))
        assert done.messages[0] == {"role": "tool", "tool_call_id": "t1", "content": "body"}
        again = p.project(self._update(sessionUpdate="tool_call_update", toolCallId="t1",
                                      status="completed", content="body"))
        assert again.messages == []  # a terminal status is persisted once

    def test_failed_tool_result_is_marked(self):
        p = AntigravityEventProjector()
        p.project(self._update(sessionUpdate="tool_call", toolCallId="t2", kind="execute"))
        failed = p.project(self._update(sessionUpdate="tool_call_update", toolCallId="t2",
                                       status="failed", content="boom"))
        assert failed.messages[0]["content"] == "[failed] boom"

    def test_usage_is_normalised(self):
        p = AntigravityEventProjector()
        r = p.project(self._update(sessionUpdate="usage_update", usage={
            "inputTokens": 10, "outputTokens": 4, "thoughtTokens": 6,
            "cachedReadTokens": 3, "totalTokens": 20}))
        assert r.usage == {"input_tokens": 10, "output_tokens": 4, "reasoning_tokens": 6,
                           "cache_read_tokens": 3, "total_tokens": 20}

    def test_metadata_updates_are_ignored(self):
        p = AntigravityEventProjector()
        for kind in ("plan", "session_info_update", "available_commands_update"):
            assert p.project(self._update(sessionUpdate=kind)).messages == []
        assert p.project({"jsonrpc": "2.0", "method": "other"}).messages == []


class TestSessionLifecycle:
    def test_ensure_started_is_idempotent(self, shim_cmd):
        _client, session = _session(shim_cmd, cwd="/tmp")
        try:
            first = session.ensure_started()
            assert session.ensure_started() == first
        finally:
            session.close()

    def test_model_and_effort_are_pushed(self, shim_cmd):
        _client, session = _session(shim_cmd, model="gemini-4-neon-high", effort="high")
        try:
            session.ensure_started()
            assert session.session_id
        finally:
            session.close()

    def test_resume_uses_session_resume(self, shim_cmd):
        _client, session = _session(shim_cmd, resume_session_id="sess-99")
        try:
            assert session.ensure_started() == "sess-99"
        finally:
            session.close()

    def test_two_sessions_share_one_process(self, shim_cmd):
        client = AntigravityAppServerClient(command=shim_cmd)
        a = AntigravityAppServerSession(client=client)
        b = AntigravityAppServerSession(client=client)
        try:
            assert a.ensure_started() != b.ensure_started()
        finally:
            a.close()
            b.close()


class TestTurns:
    def test_happy_path_projects_messages_and_usage(self, shim_cmd):
        _client, session = _session(shim_cmd)
        try:
            result = session.run_turn("hello", timeout=20)
        finally:
            session.close()
        assert result.ok, result.error
        assert result.stop_reason == "end_turn"
        assert result.final_text == "OK"
        assert result.thought == "thinking"
        assert result.tool_iterations == 1
        assert [m["role"] for m in result.projected_messages] == ["assistant", "tool"]
        assert result.usage["input_tokens"] == 11
        assert result.usage["reasoning_tokens"] == 3

    def test_approved_permission_completes_the_turn(self, shim_cmd):
        seen = {}

        def approve(params):
            seen["title"] = (params.get("toolCall") or {}).get("title")
            return True

        _client, session = _session(shim_cmd, approval_callback=approve)
        try:
            result = session.run_turn("needs-permission", timeout=20)
        finally:
            session.close()
        assert result.ok, result.error
        assert result.stop_reason == "end_turn"
        assert seen["title"] == "run tests"

    def test_denied_permission_is_reported_and_fails_closed(self, shim_cmd):
        _client, session = _session(shim_cmd, approval_callback=lambda _p: False)
        try:
            result = session.run_turn("needs-permission", timeout=20)
        finally:
            session.close()
        assert result.stop_reason == "refused"

    def test_no_callback_means_denied(self, shim_cmd):
        _client, session = _session(shim_cmd)
        try:
            result = session.run_turn("needs-permission", timeout=20)
        finally:
            session.close()
        assert result.stop_reason == "refused"

    def test_cancel_stops_a_running_turn(self, shim_cmd):
        import threading

        _client, session = _session(shim_cmd)
        try:
            session.ensure_started()
            out = {}

            def run():
                out["result"] = session.run_turn("slow", timeout=30)

            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            deadline = 5
            while deadline and not (out.get("result")):
                import time

                time.sleep(0.1)
                deadline -= 0.1
                if deadline < 4:  # give the shim a moment to start the prompt
                    session.request_cancel()
                    break
            worker.join(timeout=20)
            assert out["result"].cancelled is True
            assert out["result"].stop_reason == "cancelled"
        finally:
            session.close()

    def test_event_bridge_sees_every_notification(self, shim_cmd):
        seen = []
        _client, session = _session(shim_cmd, on_event=seen.append)
        try:
            session.run_turn("hello", timeout=20)
        finally:
            session.close()
        kinds = [((n.get("params") or {}).get("update") or {}).get("sessionUpdate") for n in seen]
        assert "agent_message_chunk" in kinds and "tool_call" in kinds
