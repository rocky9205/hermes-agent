"""Runtime seam tests for ``api_mode = "antigravity_app_server"``.

The transport is covered elsewhere; what matters here is the contract the core relies on: the
turn dict shape, projected-message persistence, the ACP-session binding (resume across
restarts), the fail-closed approval bridge, and the wiring that makes the mode reachable.
"""

from __future__ import annotations

import json
import types

import pytest

import agent.antigravity_runtime as rt
from agent.antigravity_runtime import (
    ANTIGRAVITY_SESSION_ID_KEY,
    _make_approval_handler,
    run_antigravity_app_server_turn,
)
from agent.transports.antigravity_app_server import AcpError
from agent.transports.antigravity_app_server_session import TurnResult


class FakeAgent:
    """The subset of ``AIAgent`` the runtime touches."""

    def __init__(self, **kw):
        self.session_id = kw.pop("session_id", "hermes-1")
        self.model = kw.pop("model", "gemini-4-neon-high")
        self.api_mode = "antigravity_app_server"
        self.provider = "antigravity-acp"
        self.reasoning_config = kw.pop("reasoning_config", {"enabled": True, "effort": "high"})
        self.antigravity_workspace_dir = kw.pop("cwd", "/tmp/ws")
        self._session_db = kw.pop("session_db", object())  # non-None: the runtime persists
        self._interrupt_requested = False
        self._interrupt_message = None
        self._flush_calls: list[list[dict]] = []
        self._stored: dict[str, str | None] = {}
        self._status: list[str] = []
        self.__dict__.update(kw)

    # agent surface used by the runtime
    def _flush_messages_to_session_db(self, messages):
        self._flush_calls.append(list(messages))
        return True

    def _emit_diagnostic_status(self, text):
        self._status.append(text)

    def clear_interrupt(self):
        self._interrupt_requested = False


class FakeSession:
    def __init__(self, result: TurnResult, *, start_error: Exception | None = None, starts: int = 1):
        self._result = result
        self._start_error = start_error
        self._starts_left = starts
        self.ensure_calls = 0
        self.closed = False
        self.hermes_session_id = None
        self.cwd = "/tmp/ws"
        self.turn_calls: list[str] = []

    def ensure_started(self):
        self.ensure_calls += 1
        if self._start_error is not None and self._starts_left > 0:
            self._starts_left -= 1
            raise self._start_error
        return "acp-1"

    def run_turn(self, prompt, **kwargs):
        self.turn_calls.append(prompt)
        return self._result

    def close(self):
        self.closed = True


@pytest.fixture(autouse=True)
def no_runtime_side_fx(monkeypatch):
    """Keep the turn free of config/page-cache side effects; record the session binding instead."""
    stored: dict = {}

    monkeypatch.setattr(rt, "_stored_session_id", lambda agent: stored.get("sid"))
    monkeypatch.setattr(rt, "_store_session_id", lambda agent, sid: stored.__setitem__("sid", sid))
    monkeypatch.setattr(rt, "_resolve_agy_bin", lambda agent: "/usr/bin/agy")
    monkeypatch.setattr(rt, "_make_event_bridge", lambda agent: None)
    yield stored


def _bind(agent, session):
    """``_ensure_session`` stand-in: bind the stub on the agent so close() reaches it."""
    agent._antigravity_app_server_session = session
    return session


def _turn(**overrides) -> TurnResult:
    base = TurnResult(
        session_id="acp-1",
        stop_reason="end_turn",
        final_text="OK",
        thought="thinking",
        projected_messages=[
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "t1", "type": "function",
                             "function": {"name": "agy_read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "t1", "content": "body"},
        ],
        tool_iterations=1,
        usage={"input_tokens": 11, "output_tokens": 2, "reasoning_tokens": 3},
    )
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


class TestTurnContract:
    def test_completed_turn_returns_the_core_dict_shape(self, monkeypatch):
        agent = FakeAgent()
        session = FakeSession(_turn())
        monkeypatch.setattr(rt, "_ensure_session", lambda a: _bind(a, session))

        result = run_antigravity_app_server_turn(
            agent, user_message="hi", original_user_message="hi", messages=[]
        )

        assert set(result) >= {"final_response", "messages", "api_calls", "completed", "partial",
                               "interrupted", "error", "agent_persisted"}
        assert result["final_response"] == "OK"
        assert result["completed"] is True and result["partial"] is False
        assert result["api_calls"] == 1
        assert result["agent_persisted"] is True
        assert result["antigravity_usage"]["reasoning_tokens"] == 3
        assert session.turn_calls == ["hi"]

    def test_projected_messages_are_appended_and_flushed(self, monkeypatch):
        agent = FakeAgent()
        messages: list[dict] = [{"role": "user", "content": "hi"}]
        monkeypatch.setattr(rt, "_ensure_session", lambda a: _bind(a, FakeSession(_turn())))

        run_antigravity_app_server_turn(agent, user_message="hi", original_user_message="hi", messages=messages)

        # projected tool rows, then the assistant reply that ends the turn
        assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant"]
        assert messages[-1]["content"] == "OK"
        assert agent._flush_calls and agent._flush_calls[-1][-1]["content"] == "OK"

    def test_session_binding_is_stored_after_a_persisted_turn(self, monkeypatch, no_runtime_side_fx):
        agent = FakeAgent()
        monkeypatch.setattr(rt, "_ensure_session", lambda a: _bind(a, FakeSession(_turn())))

        run_antigravity_app_server_turn(agent, user_message="hi", original_user_message="hi", messages=[])

        assert no_runtime_side_fx["sid"] == "acp-1"

    def test_cancel_marks_the_turn_interrupted(self, monkeypatch):
        agent = FakeAgent()
        monkeypatch.setattr(rt, "_ensure_session", lambda a: _bind(a, FakeSession(_turn(final_text=None, cancelled=True))))
        agent._interrupt_requested = True

        result = run_antigravity_app_server_turn(agent, user_message="hi", original_user_message="hi", messages=[])

        assert result["interrupted"] is True
        assert result["completed"] is False
        assert agent._interrupt_requested is False  # consumed, so the next turn starts clean

    def test_transport_error_is_surfaced_not_raised(self, monkeypatch):
        agent = FakeAgent()
        session = FakeSession(_turn())
        monkeypatch.setattr(rt, "_ensure_session", lambda a: _bind(a, session))
        monkeypatch.setattr(session, "run_turn", types.MethodType(lambda self, p, **k: (_ for _ in ()).throw(AcpError(-32099, "dead")), session))

        result = run_antigravity_app_server_turn(agent, user_message="hi", original_user_message="hi", messages=[])

        assert result["completed"] is False
        assert "dead" in (result["error"] or "")
        assert result["final_response"].startswith("Antigravity turn failed")

    def test_unresumable_session_falls_back_to_a_fresh_one(self, monkeypatch, no_runtime_side_fx):
        agent = FakeAgent()
        broken = FakeSession(_turn(), start_error=AcpError(-32602, "unknown session"), starts=1)
        fresh = FakeSession(_turn(session_id="acp-2"))
        sessions = iter([broken, fresh])
        monkeypatch.setattr(rt, "_ensure_session", lambda a: _bind(a, next(sessions)))

        result = run_antigravity_app_server_turn(agent, user_message="hi", original_user_message="hi", messages=[])

        assert broken.ensure_calls == 1 and broken.closed is True
        assert fresh.ensure_calls == 1
        assert result["completed"] is True
        assert agent._status and "could not be resumed" in agent._status[-1]
        assert no_runtime_side_fx["sid"] == "acp-2"


class TestApprovalBridge:
    def test_no_surface_means_denied(self, monkeypatch):
        monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: None)
        handler = _make_approval_handler(FakeAgent())
        assert handler({"toolCall": {"title": "rm -rf /", "kind": "execute"}}) is False

    def test_prompt_choice_decides(self, monkeypatch):
        monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: (lambda *a, **k: "once"))
        import approval.context as ctx

        monkeypatch.setattr(ctx, "_no_user_can_answer", lambda: False)
        handler = _make_approval_handler(FakeAgent())
        assert handler({"toolCall": {"title": "pytest", "kind": "execute"}}) is True

    def test_deny_choice_and_errors_fail_closed(self, monkeypatch):
        import approval.context as ctx

        monkeypatch.setattr(ctx, "_no_user_can_answer", lambda: False)
        monkeypatch.setattr("tools.terminal_tool._get_approval_callback", lambda: (lambda *a, **k: "deny"))
        assert _make_approval_handler(FakeAgent())({"toolCall": {"title": "x"}}) is False

        monkeypatch.setattr("tools.terminal_tool._get_approval_callback",
                            lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        assert _make_approval_handler(FakeAgent())({"toolCall": {"title": "x"}}) is False


class TestWiring:
    def test_mode_is_a_known_api_mode(self):
        from agent.agent_init import _EXPLICIT_API_MODES

        assert "antigravity_app_server" in _EXPLICIT_API_MODES

    def test_facade_forwards_the_runtime(self):
        from agent.turn_facade import TurnFacadeMixin

        assert hasattr(TurnFacadeMixin, "_run_antigravity_app_server_turn")

    def test_conversation_loop_dispatches_the_mode(self):
        import inspect

        import agent.conversation_loop as loop

        src = inspect.getsource(loop._turn_without_loop)
        assert 'agent.api_mode == "antigravity_app_server"' in src
        assert callable(loop._antigravity_app_server_turn)

    def test_runtime_provider_rewrite_is_opt_in(self):
        from hermes_cli.runtime_provider import _maybe_apply_antigravity_app_server_runtime as apply

        assert apply(provider="antigravity-acp", api_mode="chat_completions",
                     model_cfg={"antigravity_runtime": "antigravity_app_server"}) == "antigravity_app_server"
        assert apply(provider="antigravity-acp", api_mode="chat_completions", model_cfg={}) == "chat_completions"
        assert apply(provider="deepseek", api_mode="chat_completions",
                     model_cfg={"antigravity_runtime": "antigravity_app_server"}) == "chat_completions"
        assert apply(provider="deepseek", api_mode="chat_completions",
                     model_cfg={"antigravity_runtime": "antigravity_acp"}) == "chat_completions"

    def test_session_binding_key_is_namespaced(self):
        assert ANTIGRAVITY_SESSION_ID_KEY == "antigravity_app_server_session_id"
        assert json.dumps({ANTIGRAVITY_SESSION_ID_KEY: "x"})  # serialisable into model_config
