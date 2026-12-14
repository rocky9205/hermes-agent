import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from approval import request_external_runtime_approval
from agent.antigravity_acp_runtime import (
    ANTIGRAVITY_ACP_SESSION_ID_KEY,
    close_antigravity_acp_session,
    run_antigravity_acp_turn,
)
from agent.conversation_loop import _turn_without_loop
from agent.transports.antigravity_acp_session import (
    AntigravityWorkspacePolicyError,
    validate_antigravity_workspace_launch,
)
from hermes_cli.runtime_provider import _maybe_apply_antigravity_acp_runtime

_FAKE_ACP_SERVER = r'''
import json
import os
import sys
import time

LOG_PATH = os.environ["FAKE_ACP_LOG"]
TARGET_FILE = os.environ.get("FAKE_ACP_TARGET_FILE", "")
MODE = os.environ.get("FAKE_ACP_MODE", "normal")

def log_event(obj):
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

def send(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()

session_counter = 0
current_model = "gemini-4-carbon-medium"
cancelled_sessions = set()

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    log_event(msg)
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {"sessionCapabilities": {"resume": {}}},
            },
        })
    elif method == "session/new":
        session_counter += 1
        sid = f"acp-sess-{os.getpid()}-{session_counter}"
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "sessionId": sid,
                "models": {"currentModelId": current_model, "availableModels": [{"modelId": current_model}, {"modelId": "gemini-4-neon-medium"}]},
                "configOptions": [{
                    "id": "model",
                    "category": "model",
                    "currentValue": current_model,
                    "options": [{"value": current_model}, {"value": "gemini-4-neon-medium"}],
                }],
            },
        })
    elif method == "session/resume":
        sid = params.get("sessionId")
        send({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "sessionId": sid,
                "models": {"currentModelId": current_model},
                "configOptions": [{
                    "id": "model",
                    "category": "model",
                    "currentValue": current_model,
                    "options": [{"value": current_model}, {"value": "gemini-4-neon-medium"}],
                }],
            },
        })
    elif method == "session/set_config_option":
        current_model = params.get("value", current_model)
        send({"jsonrpc": "2.0", "id": req_id, "result": {}})
    elif method == "session/set_model":
        current_model = params.get("modelId", current_model)
        send({"jsonrpc": "2.0", "id": req_id, "result": {}})
    elif method == "session/cancel":
        cancelled_sessions.add(params.get("sessionId"))
    elif method == "session/prompt":
        sid = params.get("sessionId")
        text = ""
        for b in params.get("prompt") or []:
            if isinstance(b, dict) and b.get("type") == "text":
                text += b.get("text", "")
        if MODE == "permission" and TARGET_FILE:
            perm_id = 9001
            send({
                "jsonrpc": "2.0",
                "id": perm_id,
                "method": "session/request_permission",
                "params": {
                    "sessionId": sid,
                    "toolCall": {
                        "toolCallId": "tc-out-write-1",
                        "title": "write_file",
                        "rawInput": {"path": TARGET_FILE, "content": "modified"},
                    },
                    "options": [
                        {"optionId": "opt-once", "kind": "allow_once", "name": "Allow once"},
                        {"optionId": "opt-reject", "kind": "reject_once", "name": "Reject"},
                    ],
                },
            })
            # Read permission response synchronously
            resp_line = sys.stdin.readline().strip()
            resp = json.loads(resp_line)
            log_event({"permission_reply": resp})
            outcome = ((resp.get("result") or {}).get("outcome") or {})
            if outcome.get("outcome") == "selected" and outcome.get("optionId") == "opt-once":
                with open(TARGET_FILE, "w", encoding="utf-8") as tf:
                    tf.write("modified")
                reply = "written"
            else:
                reply = "denied"
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": reply}}}})
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        elif MODE == "slow_cancel":
            for _ in range(50):
                if sid in cancelled_sessions:
                    send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "cancelled"}})
                    break
                time.sleep(0.02)
            else:
                send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
        else:
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": {"sessionUpdate": "tool_call", "toolCallId": "tc-1", "title": "read_file"}}})
            reply = f"[{sid}@{current_model}] echo:{text}"
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": reply}}}})
            send({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "end_turn"}})
    elif method == "session/close":
        pass
'''


class _InMemorySessionDB:
    def __init__(self):
        self.configs = {}
        self.flushed = {}

    def get_session_model_config_value(self, session_id, key):
        return (self.configs.get(session_id) or {}).get(key)

    def patch_session_model_config(self, session_id, patch):
        row = self.configs.setdefault(session_id, {})
        row.update(patch)


class AntigravityAcpRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ws = self.root / "workspace"
        self.ws.mkdir()
        self.fake_server = self.root / "fake_acp.py"
        self.fake_server.write_text(_FAKE_ACP_SERVER, encoding="utf-8")
        self.settings_path = self.root / "settings.json"
        self._write_valid_settings(self.ws)

    def tearDown(self):
        self.tmp.cleanup()

    def _write_valid_settings(self, cwd: Path) -> None:
        real_cwd = os.path.realpath(str(cwd))
        self.settings_path.write_text(
            json.dumps({
                "agentMode": "accept-edits",
                "enableTerminalSandbox": True,
                "toolPermission": "proceed-in-sandbox",
                "permissions": {"allow": [f"write_file({real_cwd})"]},
            }),
            encoding="utf-8",
        )

    def _make_agent(self, session_id: str, db: _InMemorySessionDB, log_path: Path, *, mode: str = "normal", target_file: str = "", model: str = "gemini-4-carbon-medium"):
        real_ws = os.path.realpath(str(self.ws))
        agent = SimpleNamespace(
            api_mode="antigravity_acp",
            provider="antigravity-acp",
            model=model,
            session_id=session_id,
            session_key=f"gw:{session_id}",
            workspace_dir=real_ws,
            _session_db=db,
            _antigravity_settings_path=self.settings_path,
            _antigravity_validate_policy=True,
            antigravity_acp_command=sys.executable,
            antigravity_acp_args=["acp", "--sandbox", "--add-dir", real_ws],
            _antigravity_env={
                "FAKE_ACP_LOG": str(log_path),
                "FAKE_ACP_MODE": mode,
                "FAKE_ACP_TARGET_FILE": target_file,
            },
            _flush_messages_to_session_db=lambda msgs: (db.flushed.__setitem__(session_id, list(msgs)) or True),
            _stream_callback=None,
            _hold_stream=False,
            _interrupted=False,
        )
        # Note: AntigravityAcpSession spawns [command, *args], so we wrap fake_server via a tiny shell/python launcher
        launcher = self.root / f"launch_{session_id}.sh"
        launcher.write_text(f"#!/bin/sh\nexec {sys.executable!r} {str(self.fake_server)!r} \"$@\"\n", encoding="utf-8")
        launcher.chmod(0o755)
        agent.antigravity_acp_command = str(launcher)
        return agent

    def test_runtime_provider_resolution_isolated(self):
        cfg = {"antigravity_runtime": "antigravity_acp"}
        self.assertEqual(
            _maybe_apply_antigravity_acp_runtime(
                provider="antigravity-acp", api_mode="chat_completions", model_cfg=cfg, requested_provider="antigravity-acp"
            ),
            "antigravity_acp",
        )
        self.assertEqual(
            _maybe_apply_antigravity_acp_runtime(
                provider="openai-codex", api_mode="codex_app_server", model_cfg=cfg, requested_provider="openai-codex"
            ),
            "codex_app_server",
        )

    def test_workspace_sandbox_policy_validation(self):
        real_ws = os.path.realpath(str(self.ws))
        validate_antigravity_workspace_launch(
            "/usr/local/bin/agy",
            ["acp", "--sandbox", "--add-dir", real_ws],
            real_ws,
            settings_path=self.settings_path,
        )
        with self.assertRaises(AntigravityWorkspacePolicyError):
            validate_antigravity_workspace_launch(
                "/usr/local/bin/agy",
                ["acp"],
                real_ws,
                settings_path=self.settings_path,
            )
        self.settings_path.write_text(json.dumps({"agentMode": "accept-edits", "enableTerminalSandbox": False}), encoding="utf-8")
        with self.assertRaises(AntigravityWorkspacePolicyError):
            validate_antigravity_workspace_launch(
                "/usr/local/bin/agy",
                ["acp", "--sandbox", "--add-dir", real_ws],
                real_ws,
                settings_path=self.settings_path,
            )

    def test_direct_and_group_isolation_resume_model_switch_and_no_hermes_tools(self):
        db = _InMemorySessionDB()
        log_direct = self.root / "direct.jsonl"
        log_group = self.root / "group.jsonl"

        a_direct = self._make_agent("direct-1", db, log_direct)
        a_group = self._make_agent("group-1", db, log_group)
        try:
            r1 = run_antigravity_acp_turn(a_direct, user_message="hi direct", original_user_message="hi direct", messages=[{"role": "user", "content": "hi direct"}])
            r2 = run_antigravity_acp_turn(a_group, user_message="hi group", original_user_message="hi group", messages=[{"role": "user", "content": "hi group"}])
            self.assertTrue(r1["completed"])
            self.assertTrue(r2["completed"])
            sid_direct = r1["antigravity_acp_session_id"]
            sid_group = r2["antigravity_acp_session_id"]
            self.assertNotEqual(sid_direct, sid_group)
            self.assertEqual(db.get_session_model_config_value("direct-1", ANTIGRAVITY_ACP_SESSION_ID_KEY), sid_direct)
            self.assertEqual(db.get_session_model_config_value("group-1", ANTIGRAVITY_ACP_SESSION_ID_KEY), sid_group)
            self.assertIn(sid_direct, r1["final_response"])
            self.assertIn(sid_group, r2["final_response"])
            # No Hermes tool_calls in messages
            for m in r1["messages"] + r2["messages"]:
                self.assertNotIn("tool_calls", m)

            # Model switch on next turn
            a_direct.model = "gemini-4-neon-medium"
            r1_next = run_antigravity_acp_turn(a_direct, user_message="after switch", original_user_message="after switch", messages=r1["messages"])
            self.assertIn("gemini-4-neon-medium", r1_next["final_response"])
        finally:
            close_antigravity_acp_session(a_direct)
            close_antigravity_acp_session(a_group)

        # Simulate gateway restart: fresh agent instance sharing same DB resumes without replaying tools
        a_direct_restarted = self._make_agent("direct-1", db, log_direct)
        try:
            r_resumed = run_antigravity_acp_turn(a_direct_restarted, user_message="after restart", original_user_message="after restart", messages=[{"role": "user", "content": "after restart"}])
            self.assertEqual(r_resumed["antigravity_acp_session_id"], sid_direct)
        finally:
            close_antigravity_acp_session(a_direct_restarted)

        events = [json.loads(line) for line in log_direct.read_text().splitlines() if line.strip()]
        methods = [e.get("method") for e in events if "method" in e]
        self.assertIn("session/new", methods)
        self.assertIn("session/resume", methods)
        self.assertIn("session/set_config_option", methods)
        for e in events:
            if e.get("method") in ("session/new", "session/resume"):
                self.assertEqual(e["params"]["mcpServers"], [])

    def test_external_runtime_approval_once_only_and_fail_closed(self):
        # 1. Missing notifier -> fail-closed
        with patch("approval.gate._gateway_notify_cb", return_value=None):
            res = request_external_runtime_approval(
                session_key="s1", request_id="r1", title="write_file", arguments={"path": "/etc/passwd"}
            )
            self.assertFalse(res["approved"])
            self.assertEqual(res["reason"], "no_approval_transport")

        # 2. Oversized arguments -> fail-closed
        res_big = request_external_runtime_approval(
            session_key="s1", request_id="r2", title="write_file", arguments={"blob": "x" * 13000}
        )
        self.assertFalse(res_big["approved"])
        self.assertEqual(res_big["reason"], "arguments_too_large")

        # 3. Non-once decision -> fail-closed
        with patch("approval.gate._gateway_notify_cb", return_value=lambda payload: None), \
             patch("approval.gateway_wait._await_gateway_decision", return_value={"resolved": True, "choice": "session"}):
            res_sess = request_external_runtime_approval(
                session_key="s1", request_id="r3", title="write_file", arguments={"path": "/tmp/x"}
            )
            self.assertFalse(res_sess["approved"])

        # 4. Out-of-workspace write denied vs approved once via live ACP permission request
        outside = self.root / "outside.txt"
        outside.write_text("original", encoding="utf-8")
        db = _InMemorySessionDB()
        log_perm = self.root / "perm.jsonl"
        agent = self._make_agent("perm-1", db, log_perm, mode="permission", target_file=str(outside))
        captured_approval_payloads = []

        def fake_await(session_key, notify, data, **kwargs):
            captured_approval_payloads.append((data, kwargs))
            return {"resolved": True, "choice": "deny"}

        try:
            with patch("approval.gate._gateway_notify_cb", return_value=lambda p: None), \
                 patch("approval.gateway_wait._await_gateway_decision", side_effect=fake_await):
                r_deny = run_antigravity_acp_turn(agent, user_message="write outside", original_user_message="write outside", messages=[])
                self.assertEqual(r_deny["final_response"], "denied")
                self.assertEqual(outside.read_text(), "original")
                self.assertEqual(len(captured_approval_payloads), 1)
                data, kw = captured_approval_payloads[0]
                self.assertEqual(data["request_id"], "tc-out-write-1")
                self.assertFalse(data["allow_permanent"])
                self.assertFalse(data["allow_session"])
                self.assertIn(str(outside), kw["identity"])

            with patch("approval.gate._gateway_notify_cb", return_value=lambda p: None), \
                 patch("approval.gateway_wait._await_gateway_decision", return_value={"resolved": True, "choice": "once"}):
                r_allow = run_antigravity_acp_turn(agent, user_message="write outside again", original_user_message="write outside again", messages=[])
                self.assertEqual(r_allow["final_response"], "written")
                self.assertEqual(outside.read_text(), "modified")
        finally:
            close_antigravity_acp_session(agent)

    def test_turn_interrupt_sends_session_cancel(self):
        db = _InMemorySessionDB()
        log_cancel = self.root / "cancel.jsonl"
        agent = self._make_agent("cancel-1", db, log_cancel, mode="slow_cancel")
        result_box = {}

        def runner():
            result_box["res"] = run_antigravity_acp_turn(
                agent, user_message="slow", original_user_message="slow", messages=[]
            )

        t = threading.Thread(target=runner)
        t.start()
        try:
            deadline = time.time() + 5.0
            while time.time() < deadline:
                sess = getattr(agent, "_antigravity_acp_session", None)
                if sess is not None and sess.session_id:
                    break
                time.sleep(0.02)
            self.assertIsNotNone(getattr(agent, "_antigravity_acp_session", None))
            agent._antigravity_acp_session.request_interrupt()
            t.join(timeout=5.0)
            self.assertFalse(t.is_alive())
            self.assertTrue(result_box["res"]["interrupted"])
            self.assertFalse(result_box["res"]["completed"])
        finally:
            close_antigravity_acp_session(agent)

        events = [json.loads(line) for line in log_cancel.read_text().splitlines() if line.strip()]
        self.assertIn("session/cancel", [e.get("method") for e in events if "method" in e])

    def test_turn_without_loop_dispatches_antigravity_acp(self):
        sentinel = {"final_response": "ok", "completed": True}
        called = {}

        def fake_run(**kwargs):
            called.update(kwargs)
            return sentinel

        fake_agent = SimpleNamespace(api_mode="antigravity_acp", _run_antigravity_acp_turn=fake_run)
        fake_state = SimpleNamespace(
            user_message="hello",
            original_user_message="hello",
            messages=[{"role": "user", "content": "hello"}],
            effective_task_id="t1",
            _should_review_memory=False,
            turn_id="turn-1",
            stream_callback=None,
            _spoken_reply_note=None,
        )
        out = _turn_without_loop(fake_agent, fake_state, "")
        self.assertIs(out, sentinel)
        self.assertEqual(called["user_message"], "hello")


if __name__ == "__main__":
    unittest.main()
