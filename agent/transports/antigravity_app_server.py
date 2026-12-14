"""Agent Client Protocol (ACP) client for the Antigravity CLI — the transport under
``api_mode = "antigravity_app_server"``.

Model: ``agy acp --stdio`` is a long-lived JSON-RPC 2.0 peer on the child's stdio. One OS
process serves many ACP *sessions* (verified against agy 1.5.30: two ``session/new`` calls on
one process return two ids, and ``initialize`` advertises ``sessionCapabilities`` with
``resume`` / ``close`` / ``load`` / ``list``). That is the Antigravity analogue of Codex's
``app-server``: Hermes keeps one process per profile and opens a session per conversation.

Wire shape (same skeleton as ``agent/transports/codex_app_server.py``):

* one reader thread parses newline-delimited JSON and routes:
    - a message with an ``id`` + ``result``/``error`` that matches a pending request  -> reply
    - a message with ``method`` + ``id``            -> server-initiated request (approvals, fs)
    - a message with ``method`` only                -> notification (``session/update``)
* one stderr thread keeps the tail for error hints (ACP auth failures only show up there)
* requests are synchronous with a per-call timeout; ``run_conversation()`` is synchronous

Methods Hermes drives: ``initialize``, ``session/new``, ``session/prompt``, ``session/cancel``,
``session/resume``, ``session/set_model``, ``session/set_config_option``, ``session/close``.
Methods agy drives back: ``session/request_permission`` and the ``fs/*`` / ``terminal/*``
family advertised in ``clientCapabilities``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

#: JSON-RPC error code used when the child is gone and we synthesise a failure for in-flight calls.
TRANSPORT_LOST_CODE = -32099

#: stderr lines kept for error hints (agy prints auth/bootstrap failures there).
STDERR_TAIL_LINES = 80


class AcpError(Exception):
    """A JSON-RPC ``error`` returned by ``agy acp``."""

    def __init__(self, code: int = -1, message: str = "", data: Any = None) -> None:
        self.code = int(code)
        self.message = str(message)
        self.data = data
        super().__init__(f"antigravity acp error {self.code}: {self.message}")


class AcpTransportError(AcpError):
    """The child process died or its stdio closed mid-call (not an agent-level error)."""


def _argv(agy_bin: str, extra_args: Iterable[str] = ()) -> list[str]:
    """``agy acp --stdio`` plus caller overrides (``--agent``, ``--add-dir``, ``--sandbox``...)."""
    args = list(extra_args)
    if "--stdio" not in args:
        args = ["--stdio", *args]
    return [agy_bin, "acp", *args]


class AntigravityAppServerClient:
    """Synchronous ACP client over one ``agy acp`` child process."""

    def __init__(
        self,
        agy_bin: str = "agy",
        extra_args: Optional[list[str]] = None,
        cwd: Optional[str] = None,
        env: Optional[dict[str, str]] = None,
        command: Optional[list[str]] = None,
        popen: Optional[Any] = None,
    ) -> None:
        self._agy_bin = agy_bin
        self._cwd = cwd
        spawn_env = os.environ.copy()
        if env:
            spawn_env.update(env)
        self._spawn_env = spawn_env

        # ``command`` exists for tests and for launchers that wrap the binary (a shim script,
        # a container entrypoint); production passes ``agy_bin`` only.
        cmd = list(command) if command is not None else _argv(agy_bin, extra_args or ())
        factory = popen or subprocess.Popen
        self._proc = factory(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=spawn_env,
            bufsize=0,
        )

        self._next_id = 1
        self._pending: dict[Any, queue.Queue] = {}
        self._pending_lock = threading.Lock()
        self._notifications: queue.Queue = queue.Queue()
        self._server_requests: queue.Queue = queue.Queue()
        self._stderr_lines: list[str] = []
        self._stderr_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._closed = False
        self._initialized = False

        self._reader = threading.Thread(target=self._read_stdout, name="agy-acp-reader", daemon=True)
        self._stderr_reader = threading.Thread(target=self._read_stderr, name="agy-acp-stderr", daemon=True)
        self._reader.start()
        self._stderr_reader.start()

    # ── handshake ─────────────────────────────────────────────────────────────────────
    def initialize(
        self,
        client_name: str = "hermes",
        client_title: str = "Hermes Agent",
        client_version: str = "0.1",
        capabilities: Optional[dict[str, Any]] = None,
        protocol_version: int = 1,
        timeout: float = 20.0,
    ) -> dict[str, Any]:
        """Send ``initialize`` and return the agent's result (``agentCapabilities`` lives here)."""
        if self._initialized:
            raise RuntimeError("already initialized")
        params = {
            "protocolVersion": protocol_version,
            "clientCapabilities": capabilities
            if capabilities is not None
            else {
                "fs": {"readTextFile": True, "writeTextFile": True},
                "terminal": True,
            },
            "clientInfo": {"name": client_name, "title": client_title, "version": client_version},
        }
        result = self.request("initialize", params, timeout=timeout)
        self._initialized = True
        return result

    # ── lifecycle ─────────────────────────────────────────────────────────────────────
    @property
    def initialized(self) -> bool:
        """True once ``initialize`` completed (several sessions may share one client)."""
        return self._initialized

    def is_alive(self) -> bool:
        return not self._closed and self._proc.poll() is None

    def close(self, timeout: float = 3.0) -> None:
        """Close stdin, then terminate/kill the child. Idempotent."""
        if self._closed:
            return
        self._closed = True
        self._fail_pending("antigravity acp client is closing")
        with contextlib.suppress(Exception):
            if self._proc.stdin and not self._proc.stdin.closed:
                self._proc.stdin.close()
        with contextlib.suppress(Exception):
            self._proc.terminate()
            self._proc.wait(timeout=timeout)
        with contextlib.suppress(Exception):
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait(timeout=1.0)
        for thread in (self._reader, self._stderr_reader):
            with contextlib.suppress(Exception):
                thread.join(timeout=1.0)

    def __enter__(self) -> AntigravityAppServerClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ── JSON-RPC surface ──────────────────────────────────────────────────────────────
    def request(self, method: str, params: Optional[dict[str, Any]] = None, timeout: float = 30.0) -> dict[str, Any]:
        """Send a request and block for ``result``; raise on ``error`` / timeout / transport loss."""
        rid = self._next_id
        self._next_id += 1
        slot: queue.Queue = queue.Queue(maxsize=1)
        with self._pending_lock:
            self._pending[rid] = slot
        try:
            self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
        except AcpTransportError:
            with self._pending_lock:
                self._pending.pop(rid, None)
            raise
        try:
            msg = slot.get(timeout=timeout)
        except queue.Empty:
            with self._pending_lock:
                self._pending.pop(rid, None)
            raise TimeoutError(f"antigravity acp method {method!r} timed out after {timeout}s") from None
        if "error" in msg:
            err = msg["error"] or {}
            cls = AcpTransportError if msg.get("transportLost") else AcpError
            raise cls(code=err.get("code", -1), message=err.get("message", ""), data=err.get("data"))
        return msg.get("result", {}) or {}

    def notify(self, method: str, params: Optional[dict[str, Any]] = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def respond(self, request_id: Any, result: dict[str, Any]) -> None:
        """Reply to an agent-initiated request (approval decisions, fs reads, terminal output)."""
        self._send({"jsonrpc": "2.0", "id": request_id, "result": result})

    def respond_error(self, request_id: Any, code: int, message: str, data: Any = None) -> None:
        error: dict[str, Any] = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        self._send({"jsonrpc": "2.0", "id": request_id, "error": error})

    def take_notification(self, timeout: float = 0.0) -> Optional[dict[str, Any]]:
        """Next streamed notification (``session/update``), or None on timeout (0 = non-blocking)."""
        try:
            return self._notifications.get(timeout=timeout) if timeout > 0 else self._notifications.get_nowait()
        except queue.Empty:
            return None

    def take_server_request(self, timeout: float = 0.0) -> Optional[dict[str, Any]]:
        """Next agent-initiated request (permission prompt / fs / terminal), or None."""
        try:
            return self._server_requests.get(timeout=timeout) if timeout > 0 else self._server_requests.get_nowait()
        except queue.Empty:
            return None

    def stderr_tail(self, lines: int = 20) -> str:
        with self._stderr_lock:
            return "\n".join(self._stderr_lines[-max(1, lines):])

    # ── internals ─────────────────────────────────────────────────────────────────────
    def _send(self, payload: dict[str, Any]) -> None:
        if self._closed:
            raise AcpTransportError(code=TRANSPORT_LOST_CODE, message="antigravity acp client is closed")
        stdin = self._proc.stdin
        if stdin is None or stdin.closed:
            raise AcpTransportError(code=TRANSPORT_LOST_CODE, message="antigravity acp stdin not available")
        data = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self._send_lock:
            try:
                stdin.write(data)
                stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as exc:
                self._closed = True
                raise AcpTransportError(
                    code=TRANSPORT_LOST_CODE, message=f"antigravity acp stdin closed: {exc}"
                ) from exc

    @staticmethod
    def route(msg: Any) -> str:
        """Classify one decoded message: ``reply`` | ``server_request`` | ``notification`` | ``unknown``."""
        if not isinstance(msg, dict):
            return "unknown"
        has_method = bool(msg.get("method"))
        has_id = "id" in msg and msg.get("id") is not None
        if has_method and has_id:
            return "server_request"
        if has_method:
            return "notification"
        if has_id and ("result" in msg or "error" in msg):
            return "reply"
        return "unknown"

    def _read_stdout(self) -> None:
        stream = self._proc.stdout
        if stream is None:
            self._fail_pending("antigravity acp stdout unavailable")
            return
        try:
            for raw in iter(stream.readline, b""):
                line = raw.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line.decode("utf-8", "replace"))
                except ValueError:
                    logger.debug("antigravity acp: undecodable stdout line %r", line[:200])
                    continue
                self._dispatch(msg)
        except (ValueError, OSError) as exc:  # closed pipe during shutdown
            logger.debug("antigravity acp reader stopped: %s", exc)
        finally:
            self._fail_pending("antigravity acp stdout closed")

    def _dispatch(self, msg: dict[str, Any]) -> None:
        kind = self.route(msg)
        if kind == "reply":
            with self._pending_lock:
                slot = self._pending.pop(msg.get("id"), None)
            if slot is not None:
                with contextlib.suppress(queue.Full):
                    slot.put_nowait(msg)
            else:
                logger.debug("antigravity acp: reply for unknown id %r", msg.get("id"))
        elif kind == "server_request":
            self._server_requests.put(msg)
        elif kind == "notification":
            self._notifications.put(msg)
        else:
            logger.debug("antigravity acp: unclassified message %r", str(msg)[:200])

    def _read_stderr(self) -> None:
        stream = self._proc.stderr
        if stream is None:
            return
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", "replace").rstrip()
                if not line:
                    continue
                with self._stderr_lock:
                    self._stderr_lines.append(line)
                    if len(self._stderr_lines) > STDERR_TAIL_LINES:
                        del self._stderr_lines[: len(self._stderr_lines) - STDERR_TAIL_LINES]
                logger.debug("agy acp stderr: %s", line[:500])
        except (ValueError, OSError):
            return

    def _fail_pending(self, reason: str) -> None:
        with self._pending_lock:
            pending = list(self._pending.items())
            self._pending.clear()
        synthetic = {"error": {"code": TRANSPORT_LOST_CODE, "message": reason}, "transportLost": True}
        for _rid, slot in pending:
            with contextlib.suppress(queue.Full):
                slot.put_nowait(synthetic)


def check_agy_binary(agy_bin: str = "agy", min_version: tuple[int, int, int] = (1, 0, 0)) -> tuple[bool, str]:
    """``(ok, detail)`` for an install check: present, runnable, and new enough."""
    try:
        proc = subprocess.run(
            [agy_bin, "--version"], capture_output=True, text=True, timeout=15, check=False,
            encoding="utf-8", errors="replace",
        )
    except FileNotFoundError:
        return False, f"agy CLI not found at {agy_bin!r}. Install Antigravity CLI and retry."
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"agy CLI at {agy_bin!r} could not be executed: {exc}"
    out = (proc.stdout or proc.stderr or "").strip()
    if proc.returncode != 0:
        return False, f"agy --version failed (exit {proc.returncode}): {out[:200]}"
    match = None
    for token in out.replace("-", " ").split():
        parts = token.split(".")
        if len(parts) == 3 and all(p.isdigit() for p in parts):
            match = tuple(int(p) for p in parts)  # type: ignore[assignment]
            break
    if match is None:
        return True, out.splitlines()[0] if out else "version unknown"
    if match < min_version:
        return False, f"agy {'.'.join(map(str, match))} is older than the required {min_version}"
    return True, ".".join(map(str, match))


if __name__ == "__main__":  # tiny smoke: `python -m agent.transports.antigravity_app_server`
    ok, detail = check_agy_binary(sys.argv[1] if len(sys.argv) > 1 else "agy")
    print(("OK  " if ok else "FAIL") + " " + detail)
    raise SystemExit(0 if ok else 1)
