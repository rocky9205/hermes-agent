"""Project ACP ``session/update`` notifications into Hermes' message shapes.

The Antigravity CLI streams ``session/update`` notifications (verified against agy 1.5.30 and
the native adapter's vocabulary):

    agent_message_chunk   incremental assistant text
    agent_thought_chunk   incremental reasoning/thinking text
    tool_call             a tool call started (toolCallId, title, kind, rawInput, status)
    tool_call_update      status/content of that call (completed | failed | pending)
    plan                  the agent's own plan list
    usage_update          token accounting for the turn
    session_info_update / available_commands_update   session metadata

Hermes needs two different views of the same stream:

* **live** — text deltas and tool start/completion go straight to the UI bridge;
* **history** — the same events, folded into ``assistant`` / ``tool`` messages, are what the
  session DB stores and what memory + skill review later read.

This projector produces the second view and hands the deltas to the caller for the first, so
one notification is absorbed once and both consumers stay in sync.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

#: ACP tool-call kinds agy emits; used only to name the projected tool call.
_TOOL_KINDS = frozenset({"read", "edit", "delete", "move", "search", "execute", "think", "fetch", "other"})

#: Statuses that mean the call is over (the result row is emitted once, on the transition).
_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})


@dataclass(slots=True)
class ProjectionResult:
    """What one notification contributed."""

    messages: list[dict[str, Any]] = field(default_factory=list)
    text_delta: str = ""
    thought_delta: str = ""
    is_tool_iteration: bool = False
    usage: Optional[dict[str, Any]] = None


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _chunk_text(update: dict[str, Any]) -> str:
    """Text of a ``*_chunk`` update: ACP nests it under ``content`` (a text block)."""
    content = update.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        text = content.get("text")
        if isinstance(text, str):
            return text
    text = update.get("text")
    return text if isinstance(text, str) else ""


def _render_tool_content(content: Any) -> str:
    """Tool result text from ACP ``content`` (string, blocks, or a list of blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        text = content.get("text")
        return text if isinstance(text, str) else json.dumps(content, ensure_ascii=False)[:8000]
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                text = block.get("text")
                parts.append(text if isinstance(text, str) else json.dumps(block, ensure_ascii=False))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)[:8000]
    return "" if content is None else str(content)[:8000]


def _usage_from(update: dict[str, Any]) -> dict[str, Any]:
    """Normalise agy's usage payload onto Hermes' canonical token names."""
    usage = _dict(update.get("usage")) or _dict(update)
    mapping = {
        "inputTokens": "input_tokens",
        "input_tokens": "input_tokens",
        "outputTokens": "output_tokens",
        "output_tokens": "output_tokens",
        "thoughtTokens": "reasoning_tokens",
        "reasoning_tokens": "reasoning_tokens",
        "cachedReadTokens": "cache_read_tokens",
        "cached_read_tokens": "cache_read_tokens",
        "cachedWriteTokens": "cache_write_tokens",
        "totalTokens": "total_tokens",
    }
    out: dict[str, Any] = {}
    for src, dst in mapping.items():
        value = usage.get(src)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[dst] = int(value)
    return out


class AntigravityEventProjector:
    """Stateful folder for one turn's ACP notifications."""

    def __init__(self) -> None:
        self._text: list[str] = []
        self._thought: list[str] = []
        self._open_calls: dict[str, dict[str, Any]] = {}
        self._closed_calls: set[str] = set()
        self.usage: dict[str, Any] = {}

    # ── accumulated state ─────────────────────────────────────────────────────────────
    @property
    def text(self) -> str:
        return "".join(self._text)

    @property
    def thought(self) -> str:
        return "".join(self._thought)

    def final_text(self) -> Optional[str]:
        """The assembled assistant reply, or None when the turn produced no text."""
        text = self.text
        return text if text.strip() else None

    # ── projection ────────────────────────────────────────────────────────────────────
    def project(self, note: dict[str, Any]) -> ProjectionResult:
        """Fold one ``session/update`` notification (or any message; unknown ones are ignored)."""
        result = ProjectionResult()
        if _dict(note).get("method") != "session/update":
            return result
        update = _dict(_dict(note.get("params")).get("update"))
        kind = str(update.get("sessionUpdate") or "").strip()

        if kind == "agent_message_chunk":
            delta = _chunk_text(update)
            if delta:
                self._text.append(delta)
                result.text_delta = delta
            return result

        if kind == "agent_thought_chunk":
            delta = _chunk_text(update)
            if delta:
                self._thought.append(delta)
                result.thought_delta = delta
            return result

        if kind == "tool_call":
            message, opened = self._project_tool_start(update)
            if message is not None:
                result.messages.append(message)
                result.is_tool_iteration = True
            result.is_tool_iteration = result.is_tool_iteration or opened
            return result

        if kind == "tool_call_update":
            message = self._project_tool_update(update)
            if message is not None:
                result.messages.append(message)
            return result

        if kind == "usage_update":
            usage = _usage_from(update)
            if usage:
                self.usage.update(usage)
                result.usage = usage
            return result

        # plan / session_info_update / available_commands_update / current_mode_update:
        # session metadata, nothing to persist as a message.
        return result

    def _project_tool_start(self, update: dict[str, Any]) -> tuple[Optional[dict[str, Any]], bool]:
        call_id = str(update.get("toolCallId") or "").strip()
        if not call_id or call_id in self._open_calls or call_id in self._closed_calls:
            return None, False
        title = str(update.get("title") or "").strip()
        kind = str(update.get("kind") or "").strip().lower()
        name = f"agy_{kind}" if kind in _TOOL_KINDS else "agy_tool"
        arguments: dict[str, Any] = {}
        if title:
            arguments["title"] = title
        raw_input = update.get("rawInput")
        if raw_input is not None:
            arguments["input"] = raw_input
        self._open_calls[call_id] = {"name": name, "title": title, "kind": kind}
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
                }
            ],
        }
        return message, True

    def _project_tool_update(self, update: dict[str, Any]) -> Optional[dict[str, Any]]:
        call_id = str(update.get("toolCallId") or "").strip()
        if not call_id:
            return None
        status = str(update.get("status") or "").strip().lower()
        if status not in _TERMINAL_STATUSES:
            return None  # still running: nothing to persist yet
        if call_id in self._closed_calls:
            return None
        self._closed_calls.add(call_id)
        body = _render_tool_content(update.get("content") or update.get("rawOutput"))
        if status == "failed":
            body = f"[failed] {body}".strip()
        elif status == "cancelled":
            body = f"[cancelled] {body}".strip()
        return {"role": "tool", "tool_call_id": call_id, "content": body or f"[{status}]"}
