"""Provider-provided reasoning levels for Codex models.

The codex app-server ``model/list`` RPC answers each model with
``supportedReasoningEfforts`` (``reasoningEffort`` strings such as
``low``/``medium``/``high``/``xhigh``/``max``) plus ``defaultReasoningEffort``
— the vendor's own ladder, live for the signed-in plan. Hermes used to guess it
from per-generation static tables (:func:`agent.reasoning_effort.codex_supported_efforts`).

The first session handshake records that reply to
``<HERMES_HOME>/cache/codex-model-efforts.json`` (atomic replace, no secrets);
``codex_supported_efforts`` prefers the recorded ladder and keeps the static
tables only as the cold-cache fallback.

Levels are filtered onto the OpenAI-compatible wire vocabulary: codex also
lists harness-only entries (``ultra``, ``persistent``) which are not wire
levels — ``ultra`` stays handled by ``route_supported_efforts``.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_MEMORY: Optional[dict[str, tuple[str, ...]]] = None


def _cache_file() -> Path:
    home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
    return home / "cache" / "codex-model-efforts.json"


def _normalize(raw_levels: Iterable[Any]) -> tuple[str, ...]:
    from agent.reasoning_effort import OPENAI_COMPAT_WIRE_EFFORTS

    seen: set[str] = set()
    levels: list[str] = []
    for item in raw_levels:
        level = str(item or "").strip().lower()
        if level and level in OPENAI_COMPAT_WIRE_EFFORTS and level not in seen:
            seen.add(level)
            levels.append(level)
    return tuple(levels)


def _levels_from_entry(entry: dict[str, Any]) -> tuple[str, ...]:
    raw = entry.get("supportedReasoningEfforts")
    if not isinstance(raw, list):
        return ()
    values: list[Any] = []
    for item in raw:
        if isinstance(item, dict):
            values.append(item.get("reasoningEffort"))
        else:
            values.append(item)
    return _normalize(values)


def record_codex_model_efforts(payload: Any) -> dict[str, tuple[str, ...]]:
    """Parse a ``model/list`` reply into ``{model_id: levels}`` and persist it."""
    global _MEMORY
    rows = payload.get("data") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        return {}
    recorded: dict[str, tuple[str, ...]] = {}
    for entry in rows:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("id") or entry.get("model") or "").strip()
        levels = _levels_from_entry(entry)
        if model_id and levels:
            recorded[model_id] = levels
    if not recorded:
        return {}
    with _LOCK:
        _MEMORY = dict(recorded)
        try:
            path = _cache_file()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({k: list(v) for k, v in recorded.items()},
                                      indent=2, sort_keys=True), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            logger.debug("could not persist codex model efforts cache", exc_info=True)
    return recorded


def _load_from_disk() -> dict[str, tuple[str, ...]]:
    global _MEMORY
    if _MEMORY is not None:
        return _MEMORY
    with _LOCK:
        if _MEMORY is not None:
            return _MEMORY
        data: dict[str, tuple[str, ...]] = {}
        try:
            raw = json.loads(_cache_file().read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key, levels in raw.items():
                    if isinstance(levels, list):
                        norm = _normalize(levels)
                        if norm:
                            data[str(key)] = norm
        except (OSError, ValueError):
            data = {}
        _MEMORY = data
        return _MEMORY


def needs_probe() -> bool:
    """True when no provider-provided ladder has been recorded yet."""
    return not _load_from_disk()


def _reset_for_tests() -> None:
    global _MEMORY
    with _LOCK:
        _MEMORY = None


def codex_live_supported_efforts(model: Optional[str]) -> Optional[tuple[str, ...]]:
    """The recorded vendor ladder for *model*, or ``None`` when unknown/cold."""
    bare = (model or "").strip().lower().rsplit("/", 1)[-1]
    if not bare:
        return None
    table = _load_from_disk()
    if not table:
        return None
    for candidate, levels in table.items():
        if candidate.strip().lower().rsplit("/", 1)[-1] == bare:
            return levels or None
    return None
