"""Provider-published reasoning effort levels from a ``/models`` probe.

Some OpenAI-compatible endpoints (DeepSeek) answer ``GET /models`` with a per-model
``effort`` block::

    {"id": "deepseek-v4-pro", "context_window": 1048576,
     "effort": {"supported_levels": ["low", "high", "max"], "default_level": "high"}}

That is the vendor's own ladder. ``probe_api_models`` records it here (memory + a
small ``<HERMES_HOME>/cache/provider-effort-caps.json``) and provider profiles read
it from :func:`supported_efforts_for`.

Cache-only on the hot path: never performs I/O beyond the local cache file, never
blocks on HTTP. Cold/unknown -> ``None`` (callers keep their static fallback).
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_MEMORY: Optional[dict[str, dict[str, list[str]]]] = None
_TTL_SECONDS = 24 * 3600


def _host(base_url: Any) -> str:
    text = str(base_url or "").strip()
    if not text:
        return ""
    if "://" not in text:
        text = "https://" + text
    return (urlparse(text).hostname or "").lower()


def _cache_file() -> Path:
    home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
    return home / "cache" / "provider-effort-caps.json"


def _load() -> dict[str, dict[str, list[str]]]:
    global _MEMORY
    if _MEMORY is not None:
        return _MEMORY
    with _LOCK:
        if _MEMORY is not None:
            return _MEMORY
        data: dict[str, dict[str, list[str]]] = {}
        try:
            raw = json.loads(_cache_file().read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("hosts"), dict):
                freshest = float(raw.get("at") or 0)
                if time.time() - freshest < _TTL_SECONDS:
                    for host, table in raw["hosts"].items():
                        if isinstance(table, dict):
                            data[str(host).lower()] = {
                                str(model): [str(lv) for lv in levels]
                                for model, levels in table.items() if isinstance(levels, list)
                            }
        except (OSError, ValueError):
            data = {}
        _MEMORY = data
        return _MEMORY


def _levels(entry: Any) -> tuple[str, ...]:
    effort = entry.get("effort") if isinstance(entry, dict) else None
    raw = effort.get("supported_levels") if isinstance(effort, dict) else None
    if not isinstance(raw, list):
        return ()
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        level = str(item or "").strip().lower()
        if level and level not in seen:
            seen.add(level)
            out.append(level)
    return tuple(out)


def record_discovered_efforts(base_url: Any, items: Iterable[Any]) -> int:
    """Record every ``effort.supported_levels`` block in a ``/models`` reply."""
    host = _host(base_url)
    rows = items if isinstance(items, (list, tuple)) else []
    if not host or not rows:
        return 0
    found: dict[str, list[str]] = {}
    for entry in rows:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("id") or "").strip()
        levels = _levels(entry)
        if model_id and levels:
            found[model_id] = list(levels)
    if not found:
        return 0
    with _LOCK:
        table = _load()
        merged = dict(table.get(host) or {})
        merged.update(found)
        table[host] = merged
        try:
            path = _cache_file()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"at": time.time(), "hosts": table}, indent=2,
                                      sort_keys=True), encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            logger.debug("could not persist provider effort caps", exc_info=True)
    return len(found)


def supported_efforts_for(base_url: Any, model: Any) -> Optional[tuple[str, ...]]:
    """Recorded vendor levels for *(base_url host, model)*, else ``None``."""
    host = _host(base_url)
    wanted = str(model or "").strip().lower()
    if not host or not wanted:
        return None
    table = _load()
    levels = (table.get(host) or {}).get(wanted)
    if not levels:
        # tolerate the vendor's ``-latest`` alias (deepseek-flash-latest -> deepseek-flash)
        bare = wanted.removesuffix("-latest")
        if bare != wanted:
            levels = (table.get(host) or {}).get(bare)
    return tuple(levels) if levels else None


def _reset_for_tests() -> None:
    global _MEMORY
    with _LOCK:
        _MEMORY = None
