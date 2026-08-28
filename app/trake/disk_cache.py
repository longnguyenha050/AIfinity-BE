"""Disk-backed verdict cache for TRAKE's LLM stages.

The provider does not honor `seed`, so every fresh process would re-draw the
decomposition/lineup/validation verdicts — reshuffling retrieval and ranking
between RESTARTS even though in-memory caches made re-runs stable within one
process (measured 28/8: a backend restart flipped two queries' top videos).
Persisting verdicts keyed by their full input makes the pipeline
deterministic across restarts and makes ranking changes testable against
fixed retrieval.

One JSON file per namespace under ``data/trake_cache/``. Values are plain
dicts (pydantic ``model_dump``). Corrupt or unreadable files behave as an
empty cache; writes are atomic (tmp + rename) and never raise.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from app.core.logging import logger

_CACHE_DIR = Path("./data/trake_cache")
_MAX_ENTRIES = 500

_loaded: dict[str, dict[str, dict]] = {}


def _digest(key: object) -> str:
    raw = json.dumps(key, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _load(namespace: str) -> dict[str, dict]:
    if namespace not in _loaded:
        path = _CACHE_DIR / f"{namespace}.json"
        try:
            _loaded[namespace] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _loaded[namespace] = {}
    return _loaded[namespace]


def get(namespace: str, key: object) -> dict | None:
    """Cached value for `key`, or None."""
    return _load(namespace).get(_digest(key))


def put(namespace: str, key: object, value: dict) -> None:
    """Store and persist one verdict; failures are logged, never raised."""
    store = _load(namespace)
    if len(store) >= _MAX_ENTRIES:
        store.pop(next(iter(store)))
    store[_digest(key)] = value
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=_CACHE_DIR, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(store, handle, ensure_ascii=False)
        os.replace(tmp, _CACHE_DIR / f"{namespace}.json")
    except OSError as exc:
        logger.warning(f"trake disk cache write failed ({namespace}): {exc}")
