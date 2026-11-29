"""On-disk cache around a rewriter, so ablation runs with an LLM rewriter are cheap and reproducible."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Sequence
from pathlib import Path

from retrieval.rewrite import Rewriter


class CachedRewriter:
    """Returns a stored rewrite when the same (query, history) was rewritten before. Errors are never cached."""

    def __init__(self, inner: Rewriter, path: str | Path | None = None) -> None:
        self._inner = inner
        self._path = Path(path) if path else None
        self._lock = threading.Lock()
        self._data: dict[str, list[str]] = {}
        if self._path and self._path.is_file():
            self._data = json.loads(self._path.read_text(encoding="utf-8"))
        self.calls = 0  # how many times the wrapped rewriter was actually invoked

    @staticmethod
    def _key(query: str, history: Sequence[str]) -> str:
        return hashlib.sha256(json.dumps([query, list(history)]).encode()).hexdigest()

    def rewrite(self, query: str, history: Sequence[str] = ()) -> list[str]:
        key = self._key(query, history)
        with self._lock:
            if key in self._data:
                return list(self._data[key])
        result = self._inner.rewrite(query, history)  # may raise; the pipeline degrades, we cache nothing
        with self._lock:
            self.calls += 1
            self._data[key] = list(result)
            self._flush()
        return list(result)

    def _flush(self) -> None:
        if not self._path:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self._path)
