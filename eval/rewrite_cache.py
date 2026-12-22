"""On-disk cache around a rewriter, so ablation runs with an LLM rewriter are cheap and reproducible."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path

from retrieval.rewrite import Rewriter


def _rewriter_identity(rewriter: Rewriter) -> str:
    cls_name = type(rewriter).__name__
    client = getattr(rewriter, "_client", None)
    if client is not None:
        model = getattr(client, "_model", None)
        if model:
            return f"{cls_name}:{type(client).__name__}:{model}"
        return f"{cls_name}:{type(client).__name__}"
    return cls_name


class CachedRewriter:
    """Returns a stored rewrite when the same (rewriter_id, query, history) was rewritten before. Errors are never cached."""

    def __init__(self, inner: Rewriter, path: str | Path | None = None) -> None:
        self._inner = inner
        self._rewriter_id = _rewriter_identity(inner)
        self._path = Path(path) if path else None
        self._lock = threading.Lock()
        self._data: dict[str, list[str]] = {}
        if self._path and self._path.is_file():
            try:
                raw = self._path.read_text(encoding="utf-8").strip()
                loaded = json.loads(raw) if raw else {}
                if isinstance(loaded, dict):
                    self._data = {
                        str(k): [str(x) for x in v]
                        for k, v in loaded.items()
                        if isinstance(v, list) and all(isinstance(x, str) for x in v)
                    }
            except (OSError, json.JSONDecodeError, ValueError):
                self._data = {}
        self.calls = 0  # how many times the wrapped rewriter was actually invoked

    @staticmethod
    def _key(query: str, history: Sequence[str], rewriter_id: str = "") -> str:
        payload = [rewriter_id, query, list(history)]
        return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()

    def rewrite(self, query: str, history: Sequence[str] = ()) -> list[str]:
        key = self._key(query, history, self._rewriter_id)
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
        fd, tmp_name = tempfile.mkstemp(dir=self._path.parent, prefix=f".{self._path.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(self._data, fh, indent=1, sort_keys=True)
            os.replace(tmp_name, self._path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
