"""Small thread-safe LRU cache with a time-to-live."""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any


class TTLCache:
    def __init__(
        self, max_size: int = 1024, ttl_s: float = 60.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        if max_size < 1 or not math.isfinite(ttl_s) or ttl_s <= 0:
            raise ValueError("max_size must be >= 1 and ttl_s must be finite and > 0")
        self._max_size, self._ttl_s, self._clock = max_size, ttl_s, clock
        self._items: OrderedDict[Hashable, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: Hashable, default: Any = None) -> Any:
        with self._lock:
            entry = self._items.get(key)
            if entry is None or self._clock() - entry[0] > self._ttl_s:
                self._items.pop(key, None)
                self.misses += 1
                return default
            self._items.move_to_end(key)
            self.hits += 1
            return entry[1]

    def put(self, key: Hashable, value: Any) -> None:
        with self._lock:
            self._items[key] = (self._clock(), value)
            self._items.move_to_end(key)
            while len(self._items) > self._max_size:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)
