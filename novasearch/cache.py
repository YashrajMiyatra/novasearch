"""
LRU + TTL Query Result Cache for NovaSearch.
Caches query results in-memory with O(1) LRU eviction, optional TTL expiration,
and hit/miss rate diagnostics without external dependencies.
"""

from __future__ import annotations
from collections import OrderedDict
import time
from typing import Any, Dict, Optional, Tuple


class QueryCache:
    """In-memory LRU + TTL cache for search query results."""

    def __init__(self, max_size: int = 128, ttl_seconds: Optional[float] = None) -> None:
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError(f"ttl_seconds must be positive, got {ttl_seconds}")

        self.max_size = int(max_size)
        self.ttl_seconds = float(ttl_seconds) if ttl_seconds is not None else None
        self._entries: OrderedDict[Tuple[Any, ...], Tuple[Any, Optional[float]]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: Tuple[Any, ...], now: Optional[float] = None) -> Optional[Any]:
        """Returns cached search results if present and unexpired, else None."""
        item = self._entries.get(key)
        if item is None:
            self.misses += 1
            return None

        value, expires_at = item
        cur_time = time.monotonic() if now is None else now
        if expires_at is not None and cur_time >= expires_at:
            del self._entries[key]
            self.misses += 1
            return None

        self._entries.move_to_end(key)
        self.hits += 1
        return value

    def put(self, key: Tuple[Any, ...], value: Any, now: Optional[float] = None) -> None:
        """Stores a query result, evicting the least-recently used entry if at capacity."""
        cur_time = time.monotonic() if now is None else now
        expires_at = (cur_time + self.ttl_seconds) if self.ttl_seconds is not None else None
        if key in self._entries:
            self._entries.move_to_end(key)
        elif len(self._entries) >= self.max_size:
            self._entries.popitem(last=False)
        self._entries[key] = (value, expires_at)

    def invalidate(self) -> None:
        """Clears all cached query entries (call after index mutations)."""
        self._entries.clear()

    def stats(self) -> Dict[str, Any]:
        """Returns cache occupancy and hit-rate metrics."""
        total = self.hits + self.misses
        return {
            "size": len(self._entries),
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
        }
