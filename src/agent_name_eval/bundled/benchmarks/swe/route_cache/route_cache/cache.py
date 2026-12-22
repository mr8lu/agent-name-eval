"""Bounded LRU route cache with monotonic TTL expiration."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
import time
from typing import Any


class TTLRouteCache:
    """Bounded LRU cache expiring entries once `now >= expires_at`."""

    def __init__(
        self,
        capacity: int = 128,
        default_ttl_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be >= 1")
        if default_ttl_s <= 0:
            raise ValueError("default_ttl_s must be > 0")
        self.capacity = int(capacity)
        self.default_ttl_s = float(default_ttl_s)
        self._clock = clock
        self._entries: OrderedDict[str, tuple[Any, float]] = OrderedDict()

    def _is_expired(self, expires_at: float, now: float) -> bool:
        return now > expires_at

    def set(
        self,
        key: str,
        value: Any,
        *,
        ttl_s: float | None = None,
        now: float | None = None,
    ) -> None:
        ts = self._clock() if now is None else now
        eff_ttl = self.default_ttl_s if ttl_s is None else ttl_s
        if len(self._entries) >= self.capacity:
            self._entries.popitem(last=False)
        if key in self._entries:
            self._entries.move_to_end(key)
        self._entries[key] = (value, ts + eff_ttl)

    def get(self, key: str, *, now: float | None = None) -> Any | None:
        ts = self._clock() if now is None else now
        entry = self._entries.get(key)
        if entry is None:
            return None
        val, expires_at = entry
        if self._is_expired(expires_at, ts):
            del self._entries[key]
            return None
        self._entries.move_to_end(key)
        return val

    def __len__(self) -> int:
        return len(self._entries)
