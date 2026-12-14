"""Keys, rate limits and the slot gate. Everything here is in memory and
thread-safe; nothing here touches the network."""
from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from collections import deque
from typing import Deque, Dict, List, Optional

from .config import Key

KEY_PREFIX = "gd-"


def new_key() -> str:
    """A fresh API key. Show it once; store only sha256(key)."""
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def find_key(keys: List[Key], raw: Optional[str]) -> Optional[Key]:
    """The key whose hash matches, compared in constant time."""
    if not raw:
        return None
    digest = hash_key(raw)
    found = None
    for k in keys:
        # Compare against every key so the time taken does not say which one
        # came close.
        if hmac.compare_digest(k.sha256, digest):
            found = k
    return found


class RateLimiter:
    """Requests per key per rolling minute."""

    def __init__(self) -> None:
        self._seen: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: Key, now: Optional[float] = None) -> "tuple[bool, int]":
        """(allowed, seconds until the oldest request leaves the window)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            q = self._seen.setdefault(key.sha256, deque())
            while q and now - q[0] >= 60:
                q.popleft()
            if len(q) >= key.per_minute:
                return False, max(1, int(60 - (now - q[0])) + 1)
            q.append(now)
            return True, 0


class SlotGate:
    """At most `inflight` requests on the GPU, at most `waiting` in line.

    A full line is refused at once rather than queued: a caller that has
    another provider should go there now, not after a long wait in a queue it
    could not see. This is also why the upstream's own queue should be short.
    """

    def __init__(self, inflight: int, waiting: int, wait_seconds: float) -> None:
        self._slots = threading.BoundedSemaphore(inflight)
        self._lock = threading.Lock()
        self._waiting = 0
        self._inflight = 0
        self.max_waiting = waiting
        self.wait_seconds = wait_seconds

    def enter(self) -> str:
        """'ok' (you hold a slot; call leave()), 'full' or 'timeout'."""
        if self._slots.acquire(blocking=False):
            with self._lock:
                self._inflight += 1
            return "ok"
        with self._lock:
            if self._waiting >= self.max_waiting:
                return "full"
            self._waiting += 1
        try:
            got = self._slots.acquire(timeout=self.wait_seconds)
        finally:
            with self._lock:
                self._waiting -= 1
        if not got:
            return "timeout"
        with self._lock:
            self._inflight += 1
        return "ok"

    def leave(self) -> None:
        with self._lock:
            self._inflight -= 1
        self._slots.release()

    def snapshot(self) -> dict:
        with self._lock:
            return {"inflight": self._inflight, "waiting": self._waiting}
