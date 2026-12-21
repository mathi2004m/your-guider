"""Minimal in-memory sliding-window rate limiter (protects free LLM quotas on a public demo)."""

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request


class RateLimiter:
    def __init__(self, per_minute: int) -> None:
        self._limit = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    @staticmethod
    def _client_id(request: Request) -> str:
        forwarded = request.headers.get("x-forwarded-for", "")
        return forwarded.split(",")[0].strip() or (request.client.host if request.client else "unknown")

    def __call__(self, request: Request) -> None:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[self._client_id(request)]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self._limit:
                raise HTTPException(429, "Too many questions. Please wait a minute.")
            hits.append(now)
