"""Per-client-IP limits on the endpoints that cost money or write data.

Counters live in memory, which is enough for one uvicorn process. With several processes or
servers each would count on its own, and the counts are lost on restart: use a shared store then.

The client IP is the ASGI `client` address. Behind a reverse proxy, uvicorn's --proxy-headers sets
it from X-Forwarded-For, only for peers listed in FORWARDED_ALLOW_IPS; this module reads no header.

Windows are fixed, not sliding: each starts at a client's first request in it. Refused requests are
not counted, so hammering does not extend the wait."""

import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from starlette.responses import JSONResponse

MINUTE = 60.0
DAY = 86400.0


@dataclass(frozen=True)
class Limit:
    per_minute: int = 0  # 0 = off
    per_day: int = 0


class RateLimiter:
    def __init__(self, limits: dict[str, Limit], *, clock: Callable[[], float] = time.monotonic,
                 max_entries: int = 10_000) -> None:
        self.limits = limits
        self._clock = clock
        self._max_entries = max_entries
        # (path, ip) -> [[window start, count] for the minute, the same for the day]; oldest use first.
        self._entries: OrderedDict[tuple[str, str], list[list[float]]] = OrderedDict()
        self._next_sweep = 0.0

    def __len__(self) -> int:
        return len(self._entries)

    def check(self, path: str, ip: str) -> int:
        """Count the request and return 0, or return the seconds to wait (and count nothing)."""
        limit = self.limits.get(path)
        if limit is None:
            return 0
        now = self._clock()
        if now >= self._next_sweep:
            self._sweep(now)
        key = (path, ip)
        windows = self._entries.pop(key, None) or [[now, 0], [now, 0]]
        self._entries[key] = windows
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

        wait = 0.0
        for window, length, allowed in zip(windows, (MINUTE, DAY), (limit.per_minute, limit.per_day)):
            if now - window[0] >= length:
                window[0], window[1] = now, 0
            if allowed and window[1] >= allowed:
                wait = max(wait, window[0] + length - now)
        if wait:
            return math.ceil(wait)
        for window in windows:
            window[1] += 1
        return 0

    def _sweep(self, now: float) -> None:
        """Drop entries whose windows have all ended. At most once a minute."""
        self._next_sweep = now + MINUTE
        expired = [
            key for key, (minute, day) in self._entries.items()
            if now - minute[0] >= MINUTE and (not self.limits[key[0]].per_day or now - day[0] >= DAY)
        ]
        for key in expired:
            del self._entries[key]


class RateLimitMiddleware:
    """Refuses a POST over its limit before the body (an audio upload) is read."""

    def __init__(self, app, limiter: RateLimiter) -> None:
        self.app = app
        self.limiter = limiter

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http" and scope["method"] == "POST":
            client = scope.get("client")
            wait = self.limiter.check(scope["path"], client[0] if client else "unknown")
            if wait:
                response = JSONResponse(
                    {"detail": f"Too many requests. Try again in {wait} seconds."},
                    status_code=429,
                    headers={"Retry-After": str(wait)},
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)
