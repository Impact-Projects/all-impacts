import logging
import threading
import time
from typing import Any, Optional

logger = logging.getLogger(__name__)


class TokenBucket:
    def __init__(self, capacity: int, refill_rate: float, refill_interval: float = 1.0) -> None:
        if capacity <= 0:
            raise ValueError("Capacity must be positive")
        if refill_rate <= 0:
            raise ValueError("Refill rate must be positive")
        self._capacity = capacity
        self._refill_rate = refill_rate
        self._refill_interval = refill_interval
        self._tokens = float(capacity)
        self._last_refill = time.time()
        self._lock = threading.Lock()

    def _refill(self) -> None:
        now = time.time()
        elapsed = now - self._last_refill
        if elapsed >= self._refill_interval:
            refill_count = int(elapsed / self._refill_interval) * self._refill_rate
            self._tokens = min(self._capacity, self._tokens + refill_count)
            self._last_refill = now

    def consume(self, tokens: int = 1) -> bool:
        with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    @property
    def available(self) -> float:
        with self._lock:
            self._refill()
            return self._tokens

    def reset(self) -> None:
        with self._lock:
            self._tokens = float(self._capacity)
            self._last_refill = time.time()


class SlidingWindowCounter:
    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self._max_requests = max_requests
        self._window_seconds = window_seconds
        self._entries: list[float] = []
        self._lock = threading.Lock()

    def allow(self) -> bool:
        now = time.time()
        with self._lock:
            cutoff = now - self._window_seconds
            self._entries = [t for t in self._entries if t > cutoff]
            if len(self._entries) >= self._max_requests:
                return False
            self._entries.append(now)
            return True

    @property
    def count(self) -> int:
        now = time.time()
        with self._lock:
            cutoff = now - self._window_seconds
            return sum(1 for t in self._entries if t > cutoff)


class RateLimiter:
    def __init__(self, default_limit: int = 100, default_window: int = 60) -> None:
        self._default_limit = default_limit
        self._default_window = default_window
        self._buckets: dict[str, TokenBucket] = {}
        self._windows: dict[str, SlidingWindowCounter] = {}
        self._lock = threading.Lock()

    def check_bucket(self, key: str, capacity: int, refill_rate: float) -> bool:
        with self._lock:
            if key not in self._buckets:
                self._buckets[key] = TokenBucket(capacity, refill_rate)
        return self._buckets[key].consume()

    def check_window(self, key: str, max_requests: Optional[int] = None, window_seconds: Optional[int] = None) -> bool:
        max_r = max_requests or self._default_limit
        window = window_seconds or self._default_window
        with self._lock:
            if key not in self._windows:
                self._windows[key] = SlidingWindowCounter(max_r, window)
        return self._windows[key].allow()

    def get_bucket(self, key: str) -> Optional[TokenBucket]:
        return self._buckets.get(key)

    def get_window(self, key: str) -> Optional[SlidingWindowCounter]:
        return self._windows.get(key)

    def reset_bucket(self, key: str) -> None:
        bucket = self._buckets.get(key)
        if bucket:
            bucket.reset()

    def reset_window(self, key: str) -> None:
        with self._lock:
            self._windows.pop(key, None)

    def reset_all(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._windows.clear()


class RateLimitRule:
    def __init__(
        self,
        route: str,
        capacity: int = 60,
        refill_rate: float = 1.0,
        window_max: int = 100,
        window_seconds: int = 60,
    ) -> None:
        self.route = route
        self.capacity = capacity
        self.refill_rate = refill_rate
        self.window_max = window_max
        self.window_seconds = window_seconds


class RateLimitManager:
    def __init__(self) -> None:
        self._limiter = RateLimiter()
        self._rules: dict[str, RateLimitRule] = {}

    def add_rule(self, rule: RateLimitRule) -> None:
        self._rules[rule.route] = rule

    def check(self, route: str, user_key: str) -> bool:
        rule = self._rules.get(route)
        if rule is None:
            rule = RateLimitRule(route)
        bucket_key = f"bucket:{user_key}:{route}"
        window_key = f"window:{user_key}:{route}"
        bucket_ok = self._limiter.check_bucket(bucket_key, rule.capacity, rule.refill_rate)
        window_ok = self._limiter.check_window(window_key, rule.window_max, rule.window_seconds)
        return bucket_ok and window_ok
