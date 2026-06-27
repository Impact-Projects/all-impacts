from __future__ import annotations

import time
from collections import defaultdict
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(
        self,
        app: ASGIApp,
        max_requests: int = 100,
        window_seconds: int = 60,
        by_ip: bool = True,
        by_api_key: bool = True,
    ) -> None:
        super().__init__(app)
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.by_ip = by_ip
        self.by_api_key = by_api_key
        self._windows: dict[str, list[float]] = defaultdict(list)

    def _get_key(self, request: Request) -> str:
        if self.by_api_key:
            auth = request.headers.get("authorization", "")
            if auth.startswith("Bearer "):
                return f"apikey:{auth[7:]}"
        if self.by_ip:
            ip = request.client.host if request.client else "unknown"
            return f"ip:{ip}"
        return "global"

    def _clean_window(self, key: str, now: float) -> None:
        cutoff = now - self.window_seconds
        self._windows[key] = [t for t in self._windows[key] if t > cutoff]

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.url.path.startswith("/api/v1/health"):
            return await call_next(request)

        key = self._get_key(request)
        now = time.time()
        self._clean_window(key, now)

        if len(self._windows[key]) >= self.max_requests:
            retry_after = int(self.window_seconds - (now - self._windows[key][0]))
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Rate limit exceeded",
                    "retry_after_seconds": retry_after,
                    "limit": self.max_requests,
                    "window_seconds": self.window_seconds,
                },
                headers={
                    "X-RateLimit-Limit": str(self.max_requests),
                    "X-RateLimit-Remaining": "0",
                    "X-RateLimit-Reset": str(int(now + retry_after)),
                    "Retry-After": str(retry_after),
                },
            )

        response = await call_next(request)
        remaining = self.max_requests - len(self._windows[key]) - 1
        response.headers["X-RateLimit-Limit"] = str(self.max_requests)
        response.headers["X-RateLimit-Remaining"] = str(max(0, remaining))
        response.headers["X-RateLimit-Reset"] = str(int(now + self.window_seconds))

        if response.status_code < 400:
            self._windows[key].append(now)

        return response
