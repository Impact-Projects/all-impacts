from __future__ import annotations

import logging
import traceback
from typing import Callable

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

logger = logging.getLogger("lmdd.api.error")


class AppException(Exception):
    def __init__(self, detail: str, status_code: int = 400, error_code: str | None = None) -> None:
        self.detail = detail
        self.status_code = status_code
        self.error_code = error_code
        super().__init__(detail)


class NotFoundError(AppException):
    def __init__(self, detail: str = "Resource not found") -> None:
        super().__init__(detail=detail, status_code=404, error_code="not_found")


class ConflictError(AppException):
    def __init__(self, detail: str = "Resource already exists") -> None:
        super().__init__(detail=detail, status_code=409, error_code="conflict")


class ValidationError(AppException):
    def __init__(self, detail: str = "Validation failed") -> None:
        super().__init__(detail=detail, status_code=422, error_code="validation_error")


class AuthError(AppException):
    def __init__(self, detail: str = "Authentication required") -> None:
        super().__init__(detail=detail, status_code=401, error_code="auth_error")


class ForbiddenError(AppException):
    def __init__(self, detail: str = "Permission denied") -> None:
        super().__init__(detail=detail, status_code=403, error_code="forbidden")


class ErrorHandlingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Callable) -> JSONResponse:
        try:
            response = await call_next(request)
            return response
        except AppException as e:
            return JSONResponse(
                status_code=e.status_code,
                content={
                    "detail": e.detail,
                    "error_code": e.error_code,
                    "path": request.url.path,
                },
            )
        except Exception as e:
            logger.error(
                "Unhandled exception: %s\n%s",
                str(e),
                traceback.format_exc(),
            )
            return JSONResponse(
                status_code=500,
                content={
                    "detail": "Internal server error",
                    "error_code": "internal_error",
                    "path": request.url.path,
                },
            )
