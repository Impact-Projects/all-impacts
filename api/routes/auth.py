from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, Depends

from api.deps import (
    AuthService,
    get_auth_service,
    get_current_user,
    get_optional_user,
    require_role,
)
from api.middleware.error_handler import AppException, AuthError, ConflictError, NotFoundError
from api.schemas.auth import (
    ApiKeyCreate,
    ApiKeyFullResponse,
    ApiKeyResponse,
    LoginRequest,
    LoginResponse,
    RefreshRequest,
    RoleEnum,
    TeamMember,
    TeamResponse,
    UserCreate,
    UserResponse,
    UserUpdate,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/auth", tags=["Auth"])


@router.post("/login", response_model=LoginResponse)
async def login(
    req: LoginRequest,
    auth: AuthService = Depends(get_auth_service),
) -> LoginResponse:
    user = auth.authenticate_user(req.username, req.password)
    if user is None:
        raise AuthError("Invalid username or password")

    access_token = auth.generate_token(req.username, role=user.get("role", "user"))
    refresh_token = auth.generate_refresh_token(req.username)
    user["last_login"] = datetime.utcnow().isoformat()

    return LoginResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        expires_in=3600,
    )


@router.post("/refresh", response_model=LoginResponse)
async def refresh_token(
    req: RefreshRequest,
    auth: AuthService = Depends(get_auth_service),
) -> LoginResponse:
    username = auth.use_refresh_token(req.refresh_token)
    if username is None:
        raise AuthError("Invalid or expired refresh token")
    user = auth.get_user(username)
    if user is None:
        raise AuthError("User not found")

    access_token = auth.generate_token(username, role=user.get("role", "user"))
    new_refresh = auth.generate_refresh_token(username)
    return LoginResponse(access_token=access_token, refresh_token=new_refresh, expires_in=3600)


@router.post("/register", response_model=UserResponse, status_code=201)
async def register(
    req: UserCreate,
    auth: AuthService = Depends(get_auth_service),
) -> UserResponse:
    existing = auth.get_user(req.username)
    if existing:
        raise ConflictError(f"Username '{req.username}' is already taken")
    user = auth.create_user(req.username, req.email, req.password, role=req.role.value)
    logger.info("User '%s' registered with role '%s'", req.username, req.role.value)
    return UserResponse(
        id=user["id"],
        username=user["username"],
        email=user["email"],
        role=RoleEnum(user["role"]),
        is_active=user["is_active"],
        created_at=datetime.fromisoformat(user["created_at"]),
        last_login=None,
    )


@router.get("/me", response_model=UserResponse)
async def get_current_user_info(
    current_user: dict[str, Any] = Depends(get_current_user),
    auth: AuthService = Depends(get_auth_service),
) -> UserResponse:
    username = current_user.get("sub", "")
    user = auth.get_user(username)
    if user is None:
        raise NotFoundError("User not found")
    return UserResponse(
        id=user["id"],
        username=user["username"],
        email=user["email"],
        role=RoleEnum(user["role"]),
        is_active=user["is_active"],
        created_at=datetime.fromisoformat(user["created_at"]),
        last_login=datetime.fromisoformat(user["last_login"]) if user.get("last_login") else None,
    )


@router.patch("/me", response_model=UserResponse)
async def update_current_user(
    req: UserUpdate,
    current_user: dict[str, Any] = Depends(get_current_user),
    auth: AuthService = Depends(get_auth_service),
) -> UserResponse:
    username = current_user.get("sub", "")
    updates = {}
    if req.email is not None:
        updates["email"] = req.email
    user = auth.update_user(username, updates)
    if user is None:
        raise NotFoundError("User not found")
    return UserResponse(
        id=user["id"],
        username=user["username"],
        email=user["email"],
        role=RoleEnum(user["role"]),
        is_active=user["is_active"],
        created_at=datetime.fromisoformat(user["created_at"]),
        last_login=datetime.fromisoformat(user["last_login"]) if user.get("last_login") else None,
    )


@router.get("/users", response_model=list[UserResponse])
async def list_users(
    auth: AuthService = Depends(get_auth_service),
    user: dict[str, Any] = Depends(require_role("admin")),
) -> list[UserResponse]:
    users = auth.list_users()
    return [
        UserResponse(
            id=u["id"],
            username=u["username"],
            email=u["email"],
            role=RoleEnum(u["role"]),
            is_active=u["is_active"],
            created_at=datetime.fromisoformat(u["created_at"]),
            last_login=datetime.fromisoformat(u["last_login"]) if u.get("last_login") else None,
        )
        for u in users
    ]


@router.get("/users/{username}", response_model=UserResponse)
async def get_user(
    username: str,
    auth: AuthService = Depends(get_auth_service),
    user: dict[str, Any] = Depends(require_role("admin")),
) -> UserResponse:
    u = auth.get_user(username)
    if u is None:
        raise NotFoundError(f"User '{username}' not found")
    return UserResponse(
        id=u["id"],
        username=u["username"],
        email=u["email"],
        role=RoleEnum(u["role"]),
        is_active=u["is_active"],
        created_at=datetime.fromisoformat(u["created_at"]),
        last_login=datetime.fromisoformat(u["last_login"]) if u.get("last_login") else None,
    )


@router.patch("/users/{username}", response_model=UserResponse)
async def update_user(
    username: str,
    req: UserUpdate,
    auth: AuthService = Depends(get_auth_service),
    user: dict[str, Any] = Depends(require_role("admin")),
) -> UserResponse:
    updates = {}
    if req.email is not None:
        updates["email"] = req.email
    if req.role is not None:
        updates["role"] = req.role.value
    if req.is_active is not None:
        updates["is_active"] = req.is_active
    u = auth.update_user(username, updates)
    if u is None:
        raise NotFoundError(f"User '{username}' not found")
    return UserResponse(
        id=u["id"],
        username=u["username"],
        email=u["email"],
        role=RoleEnum(u["role"]),
        is_active=u["is_active"],
        created_at=datetime.fromisoformat(u["created_at"]),
        last_login=datetime.fromisoformat(u["last_login"]) if u.get("last_login") else None,
    )


@router.get("/api-keys", response_model=list[ApiKeyResponse])
async def list_api_keys(
    current_user: dict[str, Any] = Depends(get_current_user),
    auth: AuthService = Depends(get_auth_service),
) -> list[ApiKeyResponse]:
    username = current_user.get("sub", "")
    user = auth.get_user(username)
    if user is None:
        raise NotFoundError("User not found")
    keys = auth.get_api_keys(user["id"])
    return [
        ApiKeyResponse(
            id=k["id"],
            name=k["name"],
            key_prefix=k["key_prefix"],
            created_at=datetime.fromisoformat(k["created_at"]),
            expires_at=datetime.fromisoformat(k["expires_at"]) if k.get("expires_at") else None,
            last_used=None,
            is_active=k["is_active"],
        )
        for k in keys
    ]


@router.post("/api-keys", response_model=ApiKeyFullResponse, status_code=201)
async def create_api_key(
    req: ApiKeyCreate,
    current_user: dict[str, Any] = Depends(get_current_user),
    auth: AuthService = Depends(get_auth_service),
) -> ApiKeyFullResponse:
    username = current_user.get("sub", "")
    user = auth.get_user(username)
    if user is None:
        raise NotFoundError("User not found")
    key_id, full_key = auth.create_api_key(
        user["id"],
        req.name,
        role=user.get("role", "user"),
        expires_in_days=req.expires_in_days,
    )
    key_data = auth.get_api_keys(user["id"])
    created = [k for k in key_data if k["id"] == key_id][0]
    return ApiKeyFullResponse(
        id=created["id"],
        name=created["name"],
        key_prefix=created["key_prefix"],
        full_key=full_key,
        created_at=datetime.fromisoformat(created["created_at"]),
        expires_at=datetime.fromisoformat(created["expires_at"]) if created.get("expires_at") else None,
        last_used=None,
        is_active=created["is_active"],
    )


@router.delete("/api-keys/{key_id}", response_model=dict[str, Any])
async def revoke_api_key(
    key_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
    auth: AuthService = Depends(get_auth_service),
) -> dict[str, Any]:
    success = auth.revoke_api_key(key_id)
    if not success:
        raise NotFoundError(f"API key '{key_id}' not found")
    return {"key_id": key_id, "revoked": True}
