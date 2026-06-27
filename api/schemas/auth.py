from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, EmailStr


class RoleEnum(str, Enum):
    admin = "admin"
    user = "user"
    viewer = "viewer"


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=128)
    password: str = Field(..., min_length=1)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = Field(default="bearer")
    expires_in: int = Field(default=3600)
    refresh_token: Optional[str] = None


class RefreshRequest(BaseModel):
    refresh_token: str


class TokenData(BaseModel):
    sub: str
    exp: int
    role: RoleEnum = RoleEnum.user
    scopes: list[str] = Field(default_factory=list)


class UserCreate(BaseModel):
    username: str = Field(..., min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_]+$")
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)
    role: RoleEnum = Field(default=RoleEnum.user)


class UserResponse(BaseModel):
    id: str
    username: str
    email: str
    role: RoleEnum
    is_active: bool = True
    created_at: datetime
    last_login: Optional[datetime] = None


class UserUpdate(BaseModel):
    email: Optional[EmailStr] = None
    role: Optional[RoleEnum] = None
    is_active: Optional[bool] = None


class ApiKeyCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=128)
    expires_in_days: Optional[int] = Field(default=None, ge=1, le=365)


class ApiKeyResponse(BaseModel):
    id: str
    name: str
    key_prefix: str
    created_at: datetime
    expires_at: Optional[datetime] = None
    last_used: Optional[datetime] = None
    is_active: bool = True


class ApiKeyFullResponse(ApiKeyResponse):
    full_key: str


class TeamMember(BaseModel):
    user_id: str
    username: str
    role: RoleEnum
    joined_at: datetime


class TeamResponse(BaseModel):
    members: list[TeamMember]
    total: int
