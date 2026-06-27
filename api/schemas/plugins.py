from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class PluginStatusEnum(str, Enum):
    active = "active"
    inactive = "inactive"
    error = "error"


class PluginTypeEnum(str, Enum):
    mitigation = "mitigation"
    hook = "hook"
    custom = "custom"


class PluginInfo(BaseModel):
    name: str
    version: str
    description: Optional[str] = None
    author: Optional[str] = None
    plugin_type: PluginTypeEnum
    status: PluginStatusEnum
    dependencies: list[str] = Field(default_factory=list)
    entry_point: Optional[str] = None
    loaded_at: Optional[datetime] = None
    enabled: bool = True
    config: dict[str, Any] = Field(default_factory=dict)


class PluginListResponse(BaseModel):
    plugins: list[PluginInfo]
    total: int


class PluginInstallRequest(BaseModel):
    source: str = Field(..., description="Plugin source: PyPI package, local path, or Git URL")
    name: Optional[str] = None
    config: dict[str, Any] = Field(default_factory=dict)
    enable: bool = Field(default=True)


class PluginInstallResponse(BaseModel):
    name: str
    version: str
    installed: bool
    status: PluginStatusEnum


class PluginConfigUpdate(BaseModel):
    config: dict[str, Any]
