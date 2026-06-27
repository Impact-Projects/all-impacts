from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, Depends

from api.deps import get_optional_user, require_role
from api.middleware.error_handler import ConflictError, NotFoundError
from api.schemas.plugins import (
    PluginConfigUpdate,
    PluginInfo,
    PluginInstallRequest,
    PluginInstallResponse,
    PluginListResponse,
    PluginStatusEnum,
    PluginTypeEnum,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/plugins", tags=["Plugins"])

_builtin_plugins: list[dict[str, Any]] = [
    {
        "name": "mad",
        "version": "1.0.0",
        "description": "Modality-Aware Decoding: contrastive decoding with modality-specific weights",
        "author": "LMDD Team",
        "plugin_type": "mitigation",
        "status": "active",
        "dependencies": [],
        "entry_point": "core.MAD.MAD",
        "loaded_at": datetime.utcnow(),
        "enabled": True,
        "config": {"gamma": 2.5},
    },
    {
        "name": "ara",
        "version": "1.0.0",
        "description": "Attention Re-Alignment: monitoring and intervention hooks for attention heads",
        "author": "LMDD Team",
        "plugin_type": "mitigation",
        "status": "active",
        "dependencies": [],
        "entry_point": "core.ARA.ARA",
        "loaded_at": datetime.utcnow(),
        "enabled": True,
        "config": {"threshold": 0.3, "amplification_factor": 2.0},
    },
    {
        "name": "lime",
        "version": "1.0.0",
        "description": "Layer-wise Integrated Mitigation through LRP-based KV-cache boosting",
        "author": "LMDD Team",
        "plugin_type": "mitigation",
        "status": "active",
        "dependencies": [],
        "entry_point": "core.LIME.LIME",
        "loaded_at": datetime.utcnow(),
        "enabled": True,
        "config": {"balance_threshold": 0.3, "scale": 2.0},
    },
    {
        "name": "iris",
        "version": "1.0.0",
        "description": "Iterative Refinement for Image-faithful Synthesis: RVG scoring and DPO training",
        "author": "LMDD Team",
        "plugin_type": "mitigation",
        "status": "active",
        "dependencies": ["mad"],
        "entry_point": "core.IRIS",
        "loaded_at": datetime.utcnow(),
        "enabled": True,
        "config": {"lambda_cvp": 0.1, "beta_dpo": 0.1},
    },
    {
        "name": "avcr",
        "version": "1.0.0",
        "description": "Active Verification and Context Refinement: check-reason-fold loop",
        "author": "LMDD Team",
        "plugin_type": "mitigation",
        "status": "active",
        "dependencies": [],
        "entry_point": "core.AVCR.AVCR",
        "loaded_at": datetime.utcnow(),
        "enabled": True,
        "config": {"max_fold_interval": 200},
    },
]

_installed_plugins: dict[str, dict[str, Any]] = {p["name"]: p for p in _builtin_plugins}


@router.get("", response_model=PluginListResponse)
async def list_plugins(
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> PluginListResponse:
    plugins = list(_installed_plugins.values())
    return PluginListResponse(
        plugins=[PluginInfo(**p) for p in plugins],
        total=len(plugins),
    )


@router.get("/{name}", response_model=PluginInfo)
async def get_plugin(
    name: str,
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> PluginInfo:
    plugin = _installed_plugins.get(name)
    if plugin is None:
        raise NotFoundError(f"Plugin '{name}' not found")
    return PluginInfo(**plugin)


@router.post("", response_model=PluginInstallResponse, status_code=201)
async def install_plugin(
    req: PluginInstallRequest,
    user: dict[str, Any] = Depends(require_role("admin")),
) -> PluginInstallResponse:
    name = req.name or req.source.split("/")[-1].replace(".py", "")
    if name in _installed_plugins:
        raise ConflictError(f"Plugin '{name}' is already installed")

    now = datetime.utcnow()
    plugin_info = {
        "name": name,
        "version": "0.1.0",
        "description": f"Custom plugin from {req.source}",
        "author": "user",
        "plugin_type": "custom",
        "status": "active",
        "dependencies": [],
        "entry_point": req.source,
        "loaded_at": now,
        "enabled": req.enable,
        "config": req.config,
    }
    _installed_plugins[name] = plugin_info
    logger.info("Plugin '%s' installed from %s", name, req.source)
    return PluginInstallResponse(name=name, version="0.1.0", installed=True, status=PluginStatusEnum.active)


@router.delete("/{name}", response_model=dict[str, Any])
async def remove_plugin(
    name: str,
    user: dict[str, Any] = Depends(require_role("admin")),
) -> dict[str, Any]:
    if name not in _installed_plugins:
        raise NotFoundError(f"Plugin '{name}' not found")
    if name in {p["name"] for p in _builtin_plugins}:
        return {"name": name, "removed": False, "reason": "Built-in plugins cannot be removed"}
    del _installed_plugins[name]
    return {"name": name, "removed": True}


@router.patch("/{name}/config", response_model=PluginInfo)
async def update_plugin_config(
    name: str,
    req: PluginConfigUpdate,
    user: dict[str, Any] = Depends(require_role("admin")),
) -> PluginInfo:
    plugin = _installed_plugins.get(name)
    if plugin is None:
        raise NotFoundError(f"Plugin '{name}' not found")
    plugin["config"].update(req.config)
    return PluginInfo(**plugin)


@router.post("/{name}/toggle", response_model=PluginInfo)
async def toggle_plugin(
    name: str,
    enable: bool = True,
    user: dict[str, Any] = Depends(require_role("admin")),
) -> PluginInfo:
    plugin = _installed_plugins.get(name)
    if plugin is None:
        raise NotFoundError(f"Plugin '{name}' not found")
    plugin["enabled"] = enable
    plugin["status"] = PluginStatusEnum.active if enable else PluginStatusEnum.inactive
    return PluginInfo(**plugin)
