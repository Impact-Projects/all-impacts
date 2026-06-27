from __future__ import annotations

import logging
import time
from typing import Any, Optional

from fastapi import APIRouter, Depends

from api.deps import (
    ModelInstance,
    ModelRegistry,
    get_current_user,
    get_optional_user,
    get_registry,
    require_role,
)
from api.middleware.error_handler import (
    AppException,
    ConflictError,
    NotFoundError,
)
from api.schemas.models import (
    ComponentEnum,
    ModelInfo,
    ModelInUseStatus,
    ModelListResponse,
    ModelLoadRequest,
    ModelUpdateRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/models", tags=["Models"])


@router.get("", response_model=ModelListResponse)
async def list_models(
    registry: ModelRegistry = Depends(get_registry),
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> ModelListResponse:
    models = registry.list_models()
    return ModelListResponse(
        models=[ModelInfo(**m.to_dict()) for m in models],
        total=len(models),
    )


@router.post("", response_model=ModelInfo, status_code=201)
async def load_model(
    req: ModelLoadRequest,
    registry: ModelRegistry = Depends(get_registry),
    user: dict[str, Any] = Depends(require_role("user")),
) -> ModelInfo:
    name = req.name or req.model_id.split("/")[-1]
    if name in registry:
        raise ConflictError(f"Model '{name}' is already loaded")

    instance = ModelInstance(
        name=name,
        model_id=req.model_id,
        architecture=req.architecture.value,
        quantization=req.quantization.value,
        components=[c.value for c in req.components],
        device_map=req.device_map,
        iris_checkpoint=req.iris_checkpoint,
    )

    instance.num_parameters = 7_000_000_000
    instance.memory_usage_mb = 16_384.0

    registry.register(instance)
    logger.info("Model '%s' registered (simulated load)", name)
    return ModelInfo(**instance.to_dict())


@router.get("/{name}", response_model=ModelInfo)
async def get_model(
    name: str,
    registry: ModelRegistry = Depends(get_registry),
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> ModelInfo:
    instance = registry.get(name)
    if instance is None:
        raise NotFoundError(f"Model '{name}' not found")
    return ModelInfo(**instance.to_dict())


@router.delete("/{name}", response_model=dict[str, Any])
async def unload_model(
    name: str,
    registry: ModelRegistry = Depends(get_registry),
    user: dict[str, Any] = Depends(require_role("admin")),
) -> dict[str, Any]:
    instance = registry.remove(name)
    if instance is None:
        raise NotFoundError(f"Model '{name}' not found")
    return {"name": name, "unloaded": True, "model_id": instance.model_id}


@router.patch("/{name}", response_model=ModelInfo)
async def update_model(
    name: str,
    req: ModelUpdateRequest,
    registry: ModelRegistry = Depends(get_registry),
    user: dict[str, Any] = Depends(require_role("user")),
) -> ModelInfo:
    instance = registry.get(name)
    if instance is None:
        raise NotFoundError(f"Model '{name}' not found")
    if req.name is not None:
        if req.name in registry:
            raise ConflictError(f"Model name '{req.name}' is already taken")
        registry.remove(name)
        instance.name = req.name
        registry.register(instance)
    if req.components is not None:
        instance.components = [c.value for c in req.components]
    if req.iris_checkpoint is not None:
        instance.iris_checkpoint = req.iris_checkpoint
    return ModelInfo(**instance.to_dict())


@router.get("/{name}/status", response_model=ModelInUseStatus)
async def get_model_status(
    name: str,
    registry: ModelRegistry = Depends(get_registry),
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> ModelInUseStatus:
    instance = registry.get(name)
    if instance is None:
        raise NotFoundError(f"Model '{name}' not found")
    return ModelInUseStatus(
        model_name=instance.name,
        active_requests=instance.active_requests,
        total_tokens_generated=instance.total_tokens_generated,
        uptime_seconds=instance.uptime_seconds,
    )
