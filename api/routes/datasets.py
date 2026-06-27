from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, Depends

from api.deps import DatasetStore, get_dataset_store, get_optional_user, require_role
from api.middleware.error_handler import ConflictError, NotFoundError
from api.schemas.datasets import (
    DatasetInfo,
    DatasetListResponse,
    DatasetRegisterRequest,
    DatasetRemoveResponse,
    DatasetSourceEnum,
    DatasetTypeEnum,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/datasets", tags=["Datasets"])


@router.post("", response_model=DatasetInfo, status_code=201)
async def register_dataset(
    req: DatasetRegisterRequest,
    store: DatasetStore = Depends(get_dataset_store),
    user: dict[str, Any] = Depends(require_role("user")),
) -> DatasetInfo:
    if req.name in store:
        raise ConflictError(f"Dataset '{req.name}' is already registered")

    now = datetime.utcnow()
    info = DatasetInfo(
        name=req.name,
        dataset_type=req.dataset_type,
        source=req.source,
        source_path=req.source_path,
        description=req.description,
        split=req.split,
        num_samples=1000,
        num_images=950,
        size_bytes=512_000_000,
        registered_at=now,
        last_accessed=now,
        cache_enabled=req.cache_enabled,
    )
    store.register(req.name, info.model_dump())
    logger.info("Dataset '%s' registered (source: %s)", req.name, req.source_path)
    return info


@router.get("", response_model=DatasetListResponse)
async def list_datasets(
    store: DatasetStore = Depends(get_dataset_store),
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> DatasetListResponse:
    datasets = store.list_datasets()
    return DatasetListResponse(
        datasets=[DatasetInfo(**d) for d in datasets],
        total=len(datasets),
    )


@router.get("/{name}", response_model=DatasetInfo)
async def get_dataset(
    name: str,
    store: DatasetStore = Depends(get_dataset_store),
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> DatasetInfo:
    info = store.get(name)
    if info is None:
        raise NotFoundError(f"Dataset '{name}' not found")
    info["last_accessed"] = datetime.utcnow()
    return DatasetInfo(**info)


@router.delete("/{name}", response_model=DatasetRemoveResponse)
async def remove_dataset(
    name: str,
    store: DatasetStore = Depends(get_dataset_store),
    user: dict[str, Any] = Depends(require_role("admin")),
) -> DatasetRemoveResponse:
    removed = store.remove(name)
    if removed is None:
        raise NotFoundError(f"Dataset '{name}' not found")
    return DatasetRemoveResponse(name=name, removed=True, freed_bytes=removed.get("size_bytes", 0))
