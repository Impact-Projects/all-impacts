from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Union

from sdk.client import LMDDClient
from sdk.exceptions import LMDDDatasetError
from sdk.types import DatasetConfig, DatasetInfo, PaginatedResponse
from sdk.utils import to_json_dict

logger = logging.getLogger(__name__)


class DatasetsAPI:
    def __init__(self, client: LMDDClient) -> None:
        self._client = client

    def register(
        self,
        source: str,
        name: str,
        split: str = "train",
        subset: Optional[str] = None,
        max_samples: Optional[int] = None,
        cache_dir: Optional[str] = None,
        description: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DatasetInfo:
        config = DatasetConfig(
            source=source,
            name=name,
            split=split,
            subset=subset,
            max_samples=max_samples,
            cache_dir=cache_dir,
            metadata=metadata or {},
        )
        logger.info("Registering dataset: source=%s name=%s split=%s max_samples=%s",
                     source, name, split, max_samples or "all")
        payload = _config_to_dict(config)
        if description:
            payload["description"] = description
        response = self._client._post("/datasets", json_data=payload)
        data = response.data
        if not isinstance(data, dict):
            raise LMDDDatasetError("Invalid dataset registration response", dataset_name=name)
        return _dict_to_dataset_info(data)

    def list(
        self,
        page: int = 1,
        page_size: int = 20,
    ) -> PaginatedResponse[DatasetInfo]:
        params: Dict[str, Any] = {"page": page, "page_size": page_size}
        response = self._client._get("/datasets", params=params)
        data = response.data
        if not isinstance(data, dict):
            return PaginatedResponse(items=[], total=0, page=page, page_size=page_size, pages=0)
        items = [_dict_to_dataset_info(d) for d in (data.get("items") or data.get("datasets") or []) if isinstance(d, dict)]
        total = int(data.get("total", len(items)))
        pages = max(1, (total + page_size - 1) // page_size)
        return PaginatedResponse(items=items, total=total, page=page, page_size=page_size, pages=pages)

    def get(self, name: str) -> DatasetInfo:
        response = self._client._get(f"/datasets/{name}")
        data = response.data
        if not isinstance(data, dict):
            raise LMDDDatasetError("Invalid dataset info response", dataset_name=name)
        return _dict_to_dataset_info(data)

    def delete(self, name: str) -> bool:
        response = self._client._delete(f"/datasets/{name}")
        return response.status_code == 200

    def list_subsets(self, name: str) -> List[str]:
        response = self._client._get(f"/datasets/{name}/subsets")
        data = response.data
        if isinstance(data, list):
            return [str(s) for s in data]
        if isinstance(data, dict):
            return [str(s) for s in (data.get("subsets") or data.get("items") or [])]
        return []

    def exists(self, name: str) -> bool:
        try:
            self.get(name)
            return True
        except Exception:
            return False

    def info(self, name: str) -> DatasetInfo:
        return self.get(name)

    def update_metadata(self, name: str, metadata: Dict[str, Any]) -> DatasetInfo:
        response = self._client._put(f"/datasets/{name}", json_data={"metadata": metadata})
        data = response.data
        if not isinstance(data, dict):
            raise LMDDDatasetError("Invalid dataset update response", dataset_name=name)
        return _dict_to_dataset_info(data)


def _config_to_dict(config: DatasetConfig) -> Dict[str, Any]:
    return {
        "source": config.source,
        "name": config.name,
        "split": config.split,
        "subset": config.subset,
        "max_samples": config.max_samples,
        "cache_dir": config.cache_dir,
        "metadata": config.metadata,
    }


def _dict_to_dataset_info(data: Dict[str, Any]) -> DatasetInfo:
    return DatasetInfo(
        name=str(data.get("name", "")),
        source=str(data.get("source", "")),
        num_samples=int(data.get("num_samples", 0)),
        size_bytes=int(data.get("size_bytes", 0)),
        created_at=_parse_iso(data.get("created_at")),
        subsets=[str(s) for s in (data.get("subsets") or [])],
        description=str(data.get("description", "")),
        metadata=dict(data.get("metadata") or {}),
    )


def _parse_iso(value: Any) -> datetime:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            pass
    return datetime.utcnow()
