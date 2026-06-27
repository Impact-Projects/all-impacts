from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Union

from sdk.client import LMDDClient
from sdk.exceptions import LMDDModelLoadError
from sdk.types import (
    ComponentName,
    ModelArchitecture,
    ModelConfig,
    ModelInfo,
    ModelMetrics,
    ModelStatus,
    PaginatedResponse,
    Quantization,
)

logger = logging.getLogger(__name__)


class ModelsAPI:
    def __init__(self, client: LMDDClient) -> None:
        self._client = client

    def load(
        self,
        model_id: str,
        name: Optional[str] = None,
        architecture: Union[ModelArchitecture, str] = ModelArchitecture.LLAVA,
        quantization: Union[Quantization, str] = Quantization.INT8,
        components: Optional[Sequence[Union[ComponentName, str]]] = None,
        device_map: str = "auto",
        torch_dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.9,
        trust_remote_code: bool = False,
        revision: Optional[str] = None,
        cache_dir: Optional[str] = None,
        iris_checkpoint: Optional[str] = None,
        mad_gamma: float = 2.5,
        ara_threshold: float = 0.3,
        ara_amplification: float = 2.0,
        lime_balance_threshold: float = 0.3,
        lime_scale: float = 2.0,
        avcr_max_fold_interval: int = 200,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ModelInfo:
        if components is None:
            components = [c for c in ComponentName if c != ComponentName.IRIS]
        config = ModelConfig(
            model_id=model_id,
            name=name,
            architecture=ModelArchitecture(architecture) if isinstance(architecture, str) else architecture,
            quantization=Quantization(quantization) if isinstance(quantization, str) else quantization,
            components=[ComponentName(c) if isinstance(c, str) else c for c in components],
            device_map=device_map,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=trust_remote_code,
            revision=revision,
            cache_dir=cache_dir,
            iris_checkpoint=iris_checkpoint,
            mad_gamma=mad_gamma,
            ara_threshold=ara_threshold,
            ara_amplification=ara_amplification,
            lime_balance_threshold=lime_balance_threshold,
            lime_scale=lime_scale,
            avcr_max_fold_interval=avcr_max_fold_interval,
            metadata=metadata or {},
        )
        logger.info("Loading model: model_id=%s name=%s arch=%s quant=%s components=%s",
                     model_id, config.name, config.architecture.value,
                     config.quantization.value, [c.value for c in config.components])
        payload = _config_to_dict(config)
        response = self._client._post("/models", json_data=payload)
        data = response.data
        if not isinstance(data, dict):
            raise LMDDModelLoadError(model_id, "Invalid response from server")
        return _dict_to_model_info(data)

    def list(
        self,
        status: Optional[Union[ModelStatus, str]] = None,
        architecture: Optional[Union[ModelArchitecture, str]] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> PaginatedResponse[ModelInfo]:
        params: Dict[str, Any] = {"page": page, "page_size": page_size}
        if status is not None:
            params["status"] = status.value if isinstance(status, ModelStatus) else status
        if architecture is not None:
            params["architecture"] = architecture.value if isinstance(architecture, ModelArchitecture) else architecture
        response = self._client._get("/models", params=params)
        data = response.data
        if not isinstance(data, dict):
            return PaginatedResponse(items=[], total=0, page=page, page_size=page_size, pages=0)
        items = [_dict_to_model_info(m) for m in (data.get("items") or data.get("models") or []) if isinstance(m, dict)]
        total = int(data.get("total", len(items)))
        pages = max(1, (total + page_size - 1) // page_size)
        return PaginatedResponse(items=items, total=total, page=page, page_size=page_size, pages=pages)

    def get(self, name: str) -> ModelInfo:
        response = self._client._get(f"/models/{name}")
        data = response.data
        if not isinstance(data, dict):
            raise LMDDModelLoadError(name, "Invalid response from server")
        return _dict_to_model_info(data)

    def delete(self, name: str) -> bool:
        try:
            response = self._client._delete(f"/models/{name}")
            return response.status_code == 200
        except Exception as e:
            logger.error("Failed to delete model '%s': %s", name, e)
            return False

    def update(
        self,
        name: str,
        components: Optional[Sequence[Union[ComponentName, str]]] = None,
        device_map: Optional[str] = None,
        max_model_len: Optional[int] = None,
        gpu_memory_utilization: Optional[float] = None,
        mad_gamma: Optional[float] = None,
        ara_threshold: Optional[float] = None,
        ara_amplification: Optional[float] = None,
        lime_balance_threshold: Optional[float] = None,
        lime_scale: Optional[float] = None,
        avcr_max_fold_interval: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ModelInfo:
        payload: Dict[str, Any] = {}
        if components is not None:
            payload["components"] = [c.value if isinstance(c, ComponentName) else c for c in components]
        if device_map is not None:
            payload["device_map"] = device_map
        if max_model_len is not None:
            payload["max_model_len"] = max_model_len
        if gpu_memory_utilization is not None:
            payload["gpu_memory_utilization"] = gpu_memory_utilization
        if mad_gamma is not None:
            payload["mad_gamma"] = mad_gamma
        if ara_threshold is not None:
            payload["ara_threshold"] = ara_threshold
        if ara_amplification is not None:
            payload["ara_amplification"] = ara_amplification
        if lime_balance_threshold is not None:
            payload["lime_balance_threshold"] = lime_balance_threshold
        if lime_scale is not None:
            payload["lime_scale"] = lime_scale
        if avcr_max_fold_interval is not None:
            payload["avcr_max_fold_interval"] = avcr_max_fold_interval
        if metadata is not None:
            payload["metadata"] = metadata
        response = self._client._put(f"/models/{name}", json_data=payload)
        data = response.data
        if not isinstance(data, dict):
            raise LMDDModelLoadError(name, "Invalid update response")
        return _dict_to_model_info(data)

    def info(self, name: str) -> ModelInfo:
        return self.get(name)

    def exists(self, name: str) -> bool:
        try:
            self.get(name)
            return True
        except Exception:
            return False

    def unload(self, name: str) -> bool:
        return self.delete(name)

    def metrics(self, name: str) -> Optional[ModelMetrics]:
        try:
            info = self.get(name)
            meta = info.metadata or {}
            metrics_data = meta.get("benchmark_metrics") or meta.get("metrics") or {}
            if not metrics_data:
                return None
            return ModelMetrics(
                pope_random_f1=_safe_float(metrics_data.get("pope_random_f1") or metrics_data.get("pope", {}).get("random", {}).get("f1")),
                pope_popular_f1=_safe_float(metrics_data.get("pope_popular_f1") or metrics_data.get("pope", {}).get("popular", {}).get("f1")),
                pope_adversarial_f1=_safe_float(metrics_data.get("pope_adversarial_f1") or metrics_data.get("pope", {}).get("adversarial", {}).get("f1")),
                chair_i=_safe_float(metrics_data.get("chair_i") or metrics_data.get("chair", {}).get("CHAIR_I")),
                chair_s=_safe_float(metrics_data.get("chair_s") or metrics_data.get("chair", {}).get("CHAIR_S")),
                mme_existence=_safe_int(metrics_data.get("mme_existence") or metrics_data.get("mme", {}).get("existence")),
                mme_count=_safe_int(metrics_data.get("mme_count") or metrics_data.get("mme", {}).get("count")),
                mme_position=_safe_int(metrics_data.get("mme_position") or metrics_data.get("mme", {}).get("position")),
                mme_color=_safe_int(metrics_data.get("mme_color") or metrics_data.get("mme", {}).get("color")),
                mme_total=_safe_int(metrics_data.get("mme_total") or metrics_data.get("mme", {}).get("total")),
            )
        except Exception:
            return None


def _config_to_dict(config: ModelConfig) -> Dict[str, Any]:
    return {
        "model_id": config.model_id,
        "name": config.name,
        "architecture": config.architecture.value,
        "quantization": config.quantization.value,
        "components": [c.value for c in config.components],
        "device_map": config.device_map,
        "torch_dtype": config.torch_dtype,
        "attn_implementation": config.attn_implementation,
        "max_model_len": config.max_model_len,
        "gpu_memory_utilization": config.gpu_memory_utilization,
        "trust_remote_code": config.trust_remote_code,
        "revision": config.revision,
        "cache_dir": config.cache_dir,
        "iris_checkpoint": config.iris_checkpoint,
        "mad_gamma": config.mad_gamma,
        "ara_threshold": config.ara_threshold,
        "ara_amplification": config.ara_amplification,
        "lime_balance_threshold": config.lime_balance_threshold,
        "lime_scale": config.lime_scale,
        "avcr_max_fold_interval": config.avcr_max_fold_interval,
        "metadata": config.metadata,
    }


def _dict_to_model_info(data: Dict[str, Any]) -> ModelInfo:
    return ModelInfo(
        name=str(data.get("name", "")),
        model_id=str(data.get("model_id", "")),
        architecture=ModelArchitecture(data.get("architecture", "llava")),
        quantization=Quantization(data.get("quantization", "none")),
        status=ModelStatus(data.get("status", "unknown")),
        components=[ComponentName(c) for c in (data.get("components") or [])],
        created_at=_parse_iso(data.get("created_at")),
        device_map=str(data.get("device_map", "auto")),
        gpu_memory_usage_gb=_safe_float(data.get("gpu_memory_usage_gb")),
        iris_checkpoint=data.get("iris_checkpoint"),
        error_message=data.get("error_message"),
        metadata=dict(data.get("metadata") or {}),
    )


def _parse_iso(value: Any) -> datetime:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            pass
    return datetime.utcnow()


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def _safe_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (ValueError, TypeError):
        return None
