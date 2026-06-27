import json
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Optional


@dataclass
class SerializedCheckpoint:
    id: str
    model_id: str
    version: int
    path: str
    metrics: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""


@dataclass
class SerializedModel:
    id: str
    name: str
    source: str
    architecture: str
    quantization: str
    status: str
    components: list[str] = field(default_factory=list)
    checkpoints: list[SerializedCheckpoint] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""


class ModelSerializer:
    @staticmethod
    def model_to_dict(model: dict[str, Any]) -> dict[str, Any]:
        result = dict(model)
        for key in ("components", "metadata"):
            if key in result and isinstance(result[key], str):
                try:
                    result[key] = json.loads(result[key])
                except (json.JSONDecodeError, TypeError):
                    pass
        if "checkpoints" in result:
            result["checkpoints"] = [
                ModelSerializer._checkpoint_to_dict(cp) for cp in result["checkpoints"]
            ]
        return result

    @staticmethod
    def _checkpoint_to_dict(cp: dict[str, Any]) -> dict[str, Any]:
        result = dict(cp)
        if "metrics" in result and isinstance(result["metrics"], str):
            try:
                result["metrics"] = json.loads(result["metrics"])
            except (json.JSONDecodeError, TypeError):
                pass
        return result

    @staticmethod
    def serialize_json(model: dict[str, Any], indent: int = 2) -> str:
        data = ModelSerializer.model_to_dict(model)
        return json.dumps(data, indent=indent, default=str)

    @staticmethod
    def deserialize_json(content: str) -> dict[str, Any]:
        data = json.loads(content)
        if "checkpoints" in data:
            for cp in data["checkpoints"]:
                if "created_at" not in cp:
                    cp["created_at"] = datetime.utcnow().isoformat()
        return data

    @staticmethod
    def serialize_compact(model: dict[str, Any]) -> str:
        data = ModelSerializer.model_to_dict(model)
        return json.dumps(data, separators=(",", ":"), default=str)

    @staticmethod
    def to_dataclass(model_dict: dict[str, Any]) -> SerializedModel:
        cp_list = []
        for cp in model_dict.get("checkpoints", []):
            cp_list.append(
                SerializedCheckpoint(
                    id=cp.get("id", ""),
                    model_id=cp.get("model_id", model_dict.get("id", "")),
                    version=cp.get("version", 1),
                    path=cp.get("path", ""),
                    metrics=cp.get("metrics", {}),
                    created_at=cp.get("created_at", ""),
                )
            )
        tags = model_dict.get("tags", [])
        if isinstance(tags, str):
            tags = json.loads(tags) if tags else []
        return SerializedModel(
            id=model_dict.get("id", ""),
            name=model_dict.get("name", ""),
            source=model_dict.get("source", ""),
            architecture=model_dict.get("architecture", ""),
            quantization=model_dict.get("quantization", "fp16"),
            status=model_dict.get("status", "pending"),
            components=model_dict.get("components", []),
            checkpoints=cp_list,
            tags=tags,
            metadata=model_dict.get("metadata", {}),
            created_at=model_dict.get("created_at", ""),
            updated_at=model_dict.get("updated_at", ""),
        )

    @staticmethod
    def from_dataclass(model: SerializedModel) -> dict[str, Any]:
        return {
            "id": model.id,
            "name": model.name,
            "source": model.source,
            "architecture": model.architecture,
            "quantization": model.quantization,
            "status": model.status,
            "components": model.components,
            "checkpoints": [asdict(cp) for cp in model.checkpoints],
            "tags": model.tags,
            "metadata": model.metadata,
            "created_at": model.created_at,
            "updated_at": model.updated_at,
        }

    @staticmethod
    def validate_model_dict(data: dict[str, Any]) -> list[str]:
        errors: list[str] = []
        required = {"name", "source", "architecture"}
        for field in required:
            if field not in data or not data[field]:
                errors.append(f"Missing required field: {field}")
        valid_statuses = {"pending", "loading", "ready", "error", "unloaded"}
        if "status" in data and data["status"] not in valid_statuses:
            errors.append(f"Invalid status: {data['status']}")
        if "quantization" in data and data["quantization"] not in ("8-bit", "4-bit", "fp16", "bf16"):
            errors.append(f"Invalid quantization: {data.get('quantization')}")
        return errors

    @staticmethod
    def merge_configs(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
        result = dict(base)
        for key, value in override.items():
            if key == "metadata" and isinstance(value, dict) and isinstance(result.get("metadata"), dict):
                result["metadata"] = {**result["metadata"], **value}
            elif key == "components" and isinstance(value, list):
                existing = set(result.get("components", []))
                result["components"] = list(existing | set(value))
            else:
                result[key] = value
        return result
