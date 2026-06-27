from __future__ import annotations

import logging
import time
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any, Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from api.middleware.error_handler import AppException, AuthError

logger = logging.getLogger(__name__)

security_scheme = HTTPBearer(auto_error=False)


class ModelInstance:
    def __init__(
        self,
        name: str,
        model_id: str,
        architecture: str,
        quantization: str,
        components: list[str],
        device_map: str,
        iris_checkpoint: Optional[str] = None,
    ) -> None:
        self.name = name
        self.model_id = model_id
        self.architecture = architecture
        self.quantization = quantization
        self.components = components
        self.device_map = device_map
        self.iris_checkpoint = iris_checkpoint
        self.loaded_at = datetime.utcnow()
        self.active_requests: int = 0
        self.total_tokens_generated: int = 0
        self.num_parameters: Optional[int] = None
        self.memory_usage_mb: Optional[float] = None
        self._model_ref: Any = None
        self._processor_ref: Any = None
        self._mad_ref: Any = None
        self._ara_ref: Any = None
        self._lime_ref: Any = None
        self._avcr_ref: Any = None
        self._loading: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._model_ref is not None and not self._loading

    @property
    def uptime_seconds(self) -> float:
        return (datetime.utcnow() - self.loaded_at).total_seconds()

    def to_dict(self) -> dict[str, Any]:
        from api.schemas.models import ModelArchitectureEnum, QuantizationEnum, ComponentEnum
        return {
            "name": self.name,
            "model_id": self.model_id,
            "architecture": ModelArchitectureEnum(self.architecture),
            "quantization": QuantizationEnum(self.quantization),
            "components": [ComponentEnum(c) for c in self.components],
            "device_map": self.device_map,
            "loaded_at": self.loaded_at,
            "iris_checkpoint": self.iris_checkpoint,
            "num_parameters": self.num_parameters,
            "memory_usage_mb": self.memory_usage_mb,
            "is_loaded": self.is_loaded,
        }


class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, ModelInstance] = {}
        self._lock: bool = False

    def register(self, instance: ModelInstance) -> None:
        self._models[instance.name] = instance

    def get(self, name: str) -> Optional[ModelInstance]:
        return self._models.get(name)

    def remove(self, name: str) -> Optional[ModelInstance]:
        return self._models.pop(name, None)

    def list_models(self) -> list[ModelInstance]:
        return list(self._models.values())

    def get_loaded_count(self) -> int:
        return sum(1 for m in self._models.values() if m.is_loaded)

    def __contains__(self, name: str) -> bool:
        return name in self._models


_registry: Optional[ModelRegistry] = None


def get_registry() -> ModelRegistry:
    global _registry
    if _registry is None:
        _registry = ModelRegistry()
    return _registry


class AuthService:
    def __init__(self) -> None:
        self._api_keys: dict[str, dict[str, Any]] = {}
        self._users: dict[str, dict[str, Any]] = {}
        self._refresh_tokens: dict[str, str] = {}
        self._secret: str = "lmdd-dev-secret-do-not-use-in-prod"

    def verify_api_key(self, key: str) -> Optional[dict[str, Any]]:
        for uid, info in self._api_keys.items():
            if info.get("key") == key and info.get("is_active", True):
                return {"user_id": uid, "role": info.get("role", "user")}
        return None

    def create_api_key(self, user_id: str, name: str, role: str = "user", expires_in_days: Optional[int] = None) -> tuple[str, str]:
        import uuid
        key_id = uuid.uuid4().hex[:12]
        full_key = f"lmdd_{uuid.uuid4().hex}_{uuid.uuid4().hex[:16]}"
        expires_at = None
        if expires_in_days:
            expires_at = (datetime.utcnow() + timedelta(days=expires_in_days)).isoformat()
        self._api_keys[key_id] = {
            "id": key_id,
            "name": name,
            "key": full_key,
            "key_prefix": full_key[:12],
            "role": role,
            "user_id": user_id,
            "created_at": datetime.utcnow().isoformat(),
            "expires_at": expires_at,
            "last_used": None,
            "is_active": True,
        }
        return key_id, full_key

    def get_api_keys(self, user_id: str) -> list[dict[str, Any]]:
        return [v for v in self._api_keys.values() if v.get("user_id") == user_id]

    def revoke_api_key(self, key_id: str) -> bool:
        if key_id in self._api_keys:
            self._api_keys[key_id]["is_active"] = False
            return True
        return False

    def authenticate_user(self, username: str, password: str) -> Optional[dict[str, Any]]:
        user = self._users.get(username)
        if user and user.get("password") == password:
            return user
        return None

    def create_user(self, username: str, email: str, password: str, role: str = "user") -> dict[str, Any]:
        import uuid
        user_id = uuid.uuid4().hex[:12]
        user = {
            "id": user_id,
            "username": username,
            "email": email,
            "password": password,
            "role": role,
            "is_active": True,
            "created_at": datetime.utcnow().isoformat(),
            "last_login": None,
        }
        self._users[username] = user
        return user

    def get_user(self, username: str) -> Optional[dict[str, Any]]:
        return self._users.get(username)

    def list_users(self) -> list[dict[str, Any]]:
        return list(self._users.values())

    def update_user(self, username: str, updates: dict[str, Any]) -> Optional[dict[str, Any]]:
        user = self._users.get(username)
        if user is None:
            return None
        for k, v in updates.items():
            if v is not None:
                user[k] = v
        return user

    def generate_token(self, username: str, role: str = "user") -> str:
        import hashlib
        import json
        payload = {
            "sub": username,
            "role": role,
            "exp": int((datetime.utcnow() + timedelta(hours=1)).timestamp()),
        }
        header = {"alg": "HS256", "typ": "JWT"}
        header_b64 = _b64encode(json.dumps(header).encode())
        payload_b64 = _b64encode(json.dumps(payload).encode())
        signature = hashlib.sha256(f"{header_b64}.{payload_b64}.{self._secret}".encode()).hexdigest()
        return f"{header_b64}.{payload_b64}.{signature}"

    def verify_token(self, token: str) -> Optional[dict[str, Any]]:
        import hashlib
        import json
        parts = token.split(".")
        if len(parts) != 3:
            return None
        header_b64, payload_b64, signature = parts
        expected = hashlib.sha256(f"{header_b64}.{payload_b64}.{self._secret}".encode()).hexdigest()
        if signature != expected:
            return None
        try:
            payload = json.loads(_b64decode(payload_b64))
            if payload.get("exp", 0) < time.time():
                return None
            return payload
        except Exception:
            return None

    def generate_refresh_token(self, username: str) -> str:
        import uuid
        token = uuid.uuid4().hex
        self._refresh_tokens[token] = username
        return token

    def use_refresh_token(self, token: str) -> Optional[str]:
        username = self._refresh_tokens.pop(token, None)
        return username


def _b64encode(data: bytes) -> str:
    import base64
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _b64decode(data: str) -> bytes:
    import base64
    padded = data + "=" * (4 - len(data) % 4)
    return base64.urlsafe_b64decode(padded)


_auth_service: Optional[AuthService] = None


def get_auth_service() -> AuthService:
    global _auth_service
    if _auth_service is None:
        _auth_service = AuthService()
    return _auth_service


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_scheme),
    auth: AuthService = Depends(get_auth_service),
) -> dict[str, Any]:
    if credentials is None:
        raise AuthError("Missing authentication credentials")
    token = credentials.credentials
    payload = auth.verify_token(token)
    if payload is None:
        api_key_result = auth.verify_api_key(token)
        if api_key_result is None:
            raise AuthError("Invalid or expired token")
        return api_key_result
    return payload


async def get_optional_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_scheme),
    auth: AuthService = Depends(get_auth_service),
) -> Optional[dict[str, Any]]:
    if credentials is None:
        return None
    token = credentials.credentials
    payload = auth.verify_token(token)
    if payload is None:
        api_key_result = auth.verify_api_key(token)
        if api_key_result is None:
            return None
        return api_key_result
    return payload


def require_role(required_role: str):
    async def role_dependency(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
        role_hierarchy = {"admin": 3, "user": 2, "viewer": 1}
        if role_hierarchy.get(user.get("role", ""), 0) < role_hierarchy.get(required_role, 0):
            raise AppException(
                detail=f"Role '{required_role}' or higher required",
                status_code=403,
                error_code="insufficient_permissions",
            )
        return user
    return role_dependency


class InferenceMetricsTracker:
    def __init__(self) -> None:
        self._requests: list[float] = []
        self._tokens: list[int] = []
        self._latencies: list[float] = []
        self._errors: int = 0
        self._start_time: float = time.time()

    def record_request(self, tokens: int, latency_ms: float) -> None:
        self._requests.append(time.time())
        self._tokens.append(tokens)
        self._latencies.append(latency_ms)

    def record_error(self) -> None:
        self._errors += 1

    def get_metrics(self, model_name: str) -> dict[str, Any]:
        if not self._latencies:
            return {"total_requests": 0, "total_tokens": 0, "error_count": self._errors}
        sorted_lat = sorted(self._latencies)
        n = len(sorted_lat)
        total_tokens = sum(self._tokens)
        total_time = time.time() - self._start_time
        return {
            "model_name": model_name,
            "total_requests": n,
            "total_tokens": total_tokens,
            "avg_latency_ms": sum(sorted_lat) / n,
            "p50_latency_ms": sorted_lat[n // 2],
            "p95_latency_ms": sorted_lat[int(n * 0.95)],
            "p99_latency_ms": sorted_lat[int(n * 0.99)],
            "tokens_per_second": total_tokens / total_time if total_time > 0 else 0.0,
            "uptime_seconds": total_time,
            "error_count": self._errors,
        }


_metrics_tracker: Optional[InferenceMetricsTracker] = None


def get_metrics_tracker() -> InferenceMetricsTracker:
    global _metrics_tracker
    if _metrics_tracker is None:
        _metrics_tracker = InferenceMetricsTracker()
    return _metrics_tracker


class DatasetStore:
    def __init__(self) -> None:
        self._datasets: dict[str, dict[str, Any]] = {}

    def register(self, name: str, info: dict[str, Any]) -> None:
        self._datasets[name] = info

    def get(self, name: str) -> Optional[dict[str, Any]]:
        return self._datasets.get(name)

    def remove(self, name: str) -> Optional[dict[str, Any]]:
        return self._datasets.pop(name, None)

    def list_datasets(self) -> list[dict[str, Any]]:
        return list(self._datasets.values())

    def __contains__(self, name: str) -> bool:
        return name in self._datasets


_dataset_store: Optional[DatasetStore] = None


def get_dataset_store() -> DatasetStore:
    global _dataset_store
    if _dataset_store is None:
        _dataset_store = DatasetStore()
    return _dataset_store
