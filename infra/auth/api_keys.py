import hashlib
import logging
import secrets
import time
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)


class APIKeyError(Exception):
    pass


def generate_api_key(prefix: str = "lmd") -> tuple[str, str, str]:
    key_id = str(uuid4())
    random_part = secrets.token_hex(32)
    raw_key = f"{prefix}_{key_id}_{random_part}"
    key_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
    display_prefix = raw_key[:12]
    return raw_key, key_hash, key_id


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class APIKeyManager:
    def __init__(self) -> None:
        self._keys: dict[str, dict[str, Any]] = {}

    def create_key(
        self,
        user_id: str,
        name: str,
        prefix: str = "lmd",
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        raw_key, key_hash, key_id = generate_api_key(prefix)
        now = datetime.now(timezone.utc).isoformat()
        record: dict[str, Any] = {
            "key_id": key_id,
            "user_id": user_id,
            "name": name,
            "key_hash": key_hash,
            "key_prefix": raw_key[:12],
            "metadata": metadata or {},
            "is_active": True,
            "created_at": now,
            "last_used_at": None,
        }
        self._keys[key_id] = record
        logger.info("Created API key %s for user %s", key_id, user_id)
        return {"raw_key": raw_key, **record}

    def get_key(self, key_id: str) -> Optional[dict[str, Any]]:
        record = self._keys.get(key_id)
        if record is None:
            return None
        return dict(record)

    def list_keys(self, user_id: Optional[str] = None) -> list[dict[str, Any]]:
        if user_id:
            return [dict(v) for v in self._keys.values() if v["user_id"] == user_id]
        return [dict(v) for v in self._keys.values()]

    def revoke_key(self, key_id: str) -> bool:
        record = self._keys.get(key_id)
        if record is None:
            return False
        record["is_active"] = False
        logger.info("Revoked API key %s", key_id)
        return True

    def rotate_key(self, key_id: str, prefix: str = "lmd") -> Optional[dict[str, Any]]:
        record = self._keys.get(key_id)
        if record is None:
            return None
        result = self.create_key(record["user_id"], record["name"], prefix, record.get("metadata"))
        record["is_active"] = False
        return result

    def validate_key(self, raw_key: str) -> Optional[dict[str, Any]]:
        key_hash = hash_api_key(raw_key)
        for record in self._keys.values():
            if record["key_hash"] == key_hash:
                if not record["is_active"]:
                    raise APIKeyError("API key is revoked")
                record["last_used_at"] = datetime.now(timezone.utc).isoformat()
                return dict(record)
        raise APIKeyError("API key not found")

    def touch_key(self, key_id: str) -> None:
        record = self._keys.get(key_id)
        if record:
            record["last_used_at"] = datetime.now(timezone.utc).isoformat()
