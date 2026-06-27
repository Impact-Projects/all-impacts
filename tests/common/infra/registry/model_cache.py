import logging
import os
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional, Protocol

logger = logging.getLogger(__name__)


class CacheEntry:
    def __init__(self, key: str, size_bytes: int, disk_path: Optional[str] = None) -> None:
        self.key = key
        self.size_bytes = size_bytes
        self.disk_path = disk_path
        self.access_count = 0
        self.created_at = time.time()
        self.last_accessed = time.time()

    def touch(self) -> None:
        self.access_count += 1
        self.last_accessed = time.time()


class LRUModelCache:
    def __init__(
        self,
        max_memory_mb: int = 512,
        max_disk_mb: int = 2048,
        cache_dir: Optional[str] = None,
    ) -> None:
        self._max_memory_bytes = max_memory_mb * 1024 * 1024
        self._max_disk_bytes = max_disk_mb * 1024 * 1024
        self._cache_dir = Path(cache_dir or tempfile.mkdtemp(prefix="model_cache_"))
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._memory: OrderedDict[str, CacheEntry] = OrderedDict()
        self._disk_entries: dict[str, CacheEntry] = {}
        self._memory_used = 0
        self._disk_used = 0
        self._lock = threading.RLock()

    @property
    def memory_used_bytes(self) -> int:
        return self._memory_used

    @property
    def disk_used_bytes(self) -> int:
        return self._disk_used

    @property
    def memory_count(self) -> int:
        return len(self._memory)

    @property
    def disk_count(self) -> int:
        return len(self._disk_entries)

    def get(self, key: str) -> Optional[bytes]:
        with self._lock:
            entry = self._memory.get(key)
            if entry is not None:
                self._memory.move_to_end(key)
                entry.touch()
                path = Path(entry.disk_path) if entry.disk_path else None
                if path and path.exists():
                    return path.read_bytes()
                return None
            entry = self._disk_entries.get(key)
            if entry is not None:
                entry.touch()
                path = Path(entry.disk_path) if entry.disk_path else None
                if path and path.exists():
                    data = path.read_bytes()
                    self._promote(key, data)
                    return data
            return None

    def put(self, key: str, data: bytes) -> None:
        with self._lock:
            if key in self._memory:
                self._memory.pop(key)
            entry = CacheEntry(key, len(data))
            if self._memory_used + len(data) <= self._max_memory_bytes:
                self._store_in_memory(key, data)
            else:
                self._evict_to_disk(key, data)

    def _store_in_memory(self, key: str, data: bytes) -> None:
        disk_path = str(self._cache_dir / key)
        Path(disk_path).write_bytes(data)
        entry = CacheEntry(key, len(data), disk_path=disk_path)
        self._memory[key] = entry
        self._memory_used += len(data)
        self._evict_if_needed()

    def _evict_to_disk(self, key: str, data: bytes) -> None:
        disk_path = str(self._cache_dir / key)
        Path(disk_path).write_bytes(data)
        entry = CacheEntry(key, len(data), disk_path=disk_path)
        self._disk_entries[key] = entry
        self._disk_used += len(data)
        self._evict_disk_if_needed()

    def _promote(self, key: str, data: bytes) -> None:
        if key in self._disk_entries:
            del self._disk_entries[key]
            self._disk_used -= len(data)
        self._store_in_memory(key, data)

    def _evict_if_needed(self) -> None:
        while self._memory_used > self._max_memory_bytes and self._memory:
            key, entry = self._memory.popitem(last=False)
            self._memory_used -= entry.size_bytes
            if entry.disk_path and Path(entry.disk_path).exists():
                os.unlink(entry.disk_path)
            logger.debug("Evicted from memory: %s", key)

    def _evict_disk_if_needed(self) -> None:
        while self._disk_used > self._max_disk_bytes and self._disk_entries:
            key = next(iter(self._disk_entries))
            entry = self._disk_entries.pop(key)
            self._disk_used -= entry.size_bytes
            if entry.disk_path and Path(entry.disk_path).exists():
                os.unlink(entry.disk_path)
            logger.debug("Evicted from disk: %s", key)

    def remove(self, key: str) -> bool:
        with self._lock:
            entry = self._memory.pop(key, None)
            if entry is not None:
                self._memory_used -= entry.size_bytes
                if entry.disk_path and Path(entry.disk_path).exists():
                    os.unlink(entry.disk_path)
                return True
            entry = self._disk_entries.pop(key, None)
            if entry is not None:
                self._disk_used -= entry.size_bytes
                if entry.disk_path and Path(entry.disk_path).exists():
                    os.unlink(entry.disk_path)
                return True
            return False

    def clear(self) -> None:
        with self._lock:
            for entry in list(self._memory.values()) + list(self._disk_entries.values()):
                if entry.disk_path and Path(entry.disk_path).exists():
                    os.unlink(entry.disk_path)
            self._memory.clear()
            self._disk_entries.clear()
            self._memory_used = 0
            self._disk_used = 0
            logger.info("Cache cleared")

    def contains(self, key: str) -> bool:
        return key in self._memory or key in self._disk_entries

    def stats(self) -> dict[str, Any]:
        return {
            "memory_used_mb": round(self._memory_used / (1024 * 1024), 2),
            "memory_max_mb": round(self._max_memory_bytes / (1024 * 1024), 2),
            "memory_count": len(self._memory),
            "disk_used_mb": round(self._disk_used / (1024 * 1024), 2),
            "disk_max_mb": round(self._max_disk_bytes / (1024 * 1024), 2),
            "disk_count": len(self._disk_entries),
            "cache_dir": str(self._cache_dir),
        }

    def close(self) -> None:
        self.clear()
        if self._cache_dir.exists():
            shutil.rmtree(str(self._cache_dir))
