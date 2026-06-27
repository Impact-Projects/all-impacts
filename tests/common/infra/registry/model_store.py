import hashlib
import io
import logging
import os
import tempfile
from pathlib import Path
from typing import BinaryIO, Optional, Union

logger = logging.getLogger(__name__)


class ModelStoreError(Exception):
    pass


class ModelStore:
    def __init__(self, base_path: Optional[str] = None) -> None:
        self._base_path = Path(base_path or tempfile.mkdtemp(prefix="model_store_"))
        self._base_path.mkdir(parents=True, exist_ok=True)

    @property
    def base_path(self) -> Path:
        return self._base_path

    def store(self, model_id: str, filename: str, data: Union[bytes, BinaryIO]) -> Path:
        model_dir = self._ensure_model_dir(model_id)
        dest = model_dir / filename
        if isinstance(data, bytes):
            dest.write_bytes(data)
        else:
            with open(dest, "wb") as f:
                chunk = data.read(8192)
                while chunk:
                    f.write(chunk)
                    chunk = data.read(8192)
        logger.info("Stored %s/%s (%d bytes)", model_id, filename, dest.stat().st_size)
        return dest

    def retrieve(self, model_id: str, filename: str) -> Optional[Path]:
        model_dir = self._base_path / model_id
        candidate = model_dir / filename
        if candidate.exists() and candidate.is_file():
            return candidate
        return None

    def delete(self, model_id: str, filename: str) -> bool:
        path = self.retrieve(model_id, filename)
        if path is None:
            return False
        path.unlink()
        logger.info("Deleted %s/%s", model_id, filename)
        return True

    def delete_model(self, model_id: str) -> bool:
        model_dir = self._base_path / model_id
        if not model_dir.exists():
            return False
        import shutil
        shutil.rmtree(str(model_dir))
        logger.info("Deleted model directory %s", model_id)
        return True

    def list_files(self, model_id: str) -> list[str]:
        model_dir = self._base_path / model_id
        if not model_dir.exists():
            return []
        return [f.name for f in sorted(model_dir.iterdir()) if f.is_file()]

    def exists(self, model_id: str, filename: str) -> bool:
        return self.retrieve(model_id, filename) is not None

    def checksum(self, model_id: str, filename: str, algorithm: str = "sha256") -> Optional[str]:
        path = self.retrieve(model_id, filename)
        if path is None:
            return None
        h = hashlib.new(algorithm)
        with open(path, "rb") as f:
            chunk = f.read(65536)
            while chunk:
                h.update(chunk)
                chunk = f.read(65536)
        return h.hexdigest()

    def read_bytes(self, model_id: str, filename: str) -> Optional[bytes]:
        path = self.retrieve(model_id, filename)
        if path is None:
            return None
        return path.read_bytes()

    def read_stream(self, model_id: str, filename: str) -> Optional[BinaryIO]:
        path = self.retrieve(model_id, filename)
        if path is None:
            return None
        return open(path, "rb")

    def copy_from(self, model_id: str, source_path: Union[str, Path]) -> Optional[str]:
        src = Path(source_path)
        if not src.exists():
            return None
        filename = src.name
        with open(src, "rb") as f:
            self.store(model_id, filename, f.read())
        return filename

    def get_size(self, model_id: str, filename: str) -> Optional[int]:
        path = self.retrieve(model_id, filename)
        if path is None:
            return None
        return path.stat().st_size

    def get_total_size(self, model_id: str) -> int:
        model_dir = self._base_path / model_id
        if not model_dir.exists():
            return 0
        total = 0
        for f in model_dir.iterdir():
            if f.is_file():
                total += f.stat().st_size
        return total

    def _ensure_model_dir(self, model_id: str) -> Path:
        model_dir = self._base_path / model_id
        model_dir.mkdir(parents=True, exist_ok=True)
        return model_dir
