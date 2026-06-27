import hashlib
import io
import logging
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import BinaryIO, Optional, Union
from uuid import uuid4

logger = logging.getLogger(__name__)


class FileIntegrityError(Exception):
    pass


class FileMetadata:
    def __init__(
        self,
        file_id: str,
        filename: str,
        size_bytes: int,
        content_type: str,
        checksum_sha256: str,
        storage_path: str,
        created_at: float,
    ) -> None:
        self.file_id = file_id
        self.filename = filename
        self.size_bytes = size_bytes
        self.content_type = content_type
        self.checksum_sha256 = checksum_sha256
        self.storage_path = storage_path
        self.created_at = created_at

    def to_dict(self) -> dict:
        return {
            "file_id": self.file_id,
            "filename": self.filename,
            "size_bytes": self.size_bytes,
            "content_type": self.content_type,
            "checksum_sha256": self.checksum_sha256,
            "created_at": self.created_at,
        }


class FileStore:
    CHUNK_SIZE = 8 * 1024 * 1024

    def __init__(self, storage_path: Optional[str] = None) -> None:
        self._base_path = Path(storage_path or tempfile.mkdtemp(prefix="file_store_"))
        self._base_path.mkdir(parents=True, exist_ok=True)
        self._metadata: dict[str, FileMetadata] = {}
        self._lock = threading.Lock()

    @property
    def base_path(self) -> Path:
        return self._base_path

    def store(
        self,
        data: Union[bytes, BinaryIO],
        filename: str,
        content_type: str = "application/octet-stream",
    ) -> FileMetadata:
        file_id = str(uuid4())
        storage_name = f"{file_id}_{filename}"
        storage_path = self._base_path / storage_name
        sha256 = hashlib.sha256()
        if isinstance(data, bytes):
            sha256.update(data)
            storage_path.write_bytes(data)
            size = len(data)
        else:
            size = 0
            with open(storage_path, "wb") as f:
                chunk = data.read(self.CHUNK_SIZE)
                while chunk:
                    f.write(chunk)
                    sha256.update(chunk)
                    size += len(chunk)
                    chunk = data.read(self.CHUNK_SIZE)
        checksum = sha256.hexdigest()
        meta = FileMetadata(
            file_id=file_id,
            filename=filename,
            size_bytes=size,
            content_type=content_type,
            checksum_sha256=checksum,
            storage_path=str(storage_path),
            created_at=time.time(),
        )
        with self._lock:
            self._metadata[file_id] = meta
        logger.info("Stored file %s (%s, %d bytes)", file_id, filename, size)
        return meta

    def retrieve(self, file_id: str) -> Optional[bytes]:
        meta = self.get_metadata(file_id)
        if meta is None:
            return None
        path = Path(meta.storage_path)
        if not path.exists():
            return None
        return path.read_bytes()

    def retrieve_stream(self, file_id: str, chunk_size: int = 8192) -> Optional[BinaryIO]:
        meta = self.get_metadata(file_id)
        if meta is None:
            return None
        path = Path(meta.storage_path)
        if not path.exists():
            return None
        return open(path, "rb")

    def get_metadata(self, file_id: str) -> Optional[FileMetadata]:
        with self._lock:
            return self._metadata.get(file_id)

    def delete(self, file_id: str) -> bool:
        with self._lock:
            meta = self._metadata.pop(file_id, None)
        if meta is None:
            return False
        path = Path(meta.storage_path)
        if path.exists():
            path.unlink()
        logger.info("Deleted file %s", file_id)
        return True

    def verify_checksum(self, file_id: str) -> bool:
        meta = self.get_metadata(file_id)
        if meta is None:
            return False
        path = Path(meta.storage_path)
        if not path.exists():
            return False
        sha256 = hashlib.sha256()
        with open(path, "rb") as f:
            chunk = f.read(self.CHUNK_SIZE)
            while chunk:
                sha256.update(chunk)
                chunk = f.read(self.CHUNK_SIZE)
        return sha256.hexdigest() == meta.checksum_sha256

    def list_files(self) -> list[FileMetadata]:
        with self._lock:
            return list(self._metadata.values())

    def get_size(self, file_id: str) -> Optional[int]:
        meta = self.get_metadata(file_id)
        if meta is None:
            return None
        return meta.size_bytes

    def store_chunked(self, file_id: str, data: bytes, chunk_index: int, total_chunks: int) -> bool:
        chunk_dir = self._base_path / f"{file_id}_chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        chunk_path = chunk_dir / f"{chunk_index:06d}"
        chunk_path.write_bytes(data)
        if chunk_index == total_chunks - 1:
            self._assemble_chunks(file_id, chunk_dir, total_chunks)
            return True
        return False

    def _assemble_chunks(self, file_id: str, chunk_dir: Path, total_chunks: int) -> None:
        storage_name = f"{file_id}_chunked_assembly"
        storage_path = self._base_path / storage_name
        sha256 = hashlib.sha256()
        total_size = 0
        with open(storage_path, "wb") as out:
            for i in range(total_chunks):
                chunk_path = chunk_dir / f"{i:06d}"
                if chunk_path.exists():
                    data = chunk_path.read_bytes()
                    out.write(data)
                    sha256.update(data)
                    total_size += len(data)
                    chunk_path.unlink()
        import shutil
        shutil.rmtree(str(chunk_dir), ignore_errors=True)
        meta = FileMetadata(
            file_id=file_id,
            filename=storage_name,
            size_bytes=total_size,
            content_type="application/octet-stream",
            checksum_sha256=sha256.hexdigest(),
            storage_path=str(storage_path),
            created_at=time.time(),
        )
        with self._lock:
            self._metadata[file_id] = meta
