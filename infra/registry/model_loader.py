import json
import logging
import os
import tempfile
from enum import Enum
from pathlib import Path
from typing import Any, Optional, Callable, Awaitable
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


class LoadSource(Enum):
    HUGGINGFACE = "huggingface"
    LOCAL_PATH = "local"
    S3 = "s3"
    URL = "url"


class ModelLoadError(Exception):
    pass


class ModelLoaderConfig:
    def __init__(
        self,
        hf_token: Optional[str] = None,
        cache_dir: Optional[str] = None,
        s3_endpoint: Optional[str] = None,
        s3_access_key: Optional[str] = None,
        s3_secret_key: Optional[str] = None,
        s3_bucket: Optional[str] = None,
        download_timeout: int = 300,
    ) -> None:
        self.hf_token = hf_token
        self.cache_dir = cache_dir or tempfile.mkdtemp(prefix="model_loader_")
        self.s3_endpoint = s3_endpoint
        self.s3_access_key = s3_access_key
        self.s3_secret_key = s3_secret_key
        self.s3_bucket = s3_bucket
        self.download_timeout = download_timeout


class S3Client:
    def __init__(self, config: ModelLoaderConfig) -> None:
        self._config = config
        self._client: Optional[Any] = None

    @property
    def client(self) -> Any:
        if self._client is None:
            import boto3
            kwargs: dict[str, Any] = {}
            if self._config.s3_endpoint:
                kwargs["endpoint_url"] = self._config.s3_endpoint
            if self._config.s3_access_key and self._config.s3_secret_key:
                kwargs["aws_access_key_id"] = self._config.s3_access_key
                kwargs["aws_secret_access_key"] = self._config.s3_secret_key
            self._client = boto3.client("s3", **kwargs)
        return self._client

    def download(self, key: str, dest: Path) -> Path:
        bucket = self._config.s3_bucket
        if not bucket:
            raise ModelLoadError("S3 bucket not configured")
        self.client.download_file(bucket, key, str(dest))
        return dest

    def upload(self, local_path: Path, key: str) -> None:
        bucket = self._config.s3_bucket
        if not bucket:
            raise ModelLoadError("S3 bucket not configured")
        self.client.upload_file(str(local_path), bucket, key)

    def list_keys(self, prefix: str) -> list[str]:
        bucket = self._config.s3_bucket
        if not bucket:
            raise ModelLoadError("S3 bucket not configured")
        response = self.client.list_objects_v2(Bucket=bucket, Prefix=prefix)
        contents = response.get("Contents", [])
        return [obj["Key"] for obj in contents]


class ModelLoader:
    def __init__(self, config: Optional[ModelLoaderConfig] = None) -> None:
        self._config = config or ModelLoaderConfig()
        self._s3_client: Optional[S3Client] = None
        self._load_hooks: list[Callable[[str, str], None]] = []
        self._error_hooks: list[Callable[[str, str, Exception], None]] = []

    @property
    def s3(self) -> S3Client:
        if self._s3_client is None:
            self._s3_client = S3Client(self._config)
        return self._s3_client

    def detect_source(self, source: str) -> LoadSource:
        if source.startswith("s3://"):
            return LoadSource.S3
        if source.startswith("http://") or source.startswith("https://"):
            if "huggingface.co" in source.lower():
                return LoadSource.HUGGINGFACE
            return LoadSource.URL
        p = Path(source)
        if p.exists():
            return LoadSource.LOCAL_PATH
        if "/" in source or "\\" in source:
            return LoadSource.LOCAL_PATH
        return LoadSource.HUGGINGFACE

    def resolve_source_path(self, source: str) -> str:
        source_type = self.detect_source(source)
        if source_type == LoadSource.HUGGINGFACE:
            if source.startswith("https://huggingface.co/"):
                return source.replace("https://huggingface.co/", "")
            return source
        return source

    def download_model(
        self, source: str, dest_dir: Optional[str] = None, hf_token: Optional[str] = None
    ) -> dict[str, Any]:
        source_type = self.detect_source(source)
        dest = Path(dest_dir or tempfile.mkdtemp(prefix="model_dl_"))
        dest.mkdir(parents=True, exist_ok=True)
        for hook in self._load_hooks:
            hook(source, str(dest))
        try:
            if source_type == LoadSource.HUGGINGFACE:
                return self._download_from_hf(source, dest, hf_token)
            elif source_type == LoadSource.S3:
                return self._download_from_s3(source, dest)
            elif source_type == LoadSource.URL:
                return self._download_from_url(source, dest)
            else:
                return self._download_from_local(source, dest)
        except Exception as e:
            for hook in self._error_hooks:
                hook(source, str(dest), e)
            raise ModelLoadError(f"Failed to download model from {source}: {e}") from e

    def _download_from_hf(self, source: str, dest: Path, hf_token: Optional[str] = None) -> dict[str, Any]:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            raise ModelLoadError("huggingface_hub is not installed")
        token = hf_token or self._config.hf_token
        kwargs: dict[str, Any] = {}
        if token:
            kwargs["token"] = token
        resolved = self.resolve_source_path(source)
        logger.info("Downloading from HF Hub: %s", resolved)
        local_dir = snapshot_download(
            repo_id=resolved,
            local_dir=str(dest),
            local_dir_use_symlinks=False,
            **kwargs,
        )
        return {"path": local_dir, "source_type": "huggingface", "source": resolved}

    def _download_from_s3(self, source: str, dest: Path) -> dict[str, Any]:
        parsed = urlparse(source)
        key = parsed.path.lstrip("/")
        logger.info("Downloading from S3: %s", source)
        self.s3.download(key, dest / os.path.basename(key))
        return {"path": str(dest), "source_type": "s3", "source": source}

    def _download_from_url(self, source: str, dest: Path) -> dict[str, Any]:
        import urllib.request
        logger.info("Downloading from URL: %s", source)
        filename = os.path.basename(urlparse(source).path) or "model_file"
        dest_file = dest / filename
        urllib.request.urlretrieve(source, str(dest_file))
        return {"path": str(dest), "source_type": "url", "source": source}

    def _download_from_local(self, source: str, dest: Path) -> dict[str, Any]:
        src_path = Path(source)
        if not src_path.exists():
            raise ModelLoadError(f"Local path does not exist: {source}")
        if src_path.is_file():
            import shutil
            shutil.copy2(str(src_path), str(dest / src_path.name))
        elif src_path.is_dir():
            import shutil
            shutil.copytree(str(src_path), str(dest / src_path.name), dirs_exist_ok=True)
        return {"path": str(dest), "source_type": "local", "source": source}

    def upload_to_s3(self, local_path: str, s3_key: str) -> None:
        self.s3.upload(Path(local_path), s3_key)
        logger.info("Uploaded %s to s3://%s/%s", local_path, self._config.s3_bucket, s3_key)

    def add_load_hook(self, hook: Callable[[str, str], None]) -> None:
        self._load_hooks.append(hook)

    def add_error_hook(self, hook: Callable[[str, str, Exception], None]) -> None:
        self._error_hooks.append(hook)
