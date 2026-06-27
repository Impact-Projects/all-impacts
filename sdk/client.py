from __future__ import annotations

import asyncio
import json
import logging
import platform
import time
from contextlib import contextmanager
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional, Tuple, Type, Union

import httpx

from sdk.config import LMDDConfig, load_config
from sdk.exceptions import (
    LMDDAuthenticationError,
    LMDDConfigurationError,
    LMDDConnectionError,
    LMDDError,
    LMDDNotFoundError,
    LMDDPermissionError,
    LMDDRateLimitError,
    LMDDServerError,
    LMDDTimeoutError,
    LMDDValidationError,
)
from sdk.types import HealthInfo

logger = logging.getLogger(__name__)

USER_AGENT = f"lmdd-sdk/0.1.0 python/{'.'.join(platform.python_version_tuple())}"

_STATUS_CODE_ERROR_MAP: Dict[int, Type[LMDDError]] = {
    400: LMDDError,
    401: LMDDAuthenticationError,
    403: LMDDPermissionError,
    404: LMDDNotFoundError,
    422: LMDDValidationError,
    429: LMDDRateLimitError,
    500: LMDDServerError,
    502: LMDDServerError,
    503: LMDDServerError,
    504: LMDDServerError,
}

_RETRYABLE_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "PUT", "DELETE"})


class LMDDResponse:
    def __init__(self, response: httpx.Response) -> None:
        self._response = response
        self.status_code: int = response.status_code
        self.headers: Dict[str, str] = dict(response.headers)
        self.url: str = str(response.url)
        self.elapsed: float = response.elapsed.total_seconds()
        self._data: Optional[Union[Dict[str, Any], List[Any]]] = None

    @property
    def data(self) -> Optional[Union[Dict[str, Any], List[Any]]]:
        if self._data is not None:
            return self._data
        content = self._response.content
        if not content:
            return None
        try:
            self._data = json.loads(content)
            return self._data
        except json.JSONDecodeError:
            return None

    @property
    def text(self) -> str:
        return self._response.text

    @property
    def content(self) -> bytes:
        return self._response.content

    @property
    def ok(self) -> bool:
        return self.status_code < 400

    def raise_for_status(self) -> None:
        if self.status_code < 400:
            return
        exc_cls = _STATUS_CODE_ERROR_MAP.get(self.status_code, LMDDServerError)
        message = self.text
        data = self.data
        detail: Optional[Dict[str, Any]] = None
        error_code = None
        if isinstance(data, dict):
            if "detail" in data:
                detail_val = data["detail"]
                message = detail_val if isinstance(detail_val, str) else json.dumps(detail_val)
            if "message" in data:
                message = str(data["message"])
            error_code = data.get("code")
            error_data = data.get("data") or data.get("errors")
            if isinstance(error_data, dict):
                detail = error_data
        if self.status_code == 404 and exc_cls is LMDDNotFoundError:
            resource_type = detail.get("resource_type", "resource") if detail else "resource"
            resource_id = detail.get("resource_id", self.url) if detail else self.url
            raise LMDDNotFoundError(resource_type, resource_id)
        if self.status_code == 429:
            retry_after = None
            if "Retry-After" in self.headers:
                try:
                    retry_after = int(self.headers["Retry-After"])
                except (ValueError, TypeError):
                    pass
            raise LMDDRateLimitError(message, retry_after=retry_after)
        raise exc_cls(message)


class LMDDClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        base_url: Optional[str] = None,
        config: Optional[LMDDConfig] = None,
        config_path: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        max_workers: Optional[int] = None,
        verify_ssl: Optional[bool] = None,
        log_level: Optional[str] = None,
        **kwargs: Any,
    ) -> None:
        if config is None:
            config = load_config(
                config_path=config_path,
                api_key=api_key,
                host=host,
                port=port,
                base_url=base_url,
            )
        if api_key is not None:
            config.api_key = api_key
        if timeout is not None:
            config.timeout.read = timeout
            config.timeout.connect = max(timeout * 0.2, 5.0)
        if max_retries is not None:
            config.retry.max_retries = max_retries
        if max_workers is not None:
            config.max_workers = max_workers
        if verify_ssl is not None:
            config.verify_ssl = verify_ssl
        if log_level is not None:
            config.log_level = log_level
        if not config.api_key:
            config.api_key = self._find_api_key()
        if not config.api_key:
            raise LMDDConfigurationError(
                "api_key is required. Set LMDD_API_KEY environment variable, "
                "pass api_key parameter, or create a config file."
            )
        config.validate()
        self._config = config
        self._client = self._build_client()
        self._connected: bool = False
        self._request_count: int = 0
        self._error_count: int = 0
        self._models: Optional["ModelsAPI"] = None
        self._inference: Optional["InferenceAPI"] = None
        self._training: Optional["TrainingAPI"] = None
        self._benchmarks: Optional["BenchmarksAPI"] = None
        self._datasets: Optional["DatasetsAPI"] = None
        self._jobs: Optional["JobsAPI"] = None
        self._plugins: Optional["PluginsAPI"] = None
        if config.connect_on_init:
            try:
                self.health()
                self._connected = True
            except Exception:
                logger.warning("Could not connect to LMDD server at %s", config.base_url)

    def _find_api_key(self) -> Optional[str]:
        import os
        key = os.environ.get("LMDD_API_KEY")
        if key:
            return key
        api_key_file = os.environ.get("LMDD_API_KEY_FILE")
        if api_key_file:
            try:
                with open(api_key_file, "r") as f:
                    return f.read().strip()
            except (IOError, OSError):
                pass
        config_dir = Path.home() / ".lmdd"
        key_file = config_dir / "api_key"
        if key_file.exists():
            try:
                with open(key_file) as f:
                    return f.read().strip()
            except (IOError, OSError):
                pass
        return None

    def _build_client(self) -> httpx.Client:
        config = self._config
        headers: Dict[str, str] = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        headers.update(config.additional_headers)
        proxies: Optional[Dict[str, str]] = None
        if config.proxy.http or config.proxy.https or config.proxy.socks5:
            proxies = {}
            if config.proxy.http:
                proxies["http://"] = config.proxy.http
            if config.proxy.https:
                proxies["https://"] = config.proxy.https
            if config.proxy.socks5:
                proxies["all://"] = config.proxy.socks5
        return httpx.Client(
            base_url=config.base_url,
            headers=headers,
            verify=config.verify_ssl,
            timeout=httpx.Timeout(
                config.timeout.read,
                connect=config.timeout.connect,
                write=config.timeout.write,
                pool=config.timeout.pool,
            ),
            proxies=proxies,
            follow_redirects=True,
        )

    def _build_async_client(self) -> httpx.AsyncClient:
        config = self._config
        headers: Dict[str, str] = {
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        headers.update(config.additional_headers)
        proxies: Optional[Dict[str, str]] = None
        if config.proxy.http or config.proxy.https or config.proxy.socks5:
            proxies = {}
            if config.proxy.http:
                proxies["http://"] = config.proxy.http
            if config.proxy.https:
                proxies["https://"] = config.proxy.https
            if config.proxy.socks5:
                proxies["all://"] = config.proxy.socks5
        return httpx.AsyncClient(
            base_url=config.base_url,
            headers=headers,
            verify=config.verify_ssl,
            timeout=httpx.Timeout(
                config.timeout.read,
                connect=config.timeout.connect,
                write=config.timeout.write,
                pool=config.timeout.pool,
            ),
            proxies=proxies,
            follow_redirects=True,
        )

    @property
    def config(self) -> LMDDConfig:
        return self._config

    @property
    def api_url(self) -> str:
        return self._config.api_url

    @property
    def api_key(self) -> Optional[str]:
        return self._config.api_key

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def models(self) -> "ModelsAPI":
        if self._models is None:
            from sdk.models import ModelsAPI
            self._models = ModelsAPI(self)
        return self._models

    @property
    def inference(self) -> "InferenceAPI":
        if self._inference is None:
            from sdk.inference import InferenceAPI
            self._inference = InferenceAPI(self)
        return self._inference

    @property
    def training(self) -> "TrainingAPI":
        if self._training is None:
            from sdk.training import TrainingAPI
            self._training = TrainingAPI(self)
        return self._training

    @property
    def benchmarks(self) -> "BenchmarksAPI":
        if self._benchmarks is None:
            from sdk.benchmarks import BenchmarksAPI
            self._benchmarks = BenchmarksAPI(self)
        return self._benchmarks

    @property
    def datasets(self) -> "DatasetsAPI":
        if self._datasets is None:
            from sdk.datasets import DatasetsAPI
            self._datasets = DatasetsAPI(self)
        return self._datasets

    @property
    def jobs(self) -> "JobsAPI":
        if self._jobs is None:
            from sdk.jobs import JobsAPI
            self._jobs = JobsAPI(self)
        return self._jobs

    @property
    def plugins(self) -> "PluginsAPI":
        if self._plugins is None:
            from sdk.plugins import PluginsAPI
            self._plugins = PluginsAPI(self)
        return self._plugins

    def _can_retry_method(self, method: str) -> bool:
        return method.upper() in _RETRYABLE_METHODS

    def _request(
        self,
        method: str,
        path: str,
        json_data: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
        files: Optional[Dict[str, Any]] = None,
        retries: Optional[int] = None,
    ) -> LMDDResponse:
        url = f"{self._config.api_url}{path}"
        retry_config = self._config.retry
        max_attempts = (retries if retries is not None else retry_config.max_retries) + 1
        method_upper = method.upper()
        can_retry = self._can_retry_method(method_upper) or method_upper == "POST"
        last_error: Optional[Exception] = None
        for attempt in range(max_attempts):
            try:
                self._request_count += 1
                response = self._client.request(
                    method=method_upper,
                    url=url,
                    json=json_data,
                    params=params,
                    files=files,
                )
                result = LMDDResponse(response)
                is_retryable_status = response.status_code in retry_config.retry_on_status
                if is_retryable_status and can_retry and attempt < max_attempts - 1:
                    delay = min(
                        retry_config.base_delay * (retry_config.backoff_factor ** attempt),
                        retry_config.max_delay,
                    )
                    if response.status_code == 429:
                        retry_after = response.headers.get("Retry-After")
                        if retry_after:
                            try:
                                delay = float(retry_after)
                            except ValueError:
                                pass
                    logger.debug("Retry %d/%d after %0.1fs (status %d)", attempt + 1, max_attempts - 1, delay, response.status_code)
                    time.sleep(delay)
                    continue
                result.raise_for_status()
                return result
            except httpx.TimeoutException as e:
                self._error_count += 1
                last_error = LMDDTimeoutError(
                    f"Request timed out after {self._config.timeout.read}s: {e}",
                    timeout_seconds=self._config.timeout.read,
                    operation=f"{method} {path}",
                )
                if can_retry and attempt < max_attempts - 1:
                    delay = min(
                        retry_config.base_delay * (retry_config.backoff_factor ** attempt),
                        retry_config.max_delay,
                    )
                    time.sleep(delay)
                    continue
                raise last_error
            except httpx.ConnectError as e:
                self._error_count += 1
                last_error = LMDDConnectionError(
                    str(e), host=self._config.host, port=self._config.port, url=url,
                )
                if can_retry and attempt < max_attempts - 1:
                    delay = min(
                        retry_config.base_delay * (retry_config.backoff_factor ** attempt),
                        retry_config.max_delay,
                    )
                    time.sleep(delay)
                    continue
                raise last_error
            except httpx.HTTPStatusError as e:
                self._error_count += 1
                result = LMDDResponse(e.response)
                result.raise_for_status()
            except LMDDError:
                raise
            except Exception as e:
                self._error_count += 1
                last_error = LMDDError(f"Unexpected request error: {e}")
                if can_retry and attempt < max_attempts - 1:
                    time.sleep(retry_config.base_delay)
                    continue
                raise last_error
        if last_error:
            raise last_error
        raise LMDDError(f"Request to {method} {url} failed after {max_attempts} attempts")

    async def _request_async(
        self,
        method: str,
        path: str,
        json_data: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
        files: Optional[Dict[str, Any]] = None,
        retries: Optional[int] = None,
    ) -> LMDDResponse:
        url = f"{self._config.api_url}{path}"
        retry_config = self._config.retry
        max_attempts = (retries if retries is not None else retry_config.max_retries) + 1
        method_upper = method.upper()
        can_retry = self._can_retry_method(method_upper) or method_upper == "POST"
        async with self._build_async_client() as client:
            last_error: Optional[Exception] = None
            for attempt in range(max_attempts):
                try:
                    self._request_count += 1
                    response = await client.request(
                        method=method_upper,
                        url=url,
                        json=json_data,
                        params=params,
                        files=files,
                    )
                    result = LMDDResponse(response)
                    is_retryable_status = response.status_code in retry_config.retry_on_status
                    if is_retryable_status and can_retry and attempt < max_attempts - 1:
                        delay = min(
                            retry_config.base_delay * (retry_config.backoff_factor ** attempt),
                            retry_config.max_delay,
                        )
                        if response.status_code == 429:
                            retry_after = response.headers.get("Retry-After")
                            if retry_after:
                                try:
                                    delay = float(retry_after)
                                except ValueError:
                                    pass
                        await _async_sleep(delay)
                        continue
                    result.raise_for_status()
                    return result
                except httpx.TimeoutException as e:
                    self._error_count += 1
                    last_error = LMDDTimeoutError(
                        f"Async request timed out: {e}",
                        timeout_seconds=self._config.timeout.read,
                    )
                    if can_retry and attempt < max_attempts - 1:
                        delay = min(
                            retry_config.base_delay * (retry_config.backoff_factor ** attempt),
                            retry_config.max_delay,
                        )
                        await _async_sleep(delay)
                        continue
                    raise last_error
                except httpx.ConnectError as e:
                    self._error_count += 1
                    last_error = LMDDConnectionError(
                        str(e), host=self._config.host, port=self._config.port, url=url,
                    )
                    if can_retry and attempt < max_attempts - 1:
                        delay = min(
                            retry_config.base_delay * (retry_config.backoff_factor ** attempt),
                            retry_config.max_delay,
                        )
                        await _async_sleep(delay)
                        continue
                    raise last_error
                except httpx.HTTPStatusError as e:
                    self._error_count += 1
                    result = LMDDResponse(e.response)
                    result.raise_for_status()
                except LMDDError:
                    raise
                except Exception as e:
                    self._error_count += 1
                    last_error = LMDDError(f"Unexpected async error: {e}")
                    if can_retry and attempt < max_attempts - 1:
                        await _async_sleep(retry_config.base_delay)
                        continue
                    raise last_error
            if last_error:
                raise last_error
        raise LMDDError(f"Async request to {method} {url} failed after {max_attempts} attempts")

    def _request_stream(
        self,
        method: str,
        path: str,
        json_data: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Iterator[LMDDResponse]:
        url = f"{self._config.api_url}{path}"
        with self._client.stream(
            method=method.upper(),
            url=url,
            json=json_data,
            params=params,
        ) as response:
            if response.status_code >= 400:
                result = LMDDResponse(response)
                result.raise_for_status()
            for line in response.iter_lines():
                if line:
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith("data: "):
                        line = line[6:]
                    elif line.startswith(":"):
                        continue
                    yield LMDDResponse(httpx.Response(
                        status_code=200,
                        content=line.encode("utf-8"),
                        headers=dict(response.headers),
                    ))

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None, **kwargs: Any) -> LMDDResponse:
        return self._request("GET", path, params=params, **kwargs)

    def _post(self, path: str, json_data: Optional[Dict[str, Any]] = None, **kwargs: Any) -> LMDDResponse:
        return self._request("POST", path, json_data=json_data, **kwargs)

    def _put(self, path: str, json_data: Optional[Dict[str, Any]] = None, **kwargs: Any) -> LMDDResponse:
        return self._request("PUT", path, json_data=json_data, **kwargs)

    def _delete(self, path: str, **kwargs: Any) -> LMDDResponse:
        return self._request("DELETE", path, **kwargs)

    def _patch(self, path: str, json_data: Optional[Dict[str, Any]] = None, **kwargs: Any) -> LMDDResponse:
        return self._request("PATCH", path, json_data=json_data, **kwargs)

    async def _get_async(self, path: str, params: Optional[Dict[str, Any]] = None, **kwargs: Any) -> LMDDResponse:
        return await self._request_async("GET", path, params=params, **kwargs)

    async def _post_async(self, path: str, json_data: Optional[Dict[str, Any]] = None, **kwargs: Any) -> LMDDResponse:
        return await self._request_async("POST", path, json_data=json_data, **kwargs)

    async def _put_async(self, path: str, json_data: Optional[Dict[str, Any]] = None, **kwargs: Any) -> LMDDResponse:
        return await self._request_async("PUT", path, json_data=json_data, **kwargs)

    async def _delete_async(self, path: str, **kwargs: Any) -> LMDDResponse:
        return await self._request_async("DELETE", path, **kwargs)

    def health(self) -> HealthInfo:
        response = self._get("/health")
        data = response.data
        if not isinstance(data, dict):
            raise LMDDError("Invalid health response format")
        return HealthInfo(
            status=str(data.get("status", "unknown")),
            version=str(data.get("version", "unknown")),
            uptime_seconds=float(data.get("uptime_seconds", 0)),
            gpu_available=bool(data.get("gpu_available", False)),
            gpu_name=data.get("gpu_name"),
            gpu_memory_total_gb=_safe_float(data.get("gpu_memory_total_gb")),
            gpu_memory_used_gb=_safe_float(data.get("gpu_memory_used_gb")),
            loaded_models=int(data.get("loaded_models", 0)),
            active_jobs=int(data.get("active_jobs", 0)),
        )

    async def health_async(self) -> HealthInfo:
        response = await self._get_async("/health")
        data = response.data
        if not isinstance(data, dict):
            raise LMDDError("Invalid health response format")
        return HealthInfo(
            status=str(data.get("status", "unknown")),
            version=str(data.get("version", "unknown")),
            uptime_seconds=float(data.get("uptime_seconds", 0)),
            gpu_available=bool(data.get("gpu_available", False)),
            gpu_name=data.get("gpu_name"),
            gpu_memory_total_gb=_safe_float(data.get("gpu_memory_total_gb")),
            gpu_memory_used_gb=_safe_float(data.get("gpu_memory_used_gb")),
            loaded_models=int(data.get("loaded_models", 0)),
            active_jobs=int(data.get("active_jobs", 0)),
        )

    def stats(self) -> Dict[str, Any]:
        return {
            "request_count": self._request_count,
            "error_count": self._error_count,
            "error_rate": self._error_count / max(self._request_count, 1),
            "is_connected": self._connected,
            "base_url": self._config.base_url,
            "api_version": self._config.api_version,
        }

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass
        self._connected = False

    def __enter__(self) -> LMDDClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


async def _async_sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


from pathlib import Path
