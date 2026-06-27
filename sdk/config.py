from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from sdk.exceptions import LMDDConfigurationError


ENV_PREFIX = "LMDD_"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_BASE_URL = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"
DEFAULT_API_VERSION = "v1"
VALID_LOG_LEVELS = {"debug", "info", "warning", "error", "critical"}
SUPPORTED_CONFIG_FORMATS = {".yaml", ".yml", ".json"}


@dataclass
class ProxyConfig:
    http: Optional[str] = None
    https: Optional[str] = None
    no_proxy: Optional[str] = None
    socks5: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "http": self.http,
            "https": self.https,
            "no_proxy": self.no_proxy,
            "socks5": self.socks5,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ProxyConfig:
        return cls(
            http=data.get("http"),
            https=data.get("https"),
            no_proxy=data.get("no_proxy"),
            socks5=data.get("socks5"),
        )


@dataclass
class TimeoutConfig:
    connect: float = 10.0
    read: float = 60.0
    write: float = 60.0
    pool: float = 10.0

    @property
    def total(self) -> float:
        return self.connect + self.read + self.write

    def to_dict(self) -> Dict[str, Any]:
        return {
            "connect": self.connect,
            "read": self.read,
            "write": self.write,
            "pool": self.pool,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TimeoutConfig:
        return cls(
            connect=float(data.get("connect", 10.0)),
            read=float(data.get("read", 60.0)),
            write=float(data.get("write", 60.0)),
            pool=float(data.get("pool", 10.0)),
        )

    def __post_init__(self) -> None:
        if self.connect <= 0:
            self.connect = 10.0
        if self.read <= 0:
            self.read = 60.0
        if self.write <= 0:
            self.write = 60.0
        if self.pool <= 0:
            self.pool = 10.0


@dataclass
class RetryConfig:
    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 30.0
    backoff_factor: float = 2.0
    retry_on_status: List[int] = field(default_factory=lambda: [429, 500, 502, 503, 504])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_retries": self.max_retries,
            "base_delay": self.base_delay,
            "max_delay": self.max_delay,
            "backoff_factor": self.backoff_factor,
            "retry_on_status": list(self.retry_on_status),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RetryConfig:
        return cls(
            max_retries=int(data.get("max_retries", 3)),
            base_delay=float(data.get("base_delay", 1.0)),
            max_delay=float(data.get("max_delay", 30.0)),
            backoff_factor=float(data.get("backoff_factor", 2.0)),
            retry_on_status=list(data.get("retry_on_status", [429, 500, 502, 503, 504])),
        )

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            self.max_retries = 0
        if self.base_delay <= 0:
            self.base_delay = 1.0
        if self.max_delay < self.base_delay:
            self.max_delay = self.base_delay * 10
        if self.backoff_factor <= 1.0:
            self.backoff_factor = 2.0


@dataclass
class LMDDConfig:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    base_url: str = DEFAULT_BASE_URL
    api_key: Optional[str] = None
    api_version: str = DEFAULT_API_VERSION
    verify_ssl: bool = True
    timeout: TimeoutConfig = field(default_factory=TimeoutConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)
    proxy: ProxyConfig = field(default_factory=ProxyConfig)
    default_model: Optional[str] = None
    log_level: str = "info"
    max_workers: int = 4
    connect_on_init: bool = True
    additional_headers: Dict[str, str] = field(default_factory=dict)
    _loaded_from_env: bool = False

    @property
    def api_url(self) -> str:
        return f"{self.base_url}/api/{self.api_version}"

    @classmethod
    def from_env(cls, **overrides: Any) -> LMDDConfig:
        kwargs: Dict[str, Any] = cls._parse_env()
        kwargs.update(overrides)
        instance = cls(**kwargs)
        instance._loaded_from_env = True
        if not instance.base_url and instance.host:
            port_suffix = f":{instance.port}" if instance.port != 80 else ""
            instance.base_url = f"http://{instance.host}{port_suffix}"
        return instance

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LMDDConfig:
        kwargs: Dict[str, Any] = {}
        nested_handlers = {
            "timeout": (TimeoutConfig, "timeout"),
            "retry": (RetryConfig, "retry"),
            "proxy": (ProxyConfig, "proxy"),
        }
        for key, value in data.items():
            if key in nested_handlers and isinstance(value, dict):
                sub_cls, _ = nested_handlers[key]
                kwargs[key] = sub_cls.from_dict(value)
            elif key in nested_handlers and isinstance(value, sub_cls):
                kwargs[key] = value
            elif key == "additional_headers" and isinstance(value, dict):
                kwargs[key] = {str(k): str(v) for k, v in value.items()}
            elif key == "retry_on_status" and isinstance(value, list):
                kwargs.setdefault("retry", RetryConfig()).retry_on_status = [int(s) for s in value]
            else:
                kwargs[key] = value
        return cls(**kwargs)

    @classmethod
    def from_yaml(cls, path: str) -> LMDDConfig:
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML is required to load YAML config. Install with: pip install pyyaml")
        filepath = Path(path)
        if not filepath.exists():
            raise LMDDConfigurationError(f"Config file not found: {path}")
        with open(filepath, "r") as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise LMDDConfigurationError("Config file must contain a top-level mapping at the root")
        return cls.from_dict(data)

    @classmethod
    def from_json(cls, path: str) -> LMDDConfig:
        filepath = Path(path)
        if not filepath.exists():
            raise LMDDConfigurationError(f"Config file not found: {path}")
        with open(filepath, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as e:
                raise LMDDConfigurationError(f"Invalid JSON in config file: {e}")
        if not isinstance(data, dict):
            raise LMDDConfigurationError("Config file must contain a top-level mapping at the root")
        return cls.from_dict(data)

    @classmethod
    def from_toml(cls, path: str) -> LMDDConfig:
        try:
            import tomllib
        except ImportError:
            try:
                import tomli as tomllib
            except ImportError:
                raise ImportError("tomli/tomllib is required to load TOML config. Install with: pip install tomli")
        filepath = Path(path)
        if not filepath.exists():
            raise LMDDConfigurationError(f"Config file not found: {path}")
        with open(filepath, "rb") as f:
            data = tomllib.load(f)
        if not isinstance(data, dict):
            raise LMDDConfigurationError("Config file must contain a top-level table")
        return cls.from_dict(data)

    @classmethod
    def _parse_env(cls) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in os.environ.items():
            if not key.startswith(ENV_PREFIX):
                continue
            config_key = key[len(ENV_PREFIX):].lower()
            if not value or not value.strip():
                continue
            env_map = {
                "api_key": ("api_key", str),
                "host": ("host", str),
                "port": ("port", cls._parse_int),
                "base_url": ("base_url", str),
                "api_version": ("api_version", str),
                "verify_ssl": ("verify_ssl", cls._parse_bool),
                "default_model": ("default_model", str),
                "log_level": ("log_level", str),
                "max_workers": ("max_workers", cls._parse_int),
                "connect_timeout": ("timeout_connect", cls._parse_float),
                "read_timeout": ("timeout_read", cls._parse_float),
                "write_timeout": ("timeout_write", cls._parse_float),
                "max_retries": ("retry_max_retries", cls._parse_int),
                "base_delay": ("retry_base_delay", cls._parse_float),
                "proxy_http": ("proxy_http", str),
                "proxy_https": ("proxy_https", str),
                "proxy_no_proxy": ("proxy_no_proxy", str),
            }
            if config_key in env_map:
                target_key, parser = env_map[config_key]
                try:
                    result[target_key] = parser(value)
                except (ValueError, TypeError):
                    pass
                continue
            if config_key.startswith("header_"):
                header_name = config_key[7:].replace("_", "-")
                result.setdefault("additional_headers", {})[header_name] = value
        timeout_keys = [k for k in result if k.startswith("timeout_")]
        if timeout_keys:
            timeout_kwargs: Dict[str, Any] = {}
            for k in timeout_keys:
                sub_key = k.split("_", 1)[1]
                timeout_kwargs[sub_key] = result.pop(k)
            if timeout_kwargs:
                result["timeout"] = TimeoutConfig(**timeout_kwargs)
        retry_keys = [k for k in result if k.startswith("retry_")]
        if retry_keys:
            retry_kwargs: Dict[str, Any] = {}
            for k in retry_keys:
                sub_key = k.split("_", 1)[1]
                retry_kwargs[sub_key] = result.pop(k)
            if retry_kwargs:
                result["retry"] = RetryConfig(**retry_kwargs)
        proxy_keys = [k for k in result if k.startswith("proxy_")]
        if proxy_keys:
            proxy_kwargs: Dict[str, Any] = {}
            for k in proxy_keys:
                sub_key = k.split("_", 1)[1]
                proxy_kwargs[sub_key] = result.pop(k)
            if proxy_kwargs:
                result["proxy"] = ProxyConfig(**proxy_kwargs)
        return result

    @staticmethod
    def _parse_int(value: str) -> int:
        try:
            return int(value.strip())
        except (ValueError, TypeError):
            return 0

    @staticmethod
    def _parse_float(value: str) -> float:
        try:
            return float(value.strip())
        except (ValueError, TypeError):
            return 0.0

    @staticmethod
    def _parse_bool(value: str) -> bool:
        return value.strip().lower() in ("true", "1", "yes", "y", "on")

    def merge(self, other: Union[LMDDConfig, Dict[str, Any]]) -> LMDDConfig:
        if isinstance(other, dict):
            other = LMDDConfig.from_dict(other)
        merged = LMDDConfig(
            host=other.host if other.host != DEFAULT_HOST else self.host,
            port=other.port if other.port != DEFAULT_PORT else self.port,
            base_url=other.base_url if other.base_url != DEFAULT_BASE_URL else self.base_url,
            api_key=other.api_key if other.api_key is not None else self.api_key,
            api_version=other.api_version if other.api_version != DEFAULT_API_VERSION else self.api_version,
            verify_ssl=other.verify_ssl if other.verify_ssl != self.verify_ssl or other.verify_ssl else self.verify_ssl,
            default_model=other.default_model if other.default_model is not None else self.default_model,
            log_level=other.log_level if other.log_level != "info" else self.log_level,
            max_workers=other.max_workers if other.max_workers != 4 else self.max_workers,
            connect_on_init=other.connect_on_init if other.connect_on_init != self.connect_on_init or other.connect_on_init else self.connect_on_init,
            additional_headers={**self.additional_headers, **other.additional_headers},
        )
        merged.timeout = TimeoutConfig(
            connect=other.timeout.connect if other.timeout.connect != 10.0 else self.timeout.connect,
            read=other.timeout.read if other.timeout.read != 60.0 else self.timeout.read,
            write=other.timeout.write if other.timeout.write != 60.0 else self.timeout.write,
            pool=other.timeout.pool if other.timeout.pool != 10.0 else self.timeout.pool,
        )
        merged.retry = RetryConfig(
            max_retries=other.retry.max_retries if other.retry.max_retries != 3 else self.retry.max_retries,
            base_delay=other.retry.base_delay if other.retry.base_delay != 1.0 else self.retry.base_delay,
            max_delay=other.retry.max_delay if other.retry.max_delay != 30.0 else self.retry.max_delay,
            backoff_factor=other.retry.backoff_factor if other.retry.backoff_factor != 2.0 else self.retry.backoff_factor,
            retry_on_status=list(other.retry.retry_on_status if other.retry.retry_on_status != [429, 500, 502, 503, 504] else self.retry.retry_on_status),
        )
        merged.proxy = ProxyConfig(
            http=other.proxy.http if other.proxy.http else self.proxy.http,
            https=other.proxy.https if other.proxy.https else self.proxy.https,
            no_proxy=other.proxy.no_proxy if other.proxy.no_proxy else self.proxy.no_proxy,
            socks5=other.proxy.socks5 if other.proxy.socks5 else self.proxy.socks5,
        )
        merged._loaded_from_env = self._loaded_from_env or other._loaded_from_env
        return merged

    def to_dict(self) -> Dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "base_url": self.base_url,
            "api_key": self.api_key,
            "api_version": self.api_version,
            "verify_ssl": self.verify_ssl,
            "timeout": self.timeout.to_dict(),
            "retry": self.retry.to_dict(),
            "proxy": self.proxy.to_dict(),
            "default_model": self.default_model,
            "log_level": self.log_level,
            "max_workers": self.max_workers,
            "connect_on_init": self.connect_on_init,
            "additional_headers": dict(self.additional_headers),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def validate(self) -> None:
        if self.api_key is not None and not isinstance(self.api_key, str):
            raise LMDDConfigurationError("api_key must be a string or None")
        if self.api_key is not None and len(self.api_key.strip()) == 0:
            raise LMDDConfigurationError("api_key must not be empty")
        if not isinstance(self.port, int) or self.port < 1 or self.port > 65535:
            raise LMDDConfigurationError(f"Invalid port number: {self.port}. Must be between 1 and 65535.")
        if not self.base_url:
            raise LMDDConfigurationError("base_url must not be empty")
        if not self.base_url.startswith(("http://", "https://")):
            raise LMDDConfigurationError(f"base_url must start with http:// or https://, got: {self.base_url}")
        if self.base_url.endswith("/"):
            self.base_url = self.base_url.rstrip("/")
        if self.api_version and not self.api_version.startswith("v"):
            raise LMDDConfigurationError(f"api_version should start with 'v', got: {self.api_version}")
        if self.timeout.connect <= 0:
            raise LMDDConfigurationError("connect timeout must be positive")
        if self.timeout.read <= 0:
            raise LMDDConfigurationError("read timeout must be positive")
        if self.max_retries < 0:
            raise LMDDConfigurationError("max_retries must be >= 0")
        if self.log_level not in VALID_LOG_LEVELS:
            raise LMDDConfigurationError(f"Invalid log_level: '{self.log_level}'. Must be one of: {', '.join(sorted(VALID_LOG_LEVELS))}")
        if self.max_workers < 1:
            raise LMDDConfigurationError("max_workers must be >= 1")


def load_config(
    config_path: Optional[str] = None,
    api_key: Optional[str] = None,
    host: Optional[str] = None,
    port: Optional[int] = None,
    base_url: Optional[str] = None,
    api_version: Optional[str] = None,
    timeout: Optional[float] = None,
    max_retries: Optional[int] = None,
    log_level: Optional[str] = None,
    verify_ssl: Optional[bool] = None,
) -> LMDDConfig:
    config = LMDDConfig.from_env()
    if config_path:
        path = Path(config_path)
        if not path.exists():
            raise LMDDConfigurationError(f"Config file not found: {config_path}")
        ext = path.suffix.lower()
        if ext == ".yaml" or ext == ".yml":
            file_config = LMDDConfig.from_yaml(str(path))
        elif ext == ".json":
            file_config = LMDDConfig.from_json(str(path))
        elif ext == ".toml":
            file_config = LMDDConfig.from_toml(str(path))
        else:
            raise LMDDConfigurationError(f"Unsupported config file format: {ext}. Supported: {', '.join(SUPPORTED_CONFIG_FORMATS)}")
        config = config.merge(file_config)
    overrides: Dict[str, Any] = {}
    if api_key is not None:
        overrides["api_key"] = api_key
    if host is not None:
        overrides["host"] = host
    if port is not None:
        overrides["port"] = port
    if base_url is not None:
        overrides["base_url"] = base_url
    if api_version is not None:
        overrides["api_version"] = api_version
    if timeout is not None:
        overrides["timeout"] = TimeoutConfig(read=timeout, connect=max(timeout * 0.2, 5.0))
    if max_retries is not None:
        overrides.setdefault("retry", RetryConfig()).max_retries = max_retries
    if log_level is not None:
        overrides["log_level"] = log_level
    if verify_ssl is not None:
        overrides["verify_ssl"] = verify_ssl
    if overrides:
        config = config.merge(LMDDConfig.from_dict(overrides))
    config.validate()
    return config
