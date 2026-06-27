from __future__ import annotations

import base64
import io
import json
import os
import time
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, TypeVar, Union

from sdk.types import ImageInput, ImageInputType

T = TypeVar("T")


MIME_MAP: Dict[str, str] = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
    ".tiff": "image/tiff",
    ".svg": "image/svg+xml",
}


def encode_image(image: ImageInput) -> Dict[str, Any]:
    if image.type == ImageInputType.URL:
        return {"type": "url", "url": str(image.data)}
    if image.type == ImageInputType.PATH:
        path = str(image.data)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Image file not found: {path}")
        with open(path, "rb") as f:
            data = f.read()
        ext = Path(path).suffix.lower()
        mime = MIME_MAP.get(ext, "image/png")
        b64 = base64.b64encode(data).decode("utf-8")
        return {"type": "base64", "data": f"data:{mime};base64,{b64}"}
    if image.type == ImageInputType.BASE64:
        data = str(image.data)
        if data.startswith("data:"):
            return {"type": "base64", "data": data}
        return {"type": "base64", "data": f"data:image/png;base64,{data}"}
    if image.type == ImageInputType.PIL:
        from PIL import Image
        pil_image = image.data
        if not isinstance(pil_image, Image.Image):
            raise TypeError(f"Expected PIL.Image, got {type(pil_image)}")
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return {"type": "base64", "data": f"data:image/png;base64,{b64}"}
    if image.type == ImageInputType.TENSOR:
        buf = io.BytesIO()
        import torch
        tensor = image.data
        if isinstance(tensor, torch.Tensor):
            torch.save(tensor.cpu(), buf)
        else:
            torch.save(torch.tensor(tensor), buf)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return {"type": "tensor", "data": b64}
    raise ValueError(f"Unsupported image input type: {image.type}")


def decode_base64_image(b64_str: str) -> bytes:
    if b64_str.startswith("data:"):
        b64_str = b64_str.split(",", 1)[1] if "," in b64_str else b64_str
    try:
        return base64.b64decode(b64_str)
    except Exception as e:
        raise ValueError(f"Invalid base64 image data: {e}")


def format_bytes(size_bytes: float) -> str:
    if size_bytes < 0:
        return "0 B"
    if size_bytes < 1024:
        return f"{size_bytes:.0f} B"
    if size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.1f} KB"
    if size_bytes < 1024 ** 3:
        return f"{size_bytes / 1024 ** 2:.1f} MB"
    if size_bytes < 1024 ** 4:
        return f"{size_bytes / 1024 ** 3:.2f} GB"
    return f"{size_bytes / 1024 ** 4:.2f} TB"


def format_duration(seconds: float) -> str:
    if seconds < 0:
        return "0s"
    if seconds < 0.001:
        return f"{seconds * 1_000_000:.0f}us"
    if seconds < 1.0:
        return f"{seconds * 1000:.0f}ms"
    if seconds < 60.0:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    if minutes < 60:
        return f"{minutes}m {secs:.0f}s"
    hours = minutes // 60
    minutes = minutes % 60
    return f"{hours}h {minutes}m {secs:.0f}s"


def format_percentage(value: float, decimals: int = 1) -> str:
    return f"{value * 100:.{decimals}f}%"


def chunk_list(items: Sequence[T], chunk_size: int) -> Iterator[List[T]]:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    for i in range(0, len(items), chunk_size):
        yield list(items[i:i + chunk_size])


def parse_timestamp(ts: Any) -> datetime:
    if isinstance(ts, datetime):
        return ts
    if not isinstance(ts, str):
        return datetime.now(timezone.utc)
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        pass
    try:
        import dateutil.parser
        return dateutil.parser.parse(ts)
    except ImportError:
        pass
    return datetime.now(timezone.utc)


def safe_get(data: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    current: Any = data
    for key in keys:
        if isinstance(current, dict):
            current = current.get(key)
            if current is None:
                return default
        else:
            return default
    return current if current is not None else default


def retry_on_failure(
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    backoff_factor: float = 2.0,
    retryable_exceptions: Optional[Tuple[type, ...]] = None,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    if retryable_exceptions is None:
        retryable_exceptions = (ConnectionError, TimeoutError, IOError, OSError)
    if max_retries < 0:
        max_retries = 0

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        def wrapper(*args: Any, **kwargs: Any) -> T:
            last_exc: Optional[Exception] = None
            delay = base_delay
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except retryable_exceptions as e:
                    last_exc = e
                    if attempt < max_retries:
                        time.sleep(delay)
                        delay = min(delay * backoff_factor, max_delay)
            if last_exc:
                raise last_exc
            raise RuntimeError("Retry decorator: no exception captured")
        return wrapper
    return decorator


def truncate_text(text: str, max_length: int = 100, ellipsis: str = "...") -> str:
    if not text:
        return ""
    if len(text) <= max_length:
        return text
    if max_length < len(ellipsis):
        return text[:max_length]
    return text[:max_length - len(ellipsis)] + ellipsis


def to_json_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return {k: to_json_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_dict(v) for v in obj]
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, datetime):
        return obj.isoformat()
    if hasattr(obj, "__dataclass_fields__"):
        result: Dict[str, Any] = {}
        for field_name in obj.__dataclass_fields__:
            value = getattr(obj, field_name)
            result[field_name] = to_json_dict(value)
        return result
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if hasattr(obj, "__dict__"):
        return {k: to_json_dict(v) for k, v in obj.__dict__.items() if not k.startswith("_")}
    return obj


def from_json_dict(data: Dict[str, Any], cls: type) -> Any:
    if not hasattr(cls, "__dataclass_fields__"):
        return data
    field_info: Dict[str, Any] = {}
    for name, field_def in cls.__dataclass_fields__.items():
        field_info[name] = field_def
    kwargs: Dict[str, Any] = {}
    for field_name, field_def in field_info.items():
        if field_name not in data:
            continue
        value = data[field_name]
        field_type = field_def.type
        origin = getattr(field_type, "__origin__", None)
        args = getattr(field_type, "__args__", ())
        if origin is list and args and isinstance(value, list):
            inner_type = args[0]
            if isinstance(inner_type, type) and hasattr(inner_type, "__dataclass_fields__"):
                kwargs[field_name] = [from_json_dict(item, inner_type) for item in value]
            else:
                kwargs[field_name] = value
        elif origin is dict and args and isinstance(value, dict):
            kwargs[field_name] = value
        elif field_type is datetime and isinstance(value, str):
            kwargs[field_name] = parse_timestamp(value)
        elif isinstance(field_type, type) and issubclass(field_type, Enum) and isinstance(value, str):
            kwargs[field_name] = field_type(value)
        elif isinstance(field_type, type) and hasattr(field_type, "__dataclass_fields__") and isinstance(value, dict):
            kwargs[field_name] = from_json_dict(value, field_type)
        else:
            kwargs[field_name] = value
    return cls(**kwargs)


def merge_dicts(base: Dict[str, Any], override: Dict[str, Any], deep: bool = True) -> Dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if deep and key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_dicts(result[key], value, deep=True)
        else:
            result[key] = value
    return result


def generate_batch_id() -> str:
    import uuid
    return str(uuid.uuid4())


def sanitize_filename(name: str) -> str:
    invalid_chars = '<>:"/\\|?*'
    result = "".join(c if c not in invalid_chars else "_" for c in name)
    result = result.strip(". ")
    return result or "unnamed"


def parse_http_headers(headers: Dict[str, str], prefix: str = "") -> Dict[str, str]:
    result: Dict[str, str] = {}
    for key, value in headers.items():
        if prefix and key.lower().startswith(prefix.lower()):
            result[key[len(prefix):]] = value
        elif not prefix:
            result[key] = value
    return result
