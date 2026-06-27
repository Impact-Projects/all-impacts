from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

try:
    import tomllib
except ImportError:
    import tomli as tomllib  # type: ignore[no-redef]

from cli.output import CLIContext, print_error, print_info, print_warning

_CONFIG_DIR_ENV = "LMDD_CONFIG_DIR"
_CONFIG_FILE_ENV = "LMDD_CONFIG"
_DEFAULT_CONFIG_DIR = "~/.config/lmdd"
_DEFAULT_CONFIG_FILE = "config.toml"

DEFAULT_CONFIG: dict[str, Any] = {
    "core": {
        "default_model": "",
        "quantization": "8-bit",
        "device": "cuda:0",
        "no_color": False,
        "theme": "light",
    },
    "api": {
        "host": "0.0.0.0",
        "port": 8080,
        "workers": 4,
        "max_request_size": 10485760,
        "timeout_seconds": 300,
    },
    "training": {
        "default_epochs": 3,
        "default_lr": 5e-7,
        "default_lora_rank": 16,
        "default_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "warmup_ratio": 0.03,
        "save_every_n_steps": 500,
    },
    "benchmark": {
        "default_samples": 500,
        "save_results": True,
        "export_dir": "~/.config/lmdd/benchmarks",
    },
    "plugins": {
        "enabled": True,
        "allow_external": False,
        "sandbox": True,
    },
}

_env_cache: dict[str, str] = {}


def get_config_dir() -> Path:
    override = os.environ.get(_CONFIG_DIR_ENV)
    if override:
        return Path(override).expanduser().resolve()
    return Path(_DEFAULT_CONFIG_DIR).expanduser().resolve()


def get_config_path(config_arg: Optional[str] = None) -> Path:
    if config_arg:
        return Path(config_arg).expanduser().resolve()
    env_override = os.environ.get(_CONFIG_FILE_ENV)
    if env_override:
        return Path(env_override).expanduser().resolve()
    return get_config_dir() / _DEFAULT_CONFIG_FILE


def load_config(config_path: Optional[str] = None) -> dict[str, Any]:
    cfg_path = get_config_path(config_path)
    merged = dict(DEFAULT_CONFIG)
    if cfg_path.exists():
        try:
            raw = cfg_path.read_bytes()
            parsed = tomllib.loads(raw.decode("utf-8"))
            _deep_merge(merged, parsed)
        except (tomllib.TOMLDecodeError, OSError) as exc:
            import warnings
            warnings.warn(f"Failed to parse config at {cfg_path}: {exc}", stacklevel=2)
    env_overrides: dict[str, str] = {
        "core.default_model": os.environ.get("LMDD_MODEL", ""),
        "api.host": os.environ.get("LMDD_HOST", ""),
        "api.port": os.environ.get("LMDD_PORT", ""),
        "core.device": os.environ.get("LMDD_DEVICE", ""),
        "core.quantization": os.environ.get("LMDD_QUANT", ""),
    }
    for key, value in env_overrides.items():
        if value:
            parts = key.split(".")
            section = merged
            for part in parts[:-1]:
                section = section.setdefault(part, {})
            try:
                if parts[-1] == "port":
                    section[parts[-1]] = int(value)
                elif parts[-1] == "device":
                    section[parts[-1]] = validate_device(value)
                elif parts[-1] == "quantization":
                    section[parts[-1]] = value
                else:
                    section[parts[-1]] = value
            except (ValueError, TypeError):
                section[parts[-1]] = value
    return merged


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> None:
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def save_config(config: dict[str, Any], config_path: Optional[str] = None) -> None:
    cfg_path = get_config_path(config_path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for section, values in config.items():
        if not isinstance(values, dict):
            continue
        lines.append(f"[{section}]")
        for key, value in values.items():
            if isinstance(value, bool):
                lines.append(f"{key} = {'true' if value else 'false'}")
            elif isinstance(value, (int, float)):
                lines.append(f"{key} = {value}")
            elif isinstance(value, str):
                lines.append(f'{key} = "{value}"')
            else:
                lines.append(f"{key} = {json.dumps(value)}")
        lines.append("")
    cfg_path.write_text("\n".join(lines), encoding="utf-8")


def resolve_model_path(name_or_path: str) -> str:
    if "/" in name_or_path and not name_or_path.startswith("."):
        return name_or_path
    registry_dir = get_config_dir() / "models"
    if registry_dir.exists():
        for child in registry_dir.iterdir():
            if child.is_dir() and child.name == name_or_path:
                return str(child)
    path = Path(name_or_path)
    if path.exists():
        return str(path.resolve())
    return name_or_path


def validate_quantization(quant: str) -> str:
    lowered = quant.lower().replace(" ", "").replace("-", "").replace("_", "")
    mapping = {
        "4bit": "4-bit", "4": "4-bit", "4b": "4-bit",
        "8bit": "8-bit", "8": "8-bit", "8b": "8-bit",
        "fp16": "fp16", "float16": "fp16", "fp16bit": "fp16",
        "nf4": "nf4", "nf4bit": "nf4",
        "aqlm": "aqlm",
    }
    if lowered in mapping:
        return mapping[lowered]
    valid_str = ", ".join(sorted(set(mapping.values())))
    raise ValueError(f"Invalid quantization: '{quant}'. Valid: {valid_str}")


def validate_device(device: str) -> str:
    dev = device.split(":")[0].lower()
    valid_devices = {"cuda", "cpu", "mps"}
    if dev in valid_devices:
        if dev == "cuda" and ":" not in device:
            return "cuda:0"
        return device
    raise ValueError(f"Invalid device: '{device}'. Valid: cuda, cpu, mps")


def parse_components(components_str: str) -> list[str]:
    if not components_str or not components_str.strip():
        return []
    valid_components = {"mad", "ara", "lime", "iris", "avcr"}
    parts = [c.strip().lower() for c in components_str.split(",") if c.strip()]
    for part in parts:
        if part not in valid_components:
            valid = ", ".join(sorted(valid_components))
            raise ValueError(f"Unknown component: '{part}'. Valid: {valid}")
    return parts


def format_exit_code(code: int) -> int:
    mapping = {0: 0, 1: 1, 2: 2, 3: 3}
    return mapping.get(code, 1)


def env_var(name: str, default: str = "") -> str:
    if name not in _env_cache:
        _env_cache[name] = os.environ.get(name, default)
    return _env_cache[name]


def get_api_key() -> str:
    return env_var("LMDD_API_KEY", "")


def get_default_model() -> str:
    return env_var("LMDD_MODEL", "")


def sanitize_filename(name: str) -> str:
    sanitized = re.sub(r'[^\w\-_\. ]', '_', name)
    return sanitized.strip().rstrip(".") or "unnamed"


def parse_benchmark_list(benchmarks_str: str) -> list[str]:
    valid = {"pope", "chair", "mme", "custom", "all"}
    parts = [b.strip().lower() for b in benchmarks_str.split(",") if b.strip()]
    if "all" in parts:
        return ["pope", "chair", "mme", "custom"]
    for part in parts:
        if part not in valid:
            raise ValueError(f"Unknown benchmark: '{part}'. Valid: {', '.join(sorted(valid))}")
    return parts


def parse_training_strategy(strategy: str) -> str:
    lowered = strategy.lower().strip()
    valid = {"dpo": "dpo", "sft": "sft", "ppo": "ppo", "grpo": "grpo", "reinforce": "reinforce"}
    if lowered in valid:
        return valid[lowered]
    valid_str = ", ".join(sorted(set(valid.values())))
    raise ValueError(f"Invalid strategy: '{strategy}'. Valid: {valid_str}")


def parse_image_list(images: list[str]) -> list[str]:
    resolved: list[str] = []
    for img in images:
        path = Path(img)
        if path.exists():
            resolved.append(str(path.resolve()))
        elif "*" in img or "?" in img:
            matched = list(Path().glob(img))
            resolved.extend(str(m) for m in matched)
        else:
            resolved.append(img)
    return resolved


def validate_port(port: int) -> int:
    if not 1 <= port <= 65535:
        raise ValueError(f"Port must be between 1 and 65535, got {port}")
    return port


def validate_workers(workers: int) -> int:
    if not 1 <= workers <= 64:
        raise ValueError(f"Workers must be between 1 and 64, got {workers}")
    return workers


def validate_epochs(epochs: int) -> int:
    if not 1 <= epochs <= 1000:
        raise ValueError(f"Epochs must be between 1 and 1000, got {epochs}")
    return epochs


def validate_learning_rate(lr: float) -> float:
    if not 1e-10 <= lr <= 1.0:
        raise ValueError(f"Learning rate must be between 1e-10 and 1.0, got {lr}")
    return lr


def validate_lora_rank(rank: int) -> int:
    valid = {1, 2, 4, 8, 16, 32, 64, 128}
    if rank not in valid:
        valid_str = ", ".join(str(v) for v in sorted(valid))
        raise ValueError(f"LoRA rank must be one of: {valid_str}, got {rank}")
    return rank


def validate_max_tokens(tokens: int) -> int:
    if not 1 <= tokens <= 131072:
        raise ValueError(f"Max tokens must be between 1 and 131072, got {tokens}")
    return tokens


def validate_samples(samples: int) -> int:
    if not 1 <= samples <= 100000:
        raise ValueError(f"Samples must be between 1 and 100000, got {samples}")
    return samples


def validate_seed(seed: int) -> int:
    if not 0 <= seed <= (2**31 - 1):
        raise ValueError(f"Seed must be between 0 and 2^31 - 1, got {seed}")
    return seed


def check_for_updates(ctx: CLIContext) -> None:
    if ctx.verbose:
        print_info(ctx, "LMDD CLI v1.0.0")


def get_global_config_value(config: dict[str, Any], key_path: str, default: Any = None) -> Any:
    parts = key_path.split(".")
    value: Any = config
    for part in parts:
        if isinstance(value, dict):
            value = value.get(part)
            if value is None:
                return default
        else:
            return default
    return value if value is not None else default


def merge_config_with_defaults(user_config: dict[str, Any]) -> dict[str, Any]:
    merged = dict(DEFAULT_CONFIG)
    _deep_merge(merged, user_config)
    return merged


def temp_config_file(contents: str) -> str:
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".toml", delete=False)
    tmp.write(contents)
    tmp.close()
    return tmp.name
