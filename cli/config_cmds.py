from __future__ import annotations

from typing import Any, Optional

import typer

from cli.output import (
    CLIContext,
    OutputFormat,
    print_card,
    print_error,
    print_info,
    print_list,
    print_success,
    render_table,
)
from cli.utils import DEFAULT_CONFIG, get_config_path, load_config, save_config


def get(
    ctx: CLIContext,
    key: str = typer.Argument(..., help="Config key path (e.g. core.default_model, api.port)"),
    config_path: Optional[str] = typer.Option(None, "--config", "-c", help="Alternative config file path"),
) -> None:
    config = load_config(config_path)
    parts = key.split(".")
    current: Any = config
    for part in parts:
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            print_error(ctx, f"Config key '{key}' not found",
                         suggestion="Use 'lmdd config list' to see all available keys")
            raise typer.Exit(code=1)
    if ctx.format == OutputFormat.HUMAN:
        print_card(ctx, f"Config: {key}", [(key, str(current))])
    else:
        ctx.console.print(str(current))


def set_value(
    ctx: CLIContext,
    key: str = typer.Argument(..., help="Config key (e.g. core.default_model)"),
    value: str = typer.Argument(..., help="Config value"),
    config_path: Optional[str] = typer.Option(None, "--config", "-c", help="Alternative config file path"),
) -> None:
    config = load_config(config_path)
    parts = key.split(".")
    section: Any = config
    for part in parts[:-1]:
        if part not in section or not isinstance(section[part], dict):
            section[part] = {}
        section = section[part]
    typed_value: Any = value
    lowered = value.strip().lower()
    if lowered in ("true", "yes", "1"):
        typed_value = True
    elif lowered in ("false", "no", "0"):
        typed_value = False
    else:
        try:
            if "." in value:
                typed_value = float(value)
            else:
                typed_value = int(value)
        except (ValueError, TypeError):
            typed_value = value
    section[parts[-1]] = typed_value
    save_config(config, config_path)
    if ctx.format == OutputFormat.HUMAN:
        print_success(ctx, f"Set {key} = {typed_value}")
    print_card(ctx, "Config Updated", [(key, str(typed_value))])


def list_keys(
    ctx: CLIContext,
    config_path: Optional[str] = typer.Option(None, "--config", "-c", help="Alternative config file path"),
    prefix: Optional[str] = typer.Option(None, "--prefix", "-p", help="Show only keys with this prefix"),
) -> None:
    config = load_config(config_path)
    flat: list[list[str]] = []

    def _flatten(prefix_key: str, d: dict[str, Any], level: int = 0) -> None:
        for k, v in d.items():
            full_key = f"{prefix_key}.{k}" if prefix_key else k
            if isinstance(v, dict) and level < 4:
                _flatten(full_key, v, level + 1)
            else:
                flat.append([full_key, str(v)])

    _flatten("", config)
    if prefix:
        flat = [row for row in flat if row[0].startswith(prefix)]
    if not flat:
        print_info(ctx, "No configuration keys found")
        return
    render_table(
        ctx,
        f"Configuration ({len(flat)} keys)",
        ["Key", "Value"],
        flat,
        column_styles=[ctx.tokens.code, None],
    )


def reset(
    ctx: CLIContext,
    config_path: Optional[str] = typer.Option(None, "--config", "-c", help="Alternative config file path"),
    confirm: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
) -> None:
    if not confirm and ctx.format == OutputFormat.HUMAN:
        print_warning(ctx, "This will reset all configuration to defaults")
    save_config(dict(DEFAULT_CONFIG), config_path)
    if ctx.format == OutputFormat.HUMAN:
        print_success(ctx, "Configuration reset to system defaults")
    list_keys(ctx, config_path)
