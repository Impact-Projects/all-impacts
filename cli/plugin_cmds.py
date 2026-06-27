from __future__ import annotations

from datetime import datetime, timezone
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
    print_warning,
    render_table,
    spinner,
)

PLUGIN_STORE: dict[str, dict[str, Any]] = {
    "mad": {
        "name": "mad",
        "version": "1.0.0",
        "description": "Modality-Aware Decoding for contrastive logit adjustment between vision and text",
        "author": "LMDD Team",
        "status": "active",
        "source": "builtin",
        "homepage": "https://github.com/lmdd/mad",
        "dependencies": [],
    },
    "ara": {
        "name": "ara",
        "version": "1.0.0",
        "description": "Attention Re-Alignment for head-level attention distribution correction",
        "author": "LMDD Team",
        "status": "active",
        "source": "builtin",
        "homepage": "https://github.com/lmdd/ara",
        "dependencies": [],
    },
    "lime": {
        "name": "lime",
        "version": "1.0.0",
        "description": "LRP-based Input Memory Enhancement for KV-cache relevance boosting",
        "author": "LMDD Team",
        "status": "active",
        "source": "builtin",
        "homepage": "https://github.com/lmdd/lime",
        "dependencies": [],
    },
    "iris": {
        "name": "iris",
        "version": "1.0.0",
        "description": "IRIS fine-tuning component for DPO/PPO reinforcement learning from preferences",
        "author": "LMDD Team",
        "status": "active",
        "source": "builtin",
        "homepage": "https://github.com/lmdd/iris",
        "dependencies": ["mad", "lime"],
    },
    "avcr": {
        "name": "avcr",
        "version": "1.0.0",
        "description": "Adaptive Verification and Context Refinement loop for iterative correction",
        "author": "LMDD Team",
        "status": "active",
        "source": "builtin",
        "homepage": "https://github.com/lmdd/avcr",
        "dependencies": ["mad"],
    },
}


def list_plugins(
    ctx: CLIContext,
    status: Optional[str] = typer.Option(None, "--status", "-s", help="Filter by status: active, inactive, error"),
    source: Optional[str] = typer.Option(None, "--source", help="Filter by source: builtin, external"),
) -> None:
    plugins = list(PLUGIN_STORE.values())
    if status:
        plugins = [p for p in plugins if p.get("status", "").lower() == status.lower()]
    if source:
        plugins = [p for p in plugins if p.get("source", "").lower() == source.lower()]
    if not plugins:
        if status or source:
            filters = []
            if status:
                filters.append(f"status={status}")
            if source:
                filters.append(f"source={source}")
            print_info(ctx, f"No plugins matching ({', '.join(filters)})")
        else:
            print_info(ctx, "No plugins installed")
        return
    render_table(
        ctx,
        f"Plugins ({len(plugins)})",
        ["Name", "Version", "Description", "Status", "Source", "Dependencies"],
        [
            [
                p.get("name", ""),
                p.get("version", ""),
                str(p.get("description", ""))[:55],
                p.get("status", ""),
                p.get("source", ""),
                ", ".join(p.get("dependencies", [])) if p.get("dependencies") else "-",
            ]
            for p in plugins
        ],
        column_styles=[ctx.tokens.highlight, ctx.tokens.code, None, None, ctx.tokens.muted, None],
    )


def install(
    ctx: CLIContext,
    source: str = typer.Argument(..., help="Plugin source: gh:user/repo, https://..., or local path"),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Custom name for the plugin"),
    version: str = typer.Option("latest", "--version", "-v", help="Plugin version"),
) -> None:
    plugin_name = name or source.split("/")[-1].split(":")[-1].replace(".git", "")
    if plugin_name in PLUGIN_STORE:
        print_error(ctx, f"Plugin '{plugin_name}' is already installed (source: {PLUGIN_STORE[plugin_name]['source']})")
        raise typer.Exit(code=1)
    with spinner(ctx, f"Installing plugin '{plugin_name}' from {source}"):
        import time
        time.sleep(0.05)
    entry: dict[str, Any] = {
        "name": plugin_name,
        "version": version,
        "description": f"Plugin from {source}",
        "author": "unknown",
        "status": "inactive",
        "source": "external",
        "homepage": source if source.startswith("http") else "",
        "dependencies": [],
        "installed_at": datetime.now(timezone.utc).isoformat(),
        "install_source": source,
    }
    PLUGIN_STORE[plugin_name] = entry
    if ctx.format == OutputFormat.HUMAN:
        print_success(ctx, f"Plugin '{plugin_name}' installed from {source}")
    print_card(
        ctx,
        f"Installed: {plugin_name}",
        [
            ("Name", plugin_name),
            ("Version", version),
            ("Source", source),
            ("Status", "inactive"),
            ("Installed At", entry["installed_at"]),
        ],
    )


def remove(
    ctx: CLIContext,
    name: str = typer.Argument(..., help="Plugin name to remove"),
    force: bool = typer.Option(False, "--force", "-f", help="Force remove built-in plugin"),
) -> None:
    if name not in PLUGIN_STORE:
        print_error(ctx, f"Plugin '{name}' not found")
        raise typer.Exit(code=1)
    builtin = {"mad", "ara", "lime", "iris", "avcr"}
    if name in builtin and not force:
        print_error(ctx, f"Cannot remove built-in plugin '{name}'", suggestion="Use --force to override")
        raise typer.Exit(code=1)
    deps = [p for p, info in PLUGIN_STORE.items() if name in info.get("dependencies", [])]
    if deps and not force:
        print_error(
            ctx, f"Cannot remove '{name}': required by {', '.join(deps)}",
            suggestion="Use --force to remove anyway"
        )
        raise typer.Exit(code=1)
    removed = PLUGIN_STORE.pop(name)
    print_success(ctx, f"Plugin '{name}' removed (version: {removed.get('version', '?')})")


def info(
    ctx: CLIContext,
    name: str = typer.Argument(..., help="Plugin name"),
) -> None:
    plugin = PLUGIN_STORE.get(name)
    if not plugin:
        print_error(ctx, f"Plugin '{name}' not found",
                     suggestion="Use 'lmdd plugin list' to see installed plugins")
        raise typer.Exit(code=1)
    fields: list[tuple[str, str]] = [
        ("Name", plugin.get("name", "")),
        ("Version", plugin.get("version", "")),
        ("Description", plugin.get("description", "")),
        ("Author", plugin.get("author", "")),
        ("Status", plugin.get("status", "")),
        ("Source", plugin.get("source", "")),
        ("Homepage", plugin.get("homepage", "-")),
        ("Dependencies", ", ".join(plugin.get("dependencies", [])) if plugin.get("dependencies") else "(none)"),
        ("Installed At", str(plugin.get("installed_at", ""))[:19] if plugin.get("installed_at") else "-"),
    ]
    print_card(ctx, f"Plugin: {name}", fields)
