from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import typer

from cli.output import (
    CLIContext,
    OutputFormat,
    print_card,
    print_error,
    print_info,
    print_success,
    print_warning,
    render_table,
)

DATASET_STORE: dict[str, dict[str, Any]] = {
    "rlhf-v": {
        "name": "rlhf-v",
        "type": "preference",
        "samples": 50000,
        "description": "RLHF-V preference dataset for visual hallucination mitigation training",
        "source": "HuggingFace",
        "url": "https://huggingface.co/datasets/rlhf-v",
        "registered_at": "2026-01-15T00:00:00Z",
    },
    "lvis": {
        "name": "lvis",
        "type": "captioning",
        "samples": 120000,
        "description": "LVIS: Large Vocabulary Instance Segmentation - detailed captions",
        "source": "HuggingFace",
        "url": "https://huggingface.co/datasets/lvis",
        "registered_at": "2026-01-10T00:00:00Z",
    },
    "coco": {
        "name": "coco",
        "type": "captioning",
        "samples": 330000,
        "description": "MS COCO 2017 captions dataset for image captioning",
        "source": "HuggingFace",
        "url": "https://huggingface.co/datasets/coco",
        "registered_at": "2026-01-05T00:00:00Z",
    },
    "flickr30k": {
        "name": "flickr30k",
        "type": "captioning",
        "samples": 31000,
        "description": "Flickr30k Entities dataset with 276k annotations",
        "source": "HuggingFace",
        "url": "https://huggingface.co/datasets/flickr30k",
        "registered_at": "2026-01-01T00:00:00Z",
    },
}


def list_datasets(
    ctx: CLIContext,
    type_filter: Optional[str] = typer.Option(None, "--type", "-t", help="Filter by dataset type (preference, captioning, custom)"),
    source: Optional[str] = typer.Option(None, "--source", "-s", help="Filter by source (HuggingFace, user, local)"),
) -> None:
    datasets = list(DATASET_STORE.values())
    if type_filter:
        datasets = [d for d in datasets if d.get("type", "").lower() == type_filter.lower()]
    if source:
        datasets = [d for d in datasets if d.get("source", "").lower() == source.lower()]
    if not datasets:
        if type_filter or source:
            filters = []
            if type_filter:
                filters.append(f"type={type_filter}")
            if source:
                filters.append(f"source={source}")
            print_info(ctx, f"No datasets found for ({', '.join(filters)})")
        else:
            print_info(ctx, "No datasets available")
        return
    render_table(
        ctx,
        f"Available Datasets ({len(datasets)})",
        ["Name", "Type", "Samples", "Description", "Source"],
        [
            [
                d.get("name", ""),
                d.get("type", ""),
                f"{d.get('samples', 0):,}",
                str(d.get("description", ""))[:55],
                d.get("source", ""),
            ]
            for d in datasets
        ],
        column_styles=[ctx.tokens.code, None, None, None, ctx.tokens.muted],
    )


def info(
    ctx: CLIContext,
    name: str = typer.Argument(..., help="Dataset name"),
) -> None:
    dataset = DATASET_STORE.get(name)
    if not dataset:
        print_error(ctx, f"Dataset '{name}' not found",
                     suggestion="Use 'lmdd dataset list' to see available datasets")
        raise typer.Exit(code=1)
    print_card(
        ctx,
        f"Dataset: {name}",
        [
            ("Name", dataset.get("name", "")),
            ("Type", dataset.get("type", "")),
            ("Samples", f"{dataset.get('samples', 0):,}"),
            ("Description", dataset.get("description", "")),
            ("Source", dataset.get("source", "")),
            ("URL", dataset.get("url", "-")),
            ("Path", dataset.get("path", "-")),
            ("Registered", str(dataset.get("registered_at", ""))[:19]),
        ],
    )


def register(
    ctx: CLIContext,
    name: str = typer.Argument(..., help="Dataset name"),
    path: str = typer.Option(..., "--path", "-p", help="Path or HuggingFace dataset ID"),
    type_: str = typer.Option("custom", "--type", "-t", help="Dataset type: custom, captioning, preference, evaluation"),
    description: str = typer.Option("", "--description", "-d", help="Dataset description"),
    source: str = typer.Option("local", "--source", "-s", help="Data source: local, HuggingFace, S3"),
    samples: int = typer.Option(0, "--samples", help="Number of samples (0 = unknown)"),
) -> None:
    if name in DATASET_STORE:
        print_error(ctx, f"Dataset '{name}' is already registered")
        raise typer.Exit(code=1)
    if not path:
        print_error(ctx, "Path is required (--path)")
        raise typer.Exit(code=1)
    entry: dict[str, Any] = {
        "name": name,
        "type": type_,
        "path": path,
        "description": description or f"Custom dataset: {name}",
        "samples": samples,
        "source": source,
        "url": path if source == "HuggingFace" else "",
        "registered_at": datetime.now(timezone.utc).isoformat(),
    }
    DATASET_STORE[name] = entry
    if ctx.format == OutputFormat.HUMAN:
        print_success(ctx, f"Dataset '{name}' registered successfully")
    print_card(
        ctx,
        f"Registered: {name}",
        [(k, str(v)) for k, v in entry.items()],
    )


def remove(
    ctx: CLIContext,
    name: str = typer.Argument(..., help="Dataset name to remove"),
    force: bool = typer.Option(False, "--force", "-f", help="Force remove built-in dataset"),
) -> None:
    if name not in DATASET_STORE:
        print_error(ctx, f"Dataset '{name}' not found")
        raise typer.Exit(code=1)
    builtin = {"rlhf-v", "lvis", "coco", "flickr30k"}
    if name in builtin and not force:
        print_error(ctx, f"Cannot remove built-in dataset '{name}'", suggestion="Use --force to override")
        raise typer.Exit(code=1)
    removed = DATASET_STORE.pop(name)
    print_success(ctx, f"Dataset '{name}' removed (type: {removed.get('type', 'unknown')})")
