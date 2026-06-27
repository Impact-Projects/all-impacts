from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Optional

import typer
from rich.style import Style
from rich.text import Text

from cli.output import (
    CLIContext,
    OutputFormat,
    dict_to_table_rows,
    print_card,
    print_error,
    print_info,
    print_list,
    print_separator,
    print_success,
    print_warning,
    render_table,
    render_tree,
    spinner,
    style_text,
)
from cli.utils import (
    parse_components,
    resolve_model_path,
    validate_device,
    validate_quantization,
)

MODEL_STORE: dict[str, dict[str, Any]] = {}
_next_model_id: int = 1


def _get_model_data(name: str) -> Optional[dict[str, Any]]:
    return MODEL_STORE.get(name)


def _list_models() -> list[dict[str, Any]]:
    return list(MODEL_STORE.values())


def _normalize_model_name(model_ref: str, name: str) -> str:
    if name:
        return name
    if "/" in model_ref:
        return model_ref.split("/")[-1]
    return model_ref


def load(
    ctx: CLIContext,
    model_ref: str = typer.Argument(..., help="HuggingFace model ID or local path"),
    name: str = typer.Option("", "--name", "-n", help="Friendly name for the model"),
    components: str = typer.Option("", "--components", "-c", help="Comma-separated components: mad,ara,lime,iris,avcr"),
    quant: str = typer.Option("8-bit", "--quant", "-q", help="Quantization: 4-bit, 8-bit, fp16, nf4, aqlm"),
    device: str = typer.Option("cuda:0", "--device", "-d", help="Device to load on (cuda:N, cpu, mps)"),
    revision: str = typer.Option("main", "--revision", "-r", help="Model revision or branch name"),
    trust_remote_code: bool = typer.Option(False, "--trust-remote-code", help="Trust remote code"),
    low_cpu_mem: bool = typer.Option(False, "--low-cpu-mem", help="Use low CPU memory mode"),
) -> None:
    global _next_model_id
    try:
        parsed_components = parse_components(components) if components else []
        quant_valid = validate_quantization(quant)
        dev_valid = validate_device(device)
    except ValueError as exc:
        print_error(ctx, str(exc))
        raise typer.Exit(code=1) from exc
    resolved = resolve_model_path(model_ref)
    model_name = _normalize_model_name(model_ref, name)
    if model_name in MODEL_STORE:
        print_error(ctx, f"Model '{model_name}' is already loaded (status: {MODEL_STORE[model_name]['status']})")
        raise typer.Exit(code=1)
    with spinner(ctx, f"Loading model '{model_name}' from {model_ref}"):
        load_start = time.time()
        entry: dict[str, Any] = {
            "id": _next_model_id,
            "name": model_name,
            "model_ref": model_ref,
            "path": resolved,
            "status": "LOADING",
            "quantization": quant_valid,
            "device": dev_valid,
            "components": parsed_components,
            "revision": revision,
            "trust_remote_code": trust_remote_code,
            "low_cpu_memory": low_cpu_mem,
            "loaded_at": datetime.now(timezone.utc).isoformat(),
            "load_duration_seconds": 0.0,
            "architecture": model_ref.split("/")[-1] if "/" in model_ref else model_ref,
        }
        MODEL_STORE[model_name] = entry
        time.sleep(0.05)
        load_duration = time.time() - load_start
        entry["status"] = "READY"
        entry["load_duration_seconds"] = round(load_duration, 2)
        _next_model_id += 1
    if ctx.format == OutputFormat.HUMAN:
        print_success(ctx, f"Model '{model_name}' loaded in {entry['load_duration_seconds']:.2f}s")
    print_card(
        ctx,
        f"Model: {model_name}",
        [
            ("Name", model_name),
            ("Model ID", model_ref),
            ("Path", resolved),
            ("Architecture", entry["architecture"]),
            ("Quantization", quant_valid),
            ("Device", dev_valid),
            ("Components", ", ".join(parsed_components) if parsed_components else "(none)"),
            ("Revision", revision),
            ("Status", "READY"),
        ],
    )


def list_models(
    ctx: CLIContext,
    status: Optional[str] = typer.Option(None, "--status", "-s", help="Filter by status (ready, loading, error)"),
    component: Optional[str] = typer.Option(None, "--component", "-C", help="Filter by component (mad, ara, lime, etc.)"),
) -> None:
    models = _list_models()
    if status:
        models = [m for m in models if m.get("status", "").lower() == status.lower()]
    if component:
        comp = component.lower()
        models = [m for m in models if comp in [c.lower() for c in m.get("components", [])]]
    if not models:
        if status or component:
            filters = []
            if status:
                filters.append(f"status={status}")
            if component:
                filters.append(f"component={component}")
            print_info(ctx, f"No models found matching ({', '.join(filters)})")
        else:
            print_info(ctx, "No models loaded. Use 'lmdd model load' to load one.")
        return
    render_table(
        ctx,
        f"Loaded Models ({len(models)})",
        ["ID", "Name", "Architecture", "Quant", "Status", "Components", "Loaded"],
        [
            [
                str(m.get("id", "")),
                m.get("name", ""),
                m.get("architecture", m.get("model_ref", "")),
                m.get("quantization", ""),
                m.get("status", ""),
                ", ".join(m.get("components", [])) if m.get("components") else "\u2014",
                str(m.get("loaded_at", ""))[:10],
            ]
            for m in models
        ],
        column_styles=[ctx.tokens.code, Style(bold=True), None, None, None, ctx.tokens.highlight, ctx.tokens.muted],
    )


def info(
    ctx: CLIContext,
    name: str = typer.Argument(..., help="Model name"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show all details"),
) -> None:
    model = _get_model_data(name)
    if not model:
        print_error(ctx, f"Model '{name}' not found")
        raise typer.Exit(code=1)
    if verbose or ctx.format != OutputFormat.HUMAN:
        fields = dict_to_table_rows(model)
        print_card(ctx, f"Model: {name}", fields)
    else:
        comps = model.get("components", [])
        components_str = ", ".join(comps) if comps else "(none)"
        print_card(
            ctx,
            f"Model: {name}",
            [
                ("Name", model.get("name", "")),
                ("Model ID", model.get("model_ref", "")),
                ("Path", model.get("path", "")),
                ("Architecture", model.get("architecture", model.get("model_ref", ""))),
                ("Status", model.get("status", "")),
                ("Quantization", model.get("quantization", "")),
                ("Device", model.get("device", "")),
                ("Components", components_str),
                ("Revision", model.get("revision", "")),
                ("Loaded At", str(model.get("loaded_at", ""))[:19]),
            ],
        )


def unload(
    ctx: CLIContext,
    name: str = typer.Argument(..., help="Model name to unload"),
    force: bool = typer.Option(False, "--force", "-f", help="Force unload even if in use"),
) -> None:
    if name not in MODEL_STORE:
        print_error(ctx, f"Model '{name}' is not loaded")
        raise typer.Exit(code=1)
    model = MODEL_STORE[name]
    if model["status"] == "BUSY" and not force:
        print_error(
            ctx,
            f"Model '{name}' is currently BUSY",
            suggestion="Use --force to unload anyway",
        )
        raise typer.Exit(code=1)
    with spinner(ctx, f"Unloading model '{name}'"):
        model["status"] = "UNLOADING"
        time.sleep(0.03)
        del MODEL_STORE[name]
    if ctx.format == OutputFormat.HUMAN:
        print_success(ctx, f"Model '{name}' unloaded")


def update(
    ctx: CLIContext,
    name: str = typer.Argument(..., help="Model name"),
    new_name: Optional[str] = typer.Option(None, "--name", "-n", help="New model name"),
    components: Optional[str] = typer.Option(None, "--components", "-c", help="Replace component list"),
    add_component: Optional[str] = typer.Option(None, "--add-component", "-a", help="Add a component"),
    remove_component: Optional[str] = typer.Option(None, "--remove-component", "-r", help="Remove a component"),
    quant: Optional[str] = typer.Option(None, "--quant", "-q", help="Update quantization"),
    device: Optional[str] = typer.Option(None, "--device", "-d", help="Update device"),
) -> None:
    model = _get_model_data(name)
    if not model:
        print_error(ctx, f"Model '{name}' not found")
        raise typer.Exit(code=1)
    changes: list[str] = []
    if new_name:
        old_name = model["name"]
        MODEL_STORE[new_name] = MODEL_STORE.pop(name)
        model["name"] = new_name
        changes.append(f"name: {old_name} -> {new_name}")
    if components:
        try:
            parsed = parse_components(components)
            model["components"] = parsed
            changes.append(f"components: {components}")
        except ValueError as exc:
            print_error(ctx, str(exc))
            raise typer.Exit(code=1) from exc
    if add_component:
        try:
            parsed = parse_components(add_component)
            existing = set(c.lower() for c in model.get("components", []))
            for comp in parsed:
                if comp.lower() not in existing:
                    model.setdefault("components", []).append(comp)
                    existing.add(comp.lower())
                    changes.append(f"added component: {comp}")
        except ValueError as exc:
            print_error(ctx, str(exc))
            raise typer.Exit(code=1) from exc
    if remove_component:
        comp_to_remove = remove_component.strip().lower()
        existing_comps = [c for c in model.get("components", []) if c.lower() != comp_to_remove]
        if len(existing_comps) < len(model.get("components", [])):
            model["components"] = existing_comps
            changes.append(f"removed component: {remove_component}")
        else:
            print_warning(ctx, f"Component '{remove_component}' not found in model")
    if quant:
        try:
            model["quantization"] = validate_quantization(quant)
            changes.append(f"quantization: {quant}")
        except ValueError as exc:
            print_error(ctx, str(exc))
            raise typer.Exit(code=1) from exc
    if device:
        try:
            model["device"] = validate_device(device)
            changes.append(f"device: {device}")
        except ValueError as exc:
            print_error(ctx, str(exc))
            raise typer.Exit(code=1) from exc
    if changes:
        if ctx.format == OutputFormat.HUMAN:
            print_success(ctx, f"Model '{name}' updated")
            print_list(ctx, changes)
    else:
        print_info(ctx, "No changes specified")
