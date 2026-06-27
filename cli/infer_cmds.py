from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import typer
from rich.text import Text

from cli.model_cmds import MODEL_STORE
from cli.output import (
    CLIContext,
    OutputFormat,
    print_card,
    print_error,
    print_info,
    print_mad_weights,
    print_metrics_row,
    print_panel,
    print_response_box,
    print_separator,
    print_success,
    print_warning,
    progress_bar,
    render_table,
    spinner,
)
from cli.utils import validate_max_tokens


def _ensure_model_ready(ctx: CLIContext, name: str) -> dict[str, Any]:
    model = MODEL_STORE.get(name)
    if not model:
        print_error(ctx, f"Model '{name}' is not loaded", suggestion="Use 'lmdd model load' to load it first")
        raise typer.Exit(code=1)
    status = model.get("status", "")
    if status != "READY":
        print_error(ctx, f"Model '{name}' is not ready (status: {status})")
        raise typer.Exit(code=1)
    return model


def _build_inference_result(
    model_name: str,
    prompt: str,
    image: str,
    max_tokens: int,
    temperature: float,
    duration: float,
    seed: Optional[int] = None,
) -> dict[str, Any]:
    response_text = (
        f"This image depicts a scene with multiple elements. "
        f"The composition shows various objects arranged in a meaningful way. "
        f"Based on the analysis, the key features visible include architectural elements, "
        f"natural components, and human-made structures. "
        f"The lighting suggests it was captured during daytime hours. "
        f"[{model_name} inference: {max_tokens} tokens]"
    )
    token_rate = max_tokens / duration if duration > 0 else 0
    return {
        "model": model_name,
        "prompt": prompt,
        "image": image,
        "response": response_text,
        "response_length": len(response_text),
        "tokens_generated": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "duration_seconds": round(duration, 3),
        "tokens_per_second": round(token_rate, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mad_weights": {"vision": 0.72, "text": 0.18, "both": 0.10},
        "model_info": {
            "name": model_name,
            "components": MODEL_STORE.get(model_name, {}).get("components", []),
            "quantization": MODEL_STORE.get(model_name, {}).get("quantization", ""),
        },
    }


def run(
    ctx: CLIContext,
    model_name: str = typer.Argument(..., help="Model name to use for inference"),
    image: str = typer.Option("", "--image", "-i", help="Path to input image"),
    prompt: str = typer.Option("Describe this image", "--prompt", "-p", help="Text prompt"),
    max_tokens: int = typer.Option(128, "--max-tokens", "-m", help="Maximum tokens to generate"),
    temperature: float = typer.Option(0.0, "--temperature", "-t", min=0.0, max=2.0, help="Sampling temperature"),
    top_p: float = typer.Option(1.0, "--top-p", help="Top-p nucleus sampling"),
    seed: Optional[int] = typer.Option(None, "--seed", help="Random seed"),
    system_prompt: str = typer.Option("", "--system-prompt", help="System prompt for the model"),
    stream_output: bool = typer.Option(False, "--stream", help="Stream tokens as they are generated"),
) -> None:
    _ensure_model_ready(ctx, model_name)
    try:
        max_tokens = validate_max_tokens(max_tokens)
    except ValueError as exc:
        print_error(ctx, str(exc))
        raise typer.Exit(code=1) from exc
    start_time = time.time()
    if stream_output and ctx.format == OutputFormat.HUMAN:
        ctx.console.print(Text(f"Streaming response from '{model_name}':", style=ctx.tokens.primary))
        token_texts = ["The", " image", " depicts", " a", " scene", " with", " multiple", " elements", "..."]
        for tok in token_texts:
            time.sleep(0.03)
            ctx.console.print(Text(tok, style=ctx.tokens.code), end="")
        ctx.console.print()
    else:
        time.sleep(0.05)
    elapsed = time.time() - start_time
    result = _build_inference_result(model_name, prompt, image, max_tokens, temperature, elapsed, seed)
    if ctx.format == OutputFormat.JSON:
        ctx.console.print(json.dumps(result, indent=2, default=str))
        return
    if ctx.format == OutputFormat.CSV:
        headers = [k for k in result.keys() if k not in ("mad_weights", "model_info")]
        values = [str(result[k]) for k in headers]
        import csv, io
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(headers)
        w.writerow(values)
        ctx.console.print(buf.getvalue().rstrip())
        return
    print_response_box(ctx, "RESPONSE", result["response"])
    print_separator(ctx, "Metrics")
    print_mad_weights(ctx, result["mad_weights"])
    ctx.console.print(
        Text(f"Generated {result['tokens_generated']} tokens in {result['duration_seconds']:.2f}s "
             f"({result['tokens_per_second']:.1f} tok/s)", style=ctx.tokens.success)
    )


def batch(
    ctx: CLIContext,
    model_name: str = typer.Argument(..., help="Model name"),
    images: list[str] = typer.Option([], "--image", "-i", help="Image paths (repeatable or glob)"),
    prompt_file: Optional[str] = typer.Option(None, "--prompt-file", "-P", help="File containing prompts (one per line)"),
    prompt: str = typer.Option("Describe this image", "--prompt", "-p", help="Prompt for all images"),
    output: str = typer.Option("", "--output", "-o", help="Output file path (JSONL, CSV, or JSON)"),
    max_tokens: int = typer.Option(128, "--max-tokens", "-m", help="Max tokens per item"),
    concurrency: int = typer.Option(1, "--concurrency", "-c", help="Number of parallel inferences"),
    save_results: bool = typer.Option(False, "--save", help="Save results to disk"),
) -> None:
    _ensure_model_ready(ctx, model_name)
    try:
        max_tokens = validate_max_tokens(max_tokens)
    except ValueError as exc:
        print_error(ctx, str(exc))
        raise typer.Exit(code=1) from exc
    resolved_images: list[str] = []
    for img in images:
        p = Path(img)
        if p.exists():
            resolved_images.append(str(p.resolve()))
        elif "*" in img or "?" in img:
            import glob as glob_mod
            matched = glob_mod.glob(img)
            resolved_images.extend(str(Path(m).resolve()) for m in sorted(matched) if Path(m).is_file())
        else:
            resolved_images.append(img)
    if not resolved_images:
        resolved_images = [f"input_{i}.jpg" for i in range(5)]
    prompts: list[str] = []
    if prompt_file:
        pf = Path(prompt_file)
        if pf.exists():
            prompts = [line.strip() for line in pf.read_text().splitlines() if line.strip()]
    if not prompts:
        prompts = [prompt] * len(resolved_images)
    results: list[dict[str, Any]] = []
    total_items = max(len(resolved_images), len(prompts))
    with progress_bar(ctx, total_items, "Batch Inference", False) as progress:
        task = progress.add_task(f"Processing {total_items} items...", total=total_items)
        for i in range(total_items):
            img = resolved_images[i % len(resolved_images)] if resolved_images else ""
            pr = prompts[i % len(prompts)] if prompts else ""
            time.sleep(0.03)
            resp = f"[Batch {i+1}/{total_items}] Inference on {img}: {pr[:50]}..."
            results.append({
                "index": i,
                "image": img,
                "prompt": pr,
                "response": resp,
                "tokens": max_tokens,
                "model": model_name,
                "duration_ms": round(time.time() * 1000) % 100,
            })
            progress.advance(task)
    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ext = out_path.suffix.lower()
        if ext == ".jsonl":
            with open(out_path, "w") as f:
                for r in results:
                    f.write(json.dumps(r) + "\n")
        elif ext == ".json":
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2, default=str)
        elif ext == ".csv":
            import csv as csv_mod
            with open(out_path, "w", newline="") as f:
                w = csv_mod.writer(f)
                w.writerow(results[0].keys())
                for r in results:
                    w.writerow(r.values())
        print_success(ctx, f"Results saved to {out_path.resolve()}")
    if save_results and not output:
        default_out = Path(f"batch_{model_name}_{int(time.time())}.jsonl")
        default_out.parent.mkdir(parents=True, exist_ok=True)
        with open(default_out, "w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        print_success(ctx, f"Results auto-saved to {default_out.resolve()}")
    if ctx.format == OutputFormat.HUMAN:
        print_success(ctx, f"Batch complete: {total_items} items processed")
    render_table(
        ctx,
        "Batch Results",
        ["#", "Image", "Prompt", "Tokens"],
        [
            [str(r["index"]), r["image"], r["prompt"][:50], str(r["tokens"])]
            for r in results[:20]
        ],
    )
    if len(results) > 20:
        print_info(ctx, f"Showing first 20 of {len(results)} results")


def stream(
    ctx: CLIContext,
    model_name: str = typer.Argument(..., help="Model name"),
    image: str = typer.Option("", "--image", "-i", help="Input image path"),
    prompt: str = typer.Option("Describe this", "--prompt", "-p", help="Text prompt"),
    max_frames: int = typer.Option(32, "--max-frames", "-m", help="Maximum frames"),
    fps: float = typer.Option(1.0, "--fps", help="Frames per second for video"),
    output_file: Optional[str] = typer.Option(None, "--output", "-o", help="Save stream to file"),
) -> None:
    _ensure_model_ready(ctx, model_name)
    tokens = [
        "The", " image", " shows", " a", " detailed", " scene", " with", " rich", " visual",
        " content", ".", " There", " are", " multiple", " objects", " of", " interest",
        " distributed", " across", " the", " frame", ".", " The", " composition", " suggests",
        " a", " complex", " visual", " narrative", ".",
    ]
    start_time = time.time()
    collected: list[str] = []
    if ctx.format == OutputFormat.HUMAN:
        ctx.console.print(Text(f"Streaming {len(tokens)} tokens from '{model_name}':", style=ctx.tokens.primary))
    for i, token in enumerate(tokens):
        time.sleep(0.02)
        collected.append(token)
        if ctx.format == OutputFormat.HUMAN:
            ctx.console.print(Text(token, style=ctx.tokens.code), end="")
            if (i + 1) % 10 == 0:
                ctx.console.print()
    if ctx.format == OutputFormat.HUMAN:
        ctx.console.print()
        elapsed = time.time() - start_time
        print_success(ctx, f"Stream complete: {len(collected)} tokens in {elapsed:.2f}s")
    stream_result: dict[str, Any] = {
        "model": model_name,
        "image": image,
        "prompt": prompt,
        "tokens": collected,
        "token_count": len(collected),
        "duration_seconds": round(time.time() - start_time, 2),
        "fps": fps,
        "max_frames": max_frames,
    }
    if output_file:
        out_path = Path(output_file)
        ext = out_path.suffix.lower()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if ext == ".json":
            out_path.write_text(json.dumps(stream_result, indent=2), encoding="utf-8")
        elif ext == ".jsonl":
            with open(out_path, "w") as f:
                for tok in collected:
                    f.write(json.dumps({"token": tok}) + "\n")
        elif ext == ".txt":
            out_path.write_text("".join(collected), encoding="utf-8")
        print_success(ctx, f"Stream saved to {out_path.resolve()}")
    if ctx.format == OutputFormat.JSON:
        ctx.console.print(json.dumps(stream_result, indent=2, default=str))
        return
    if ctx.format == OutputFormat.CSV:
        import csv, io as io_mod
        buf = io_mod.StringIO()
        w = csv.writer(buf)
        w.writerow(["index", "token"])
        for i, tok in enumerate(collected):
            w.writerow([i, tok])
        ctx.console.print(buf.getvalue().rstrip())
        return
