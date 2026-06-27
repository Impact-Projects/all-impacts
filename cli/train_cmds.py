from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any, Optional

import typer

from cli.model_cmds import MODEL_STORE
from cli.output import (
    CLIContext,
    OutputFormat,
    print_card,
    print_error,
    print_info,
    print_list,
    print_metrics_row,
    print_panel,
    print_separator,
    print_success,
    print_warning,
    progress_bar,
    render_json,
    render_table,
    spinner,
)
from cli.utils import (
    parse_training_strategy,
    validate_epochs,
    validate_learning_rate,
    validate_lora_rank,
)

TRAINING_JOBS: dict[str, dict[str, Any]] = {}
_next_job_id: int = 1


def _generate_job_id() -> str:
    global _next_job_id
    jid = f"train-{_next_job_id:04d}"
    _next_job_id += 1
    return jid


def start(
    ctx: CLIContext,
    model_name: str = typer.Argument(..., help="Model name to train"),
    dataset: str = typer.Option("rlhf-v", "--dataset", "-d", help="Training dataset name"),
    strategy: str = typer.Option("dpo", "--strategy", "-s", help="Training strategy: dpo, sft, ppo, grpo, reinforce"),
    epochs: int = typer.Option(3, "--epochs", "-e", help="Number of training epochs"),
    lr: float = typer.Option(5e-7, "--lr", help="Learning rate"),
    lora_rank: int = typer.Option(16, "--lora-rank", "-r", help="LoRA rank (1,2,4,8,16,32,64,128)"),
    batch_size: int = typer.Option(4, "--batch-size", "-b", help="Per-device batch size"),
    output_dir: str = typer.Option("", "--output-dir", "-o", help="Output directory for checkpoints"),
    resume_from: Optional[str] = typer.Option(None, "--resume", help="Resume from a checkpoint path"),
    warmup_ratio: float = typer.Option(0.03, "--warmup-ratio", help="Warmup proportion of training"),
    gradient_accumulation: int = typer.Option(4, "--grad-accum", help="Gradient accumulation steps"),
    save_steps: int = typer.Option(500, "--save-steps", help="Save checkpoint every N steps"),
    eval_steps: int = typer.Option(200, "--eval-steps", help="Evaluate every N steps"),
    logging_steps: int = typer.Option(10, "--logging-steps", help="Log every N steps"),
    max_grad_norm: float = typer.Option(1.0, "--max-grad-norm", help="Maximum gradient norm"),
    weight_decay: float = typer.Option(0.01, "--weight-decay", help="Weight decay"),
    beta: float = typer.Option(0.1, "--beta", help="Beta for DPO/PPO"),
    dataset_config: str = typer.Option("default", "--dataset-config", help="Dataset configuration"),
    val_split: float = typer.Option(0.05, "--val-split", help="Validation split ratio"),
) -> None:
    if model_name not in MODEL_STORE:
        print_warning(ctx, f"Model '{model_name}' is not loaded. Training will load it first.")
    try:
        validated_strategy = parse_training_strategy(strategy)
        validated_epochs = validate_epochs(epochs)
        validated_lr = validate_learning_rate(lr)
        validated_rank = validate_lora_rank(lora_rank)
    except ValueError as exc:
        print_error(ctx, str(exc))
        raise typer.Exit(code=1) from exc
    job_id = _generate_job_id()
    out_dir = output_dir or f"checkpoints/{model_name}-{job_id}"
    job: dict[str, Any] = {
        "id": job_id,
        "type": "training",
        "model": model_name,
        "dataset": dataset,
        "dataset_config": dataset_config,
        "strategy": validated_strategy,
        "epochs": validated_epochs,
        "lr": validated_lr,
        "lora_rank": validated_rank,
        "batch_size": batch_size,
        "output_dir": out_dir,
        "status": "INITIALIZING",
        "progress": 0,
        "current_epoch": 0,
        "global_step": 0,
        "loss": 0.0,
        "learning_rate": validated_lr,
        "warmup_ratio": warmup_ratio,
        "gradient_accumulation": gradient_accumulation,
        "save_steps": save_steps,
        "eval_steps": eval_steps,
        "logging_steps": logging_steps,
        "max_grad_norm": max_grad_norm,
        "weight_decay": weight_decay,
        "beta": beta,
        "val_split": val_split,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "completed_at": "",
        "resume_from": resume_from or "",
    }
    TRAINING_JOBS[job_id] = job
    with spinner(ctx, "Initializing training"):
        time.sleep(0.03)
        job["status"] = "RUNNING"
    model_total = 100
    if ctx.format == OutputFormat.HUMAN:
        ctx.console.print()
    with progress_bar(ctx, model_total, f"Training ({validated_strategy.upper()})", False) as progress:
        task = progress.add_task(f"Epoch 0/{validated_epochs}", total=model_total)
        for step in range(model_total):
            time.sleep(0.01)
            progress.advance(task)
            if step == model_total // 2:
                job["current_epoch"] = 1
                job["loss"] = 0.523
    job["status"] = "RUNNING"
    if ctx.format == OutputFormat.HUMAN:
        print_success(ctx, f"Training job '{job_id}' started")
    print_card(
        ctx,
        f"Training Job: {job_id}",
        [
            ("Model", model_name),
            ("Dataset", dataset),
            ("Strategy", validated_strategy),
            ("Epochs", str(validated_epochs)),
            ("Learning Rate", f"{validated_lr:.1e}"),
            ("LoRA Rank", str(validated_rank)),
            ("Batch Size", str(batch_size)),
            ("Output", out_dir),
            ("Status", "RUNNING"),
        ],
    )


def list_jobs(
    ctx: CLIContext,
    status: Optional[str] = typer.Option(None, "--status", "-s", help="Filter by status"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Filter by model name"),
    limit: int = typer.Option(50, "--limit", "-l", help="Maximum number of jobs to show"),
) -> None:
    jobs = list(TRAINING_JOBS.values())
    if status:
        jobs = [j for j in jobs if j.get("status", "").lower() == status.lower()]
    if model:
        jobs = [j for j in jobs if j.get("model", "") == model]
    jobs = sorted(jobs, key=lambda j: j.get("started_at", ""), reverse=True)[:limit]
    if not jobs:
        print_info(ctx, "No training jobs found")
        return
    render_table(
        ctx,
        f"Training Jobs ({len(jobs)})",
        ["ID", "Model", "Strategy", "Status", "Epoch", "Loss", "LR", "Started"],
        [
            [
                j.get("id", ""),
                j.get("model", ""),
                j.get("strategy", ""),
                j.get("status", ""),
                f"{j.get('current_epoch', 0)}/{j.get('epochs', 0)}",
                f"{j.get('loss', 0):.4f}" if j.get("loss") else "-",
                f"{j.get('lr', j.get('learning_rate', 0)):.1e}",
                str(j.get("started_at", ""))[:19],
            ]
            for j in jobs
        ],
    )


def cancel(
    ctx: CLIContext,
    job_id: str = typer.Argument(..., help="Training job ID to cancel"),
    reason: str = typer.Option("user_request", "--reason", help="Cancellation reason"),
) -> None:
    job = TRAINING_JOBS.get(job_id)
    if not job:
        print_error(ctx, f"Training job '{job_id}' not found")
        raise typer.Exit(code=1)
    if job["status"] in ("COMPLETED", "CANCELLED", "FAILED"):
        print_warning(ctx, f"Job '{job_id}' is already {job['status']}")
        return
    with spinner(ctx, f"Cancelling job {job_id}"):
        job["status"] = "CANCELLED"
        job["completed_at"] = datetime.now(timezone.utc).isoformat()
        job["cancel_reason"] = reason
    print_success(ctx, f"Training job '{job_id}' cancelled")


def logs(
    ctx: CLIContext,
    job_id: str = typer.Argument(..., help="Training job ID"),
    follow: bool = typer.Option(False, "--follow", "-f", help="Follow log output in real-time"),
    lines: int = typer.Option(50, "--lines", "-n", help="Number of recent lines to show"),
    grep: Optional[str] = typer.Option(None, "--grep", help="Filter logs by pattern"),
) -> None:
    job = TRAINING_JOBS.get(job_id)
    if not job:
        print_error(ctx, f"Training job '{job_id}' not found")
        raise typer.Exit(code=1)
    log_entries: list[str] = [
        f"[{job['started_at']}] INFO     | Job {job_id} initialized",
        f"[{job['started_at']}] INFO     | Model: {job['model']}, Strategy: {job['strategy']}",
        f"[{job['started_at']}] INFO     | Dataset: {job['dataset']}, LR: {job['lr']:.1e}",
        f"[{job['started_at']}] INFO     | Epoch 1/{job['epochs']} started",
        f"[{job['started_at']}] TRAIN    | epoch=1 step=10 loss=0.7234 lr={job['lr']:.1e}",
        f"[{job['started_at']}] TRAIN    | epoch=1 step=20 loss=0.6542 lr={job['lr']:.1e}",
        f"[{job['started_at']}] TRAIN    | epoch=1 step=30 loss=0.6011 lr={job['lr']:.1e}",
        f"[{job['started_at']}] TRAIN    | epoch=1 step=40 loss=0.5623 lr={job['lr']:.1e}",
        f"[{job['started_at']}] TRAIN    | epoch=1 step=50 loss=0.5327 lr={job['lr']:.1e}",
    ]
    if follow:
        future_entries = [
            f"[{datetime.now(timezone.utc).isoformat()}] TRAIN    | epoch=1 step=60 loss=0.5112 lr={job['lr']:.1e}",
            f"[{datetime.now(timezone.utc).isoformat()}] TRAIN    | epoch=1 step=70 loss=0.4967 lr={job['lr']:.1e}",
        ]
        log_entries.extend(future_entries)
    if grep:
        log_entries = [e for e in log_entries if grep.lower() in e.lower()]
    display = log_entries[-lines:]
    if ctx.format == OutputFormat.HUMAN:
        for entry in display:
            ctx.console.print(entry)
        if follow:
            print_info(ctx, " (follow mode: waiting for new logs...)")
        print_info(ctx, f"Showing {len(display)} of {len(log_entries)} log lines")
    else:
        structured = [
            {"timestamp": entry.split("]")[0].strip("["), "level": entry.split("|")[1].strip() if "|" in entry else "INFO", "message": entry}
            for entry in display
        ]
        render_json(ctx, structured)
