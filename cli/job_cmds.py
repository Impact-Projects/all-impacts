from __future__ import annotations

import json
from datetime import datetime, timezone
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
    render_json,
    render_table,
)
from cli.train_cmds import TRAINING_JOBS

ALL_JOBS: dict[str, dict[str, Any]] = {}
_next_generic_job_id: int = 1


def _register_job(
    type_: str,
    resource: str,
    status: str = "RUNNING",
    progress: int = 0,
    **extra: Any,
) -> dict[str, Any]:
    global _next_generic_job_id
    jid = f"job-{_next_generic_job_id:04d}"
    _next_generic_job_id += 1
    job: dict[str, Any] = {
        "id": jid,
        "type": type_,
        "resource": resource,
        "status": status,
        "progress": progress,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "completed_at": "",
    }
    job.update(extra)
    ALL_JOBS[jid] = job
    return job


def _collect_all_jobs() -> list[dict[str, Any]]:
    jobs = list(TRAINING_JOBS.values())
    jobs.extend(ALL_JOBS.values())
    return jobs


def list_jobs(
    ctx: CLIContext,
    status: Optional[str] = typer.Option(None, "--status", "-s", help="Filter by status: running, completed, cancelled, failed"),
    type_: Optional[str] = typer.Option(None, "--type", "-t", help="Filter by type: training, inference, benchmark, export"),
    limit: int = typer.Option(50, "--limit", "-l", help="Maximum number of jobs to display"),
) -> None:
    jobs = _collect_all_jobs()
    if status:
        jobs = [j for j in jobs if j.get("status", "").lower() == status.lower()]
    if type_:
        jobs = [j for j in jobs if j.get("type", "").lower() == type_.lower()]
    jobs = sorted(jobs, key=lambda j: j.get("started_at", j.get("timestamp", "")), reverse=True)[:limit]
    if not jobs:
        print_info(ctx, "No jobs found")
        return
    render_table(
        ctx,
        f"All Jobs ({len(jobs)})",
        ["ID", "Type", "Resource", "Status", "Progress", "Started"],
        [
            [
                j.get("id", ""),
                j.get("type", "task"),
                j.get("model", j.get("resource", j.get("name", "-"))),
                j.get("status", ""),
                f"{j.get('progress', j.get('current_epoch', 0))}%",
                str(j.get("started_at", ""))[:19],
            ]
            for j in jobs
        ],
    )


def info(
    ctx: CLIContext,
    job_id: str = typer.Argument(..., help="Job ID"),
) -> None:
    job = ALL_JOBS.get(job_id) or TRAINING_JOBS.get(job_id)
    if not job:
        print_error(ctx, f"Job '{job_id}' not found", suggestion="Use 'lmdd job list' to see all jobs")
        raise typer.Exit(code=1)
    fields: list[tuple[str, str]] = [(k, str(v)) for k, v in job.items()]
    print_card(ctx, f"Job: {job_id}", fields)


def cancel(
    ctx: CLIContext,
    job_id: str = typer.Argument(..., help="Job ID to cancel"),
    force: bool = typer.Option(False, "--force", "-f", help="Force cancellation"),
) -> None:
    job = ALL_JOBS.get(job_id) or TRAINING_JOBS.get(job_id)
    if not job:
        print_error(ctx, f"Job '{job_id}' not found")
        raise typer.Exit(code=1)
    terminal_states = {"COMPLETED", "CANCELLED", "FAILED", "SUCCESS"}
    if job.get("status", "").upper() in terminal_states and not force:
        print_warning(ctx, f"Job '{job_id}' is already in terminal state '{job['status']}'",
                       suggestion="Use --force to mark as cancelled anyway")
        return
    previous = job.get("status", "UNKNOWN")
    job["status"] = "CANCELLED"
    job["completed_at"] = datetime.now(timezone.utc).isoformat()
    job["cancelled_by"] = "user"
    print_success(ctx, f"Job '{job_id}' cancelled (was: {previous})")


def logs(
    ctx: CLIContext,
    job_id: str = typer.Argument(..., help="Job ID"),
    lines: int = typer.Option(50, "--lines", "-n", help="Number of recent lines"),
    follow: bool = typer.Option(False, "--follow", "-f", help="Follow log output"),
    grep: Optional[str] = typer.Option(None, "--grep", help="Filter by pattern"),
) -> None:
    job = ALL_JOBS.get(job_id) or TRAINING_JOBS.get(job_id)
    if not job:
        print_error(ctx, f"Job '{job_id}' not found")
        raise typer.Exit(code=1)
    elapsed = datetime.now(timezone.utc)
    started = job.get("started_at", elapsed)
    log_data: list[str] = [
        f"[{started}] INFO     | Job {job_id} created (type: {job.get('type', 'unknown')})",
        f"[{started}] INFO     | Resource: {job.get('model', job.get('resource', 'N/A'))}",
        f"[{started}] INFO     | Status: {job.get('status', 'unknown')}",
    ]
    if job.get("status") == "RUNNING":
        log_data.append(f"[{datetime.now(timezone.utc).isoformat()}] INFO     | Job is running...")
        if follow:
            log_data.append(f"[{datetime.now(timezone.utc).isoformat()}] INFO     | Polling for updates...")
    elif job.get("status") == "COMPLETED":
        log_data.append(f"[{job.get('completed_at', elapsed)}] INFO     | Job completed successfully")
    elif job.get("status") == "CANCELLED":
        log_data.append(f"[{job.get('completed_at', elapsed)}] WARNING  | Job cancelled by user")
    if job.get("progress"):
        log_data.append(f"[{elapsed}] INFO     | Progress: {job['progress']}%")
    if grep:
        log_data = [e for e in log_data if grep.lower() in e.lower()]
    display = log_data[-lines:]
    if ctx.format == OutputFormat.HUMAN:
        for entry in display:
            ctx.console.print(entry)
        if follow:
            print_info(ctx, f" (watching job {job_id}...)")
    else:
        structured = [{"timestamp": e.split("]")[0].lstrip("["), "message": e} for e in display]
        render_json(ctx, structured)
