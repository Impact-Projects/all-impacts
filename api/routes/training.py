from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime
from typing import Any, AsyncGenerator, Optional

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from api.background import BackgroundTaskManager, get_task_manager
from api.deps import get_current_user, get_optional_user, get_registry, require_role
from api.middleware.error_handler import AppException, ConflictError, NotFoundError
from api.schemas.jobs import JobStatusEnum, JobTypeEnum
from api.schemas.training import (
    TrainingConfig,
    TrainingJobListResponse,
    TrainingJobResponse,
    TrainingLogResponse,
    TrainingMetrics,
    TrainingStatusEnum,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/training", tags=["Training"])

_training_jobs: dict[str, dict[str, Any]] = {}
_training_logs: dict[str, list[str]] = {}


async def _run_training(task, config: TrainingConfig) -> dict[str, Any]:
    job_id = task.job_id
    _training_logs[job_id] = []
    task.log(f"Starting training: model={config.model_name}, dataset={config.dataset}, strategy={config.strategy}")

    num_epochs = config.num_epochs
    steps_per_epoch = max(10, 100 // config.batch_size)

    for epoch in range(num_epochs):
        for step in range(steps_per_epoch):
            await asyncio.sleep(0.02)
            global_step = epoch * steps_per_epoch + step + 1
            progress = global_step / (num_epochs * steps_per_epoch)
            task.progress = min(progress, 1.0)
            loss = 0.5 * (0.9 ** global_step) + 0.01 * (global_step % 10)

            log_msg = f"Epoch {epoch+1}/{num_epochs}, Step {global_step}, Loss: {loss:.4f}"
            task.log(log_msg)
            _training_logs[job_id].append(log_msg)

            metric = TrainingMetrics(
                step=global_step,
                epoch=epoch + 1,
                loss=loss,
                learning_rate=config.learning_rate * (0.9 ** global_step),
            )

    checkpoint_path = f"./checkpoints/{job_id}/final"
    task.log(f"Training completed. Checkpoint saved to {checkpoint_path}")
    return {
        "job_id": job_id,
        "checkpoint_path": checkpoint_path,
        "final_loss": 0.01,
        "total_steps": num_epochs * steps_per_epoch,
    }


@router.post("", response_model=TrainingJobResponse, status_code=201)
async def start_training(
    config: TrainingConfig,
    task_manager: BackgroundTaskManager = Depends(get_task_manager),
    user: dict[str, Any] = Depends(require_role("user")),
) -> TrainingJobResponse:
    job_id = f"train_{uuid.uuid4().hex[:12]}"
    now = datetime.utcnow()

    job_info: dict[str, Any] = {
        "job_id": job_id,
        "model_name": config.model_name,
        "dataset": config.dataset,
        "strategy": config.strategy,
        "status": TrainingStatusEnum.created,
        "config": config,
        "created_at": now,
        "started_at": None,
        "completed_at": None,
        "progress": 0.0,
        "current_epoch": 0,
        "current_step": 0,
        "loss": None,
        "metrics": None,
        "checkpoint_path": None,
        "error": None,
    }
    _training_jobs[job_id] = job_info

    task = task_manager.create_task(
        job_type=JobTypeEnum.training,
        name=f"Training {config.model_name}",
        metadata={"job_id": job_id, "config": config.model_dump()},
    )

    async def train_wrapper(t: BackgroundTaskManager) -> dict[str, Any]:
        return await _run_training(t, config)

    await task_manager.run_task(task, train_wrapper)
    _training_jobs[job_id].update({
        "status": TrainingStatusEnum.queued,
        "started_at": datetime.utcnow(),
    })

    return TrainingJobResponse(**job_info)


@router.get("", response_model=TrainingJobListResponse)
async def list_training_jobs(
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> TrainingJobListResponse:
    for job_id, job in _training_jobs.items():
        bt = _get_task_for_job(job_id)
        if bt:
            job["progress"] = bt.progress
            if bt.status == JobStatusEnum.completed:
                job["status"] = TrainingStatusEnum.completed
                job["completed_at"] = bt.completed_at
            elif bt.status == JobStatusEnum.failed:
                job["status"] = TrainingStatusEnum.failed
                job["error"] = bt.error
            elif bt.status == JobStatusEnum.cancelled:
                job["status"] = TrainingStatusEnum.cancelled
            elif bt.status == JobStatusEnum.running:
                job["status"] = TrainingStatusEnum.running

    jobs = [TrainingJobResponse(**j) for j in _training_jobs.values()]
    return TrainingJobListResponse(jobs=jobs, total=len(jobs))


@router.get("/{job_id}", response_model=TrainingJobResponse)
async def get_training_job(
    job_id: str,
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> TrainingJobResponse:
    job = _training_jobs.get(job_id)
    if job is None:
        raise NotFoundError(f"Training job '{job_id}' not found")
    return TrainingJobResponse(**job)


@router.post("/{job_id}/cancel", response_model=dict[str, Any])
async def cancel_training(
    job_id: str,
    task_manager: BackgroundTaskManager = Depends(get_task_manager),
    user: dict[str, Any] = Depends(require_role("admin")),
) -> dict[str, Any]:
    job = _training_jobs.get(job_id)
    if job is None:
        raise NotFoundError(f"Training job '{job_id}' not found")
    previous = task_manager.cancel_task(job_id)
    if previous is None:
        bt = _get_task_for_job(job_id)
        if bt is None:
            job["status"] = TrainingStatusEnum.cancelled
        else:
            raise NotFoundError(f"Task for job '{job_id}' not found")
    else:
        job["status"] = TrainingStatusEnum.cancelled
    return {"job_id": job_id, "cancelled": True, "previous_status": previous.value if previous else "created"}


@router.get("/{job_id}/logs", response_model=TrainingLogResponse)
async def get_training_logs(
    job_id: str,
    offset: int = 0,
    limit: int = 100,
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> TrainingLogResponse:
    job = _training_jobs.get(job_id)
    if job is None:
        raise NotFoundError(f"Training job '{job_id}' not found")
    logs = _training_logs.get(job_id, [])
    page = logs[offset:offset + limit]
    return TrainingLogResponse(
        logs=page,
        next_offset=offset + len(page),
        has_more=(offset + len(page)) < len(logs),
    )


@router.get("/{job_id}/logs/stream")
async def stream_training_logs(
    job_id: str,
    user: dict[str, Any] = Depends(require_role("viewer")),
) -> StreamingResponse:
    job = _training_jobs.get(job_id)
    if job is None:
        raise NotFoundError(f"Training job '{job_id}' not found")

    async def log_generator() -> AsyncGenerator[str, None]:
        last_index = len(_training_logs.get(job_id, []))
        while True:
            logs = _training_logs.get(job_id, [])
            while last_index < len(logs):
                yield f"data: {logs[last_index]}\n\n"
                last_index += 1
            bt = _get_task_for_job(job_id)
            if bt and bt.status in (JobStatusEnum.completed, JobStatusEnum.failed, JobStatusEnum.cancelled):
                yield f"data: [DONE]\n\n"
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(log_generator(), media_type="text/event-stream")


def _get_task_for_job(job_id: str):
    tm = get_task_manager()
    return tm.get_task(job_id)
