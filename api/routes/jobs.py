from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncGenerator, Optional

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from api.background import BackgroundTaskManager, get_task_manager
from api.deps import get_optional_user, require_role
from api.middleware.error_handler import NotFoundError
from api.schemas.jobs import (
    JobCancelResponse,
    JobInfo,
    JobListResponse,
    JobLogsResponse,
    JobStatusEnum,
    JobTypeEnum,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/jobs", tags=["Jobs"])


@router.get("", response_model=JobListResponse)
async def list_jobs(
    status: Optional[JobStatusEnum] = None,
    job_type: Optional[JobTypeEnum] = None,
    offset: int = 0,
    limit: int = 100,
    task_manager: BackgroundTaskManager = Depends(get_task_manager),
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> JobListResponse:
    jobs, total = task_manager.list_tasks(
        status=status,
        job_type=job_type,
        offset=offset,
        limit=limit,
    )
    return JobListResponse(jobs=jobs, total=total)


@router.get("/{job_id}", response_model=JobInfo)
async def get_job(
    job_id: str,
    task_manager: BackgroundTaskManager = Depends(get_task_manager),
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> JobInfo:
    task = task_manager.get_task(job_id)
    if task is None:
        raise NotFoundError(f"Job '{job_id}' not found")
    return task.to_info()


@router.post("/{job_id}/cancel", response_model=JobCancelResponse)
async def cancel_job(
    job_id: str,
    task_manager: BackgroundTaskManager = Depends(get_task_manager),
    user: dict[str, Any] = Depends(require_role("admin")),
) -> JobCancelResponse:
    task = task_manager.get_task(job_id)
    if task is None:
        raise NotFoundError(f"Job '{job_id}' not found")
    previous = task_manager.cancel_task(job_id)
    if previous is None:
        previous = task.status
    return JobCancelResponse(
        job_id=job_id,
        cancelled=True,
        previous_status=previous,
    )


@router.get("/{job_id}/logs", response_model=JobLogsResponse)
async def get_job_logs(
    job_id: str,
    offset: int = 0,
    limit: int = 100,
    task_manager: BackgroundTaskManager = Depends(get_task_manager),
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> JobLogsResponse:
    task = task_manager.get_task(job_id)
    if task is None:
        raise NotFoundError(f"Job '{job_id}' not found")
    logs, next_offset, has_more = task.get_logs(offset=offset, limit=limit)
    return JobLogsResponse(
        job_id=job_id,
        logs=logs,
        next_offset=next_offset,
        has_more=has_more,
        total_lines=len(task._logs),
    )


@router.get("/{job_id}/logs/stream")
async def stream_job_logs(
    job_id: str,
    task_manager: BackgroundTaskManager = Depends(get_task_manager),
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> StreamingResponse:
    task = task_manager.get_task(job_id)
    if task is None:
        raise NotFoundError(f"Job '{job_id}' not found")

    async def log_generator() -> AsyncGenerator[str, None]:
        last_index = 0
        while True:
            logs, _, _ = task.get_logs(offset=last_index, limit=100)
            for log_entry in logs:
                yield f"data: {log_entry}\n\n"
                last_index += 1
            if task.status in (
                JobStatusEnum.completed,
                JobStatusEnum.failed,
                JobStatusEnum.cancelled,
            ):
                yield "data: [DONE]\n\n"
                break
            await asyncio.sleep(0.5)

    return StreamingResponse(log_generator(), media_type="text/event-stream")
