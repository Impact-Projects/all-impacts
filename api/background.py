from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import defaultdict
from datetime import datetime
from typing import Any, Callable, Coroutine, Optional

from api.schemas.jobs import JobStatusEnum, JobTypeEnum, JobPriorityEnum, JobInfo

logger = logging.getLogger(__name__)


class BackgroundTask:
    def __init__(
        self,
        job_id: str,
        job_type: JobTypeEnum,
        name: Optional[str] = None,
        priority: JobPriorityEnum = JobPriorityEnum.normal,
        timeout_seconds: Optional[int] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self.job_id = job_id
        self.job_type = job_type
        self.name = name
        self.status = JobStatusEnum.pending
        self.priority = priority
        self.progress = 0.0
        self.created_at = datetime.utcnow()
        self.started_at: Optional[datetime] = None
        self.completed_at: Optional[datetime] = None
        self.timeout_seconds = timeout_seconds
        self.error: Optional[str] = None
        self.result: Optional[dict[str, Any]] = None
        self.metadata = metadata or {}
        self._task: Optional[asyncio.Task[None]] = None
        self._logs: list[str] = []

    def log(self, message: str, level: str = "INFO") -> None:
        timestamp = datetime.utcnow().isoformat()
        entry = f"[{timestamp}] [{level}] {message}"
        self._logs.append(entry)
        logger.info("[%s] %s", self.job_id, message)

    def to_info(self) -> JobInfo:
        return JobInfo(
            job_id=self.job_id,
            job_type=self.job_type,
            status=self.status,
            priority=self.priority,
            name=self.name,
            progress=self.progress,
            created_at=self.created_at,
            started_at=self.started_at,
            completed_at=self.completed_at,
            error=self.error,
            result=self.result,
            metadata=self.metadata,
            timeout_seconds=self.timeout_seconds,
        )

    def get_logs(self, offset: int = 0, limit: int = 100) -> tuple[list[str], int, bool]:
        logs = self._logs[offset:offset + limit]
        next_offset = offset + len(logs)
        has_more = next_offset < len(self._logs)
        return logs, next_offset, has_more


class BackgroundTaskManager:
    def __init__(self, max_concurrent: int = 4) -> None:
        self._tasks: dict[str, BackgroundTask] = {}
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._max_concurrent = max_concurrent

    def create_task(
        self,
        job_type: JobTypeEnum,
        name: Optional[str] = None,
        priority: JobPriorityEnum = JobPriorityEnum.normal,
        timeout_seconds: Optional[int] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> BackgroundTask:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        task = BackgroundTask(
            job_id=job_id,
            job_type=job_type,
            name=name,
            priority=priority,
            timeout_seconds=timeout_seconds,
            metadata=metadata,
        )
        self._tasks[job_id] = task
        return task

    async def run_task(
        self,
        task: BackgroundTask,
        coro_factory: Callable[[BackgroundTask], Coroutine[Any, Any, Any]],
    ) -> None:
        async def _run() -> None:
            task.status = JobStatusEnum.queued
            async with self._semaphore:
                task.status = JobStatusEnum.running
                task.started_at = datetime.utcnow()
                task.log("Task started")
                try:
                    timeout = task.timeout_seconds
                    if timeout:
                        result = await asyncio.wait_for(coro_factory(task), timeout=timeout)
                    else:
                        result = await coro_factory(task)
                    task.result = result if isinstance(result, dict) else {"output": str(result)}
                    task.status = JobStatusEnum.completed
                    task.progress = 1.0
                    task.completed_at = datetime.utcnow()
                    task.log("Task completed successfully")
                except asyncio.TimeoutError:
                    task.status = JobStatusEnum.failed
                    task.error = "Task timed out"
                    task.completed_at = datetime.utcnow()
                    task.log("Task timed out", level="ERROR")
                except Exception as e:
                    task.status = JobStatusEnum.failed
                    task.error = str(e)
                    task.completed_at = datetime.utcnow()
                    task.log(f"Task failed: {e}", level="ERROR")

        task._task = asyncio.create_task(_run())

    def cancel_task(self, job_id: str) -> Optional[JobStatusEnum]:
        task = self._tasks.get(job_id)
        if task is None:
            return None
        previous = task.status
        if task.status in (JobStatusEnum.pending, JobStatusEnum.queued, JobStatusEnum.running):
            task.status = JobStatusEnum.cancelled
            task.completed_at = datetime.utcnow()
            if task._task and not task._task.done():
                task._task.cancel()
            task.log("Task cancelled")
        return previous

    def get_task(self, job_id: str) -> Optional[BackgroundTask]:
        return self._tasks.get(job_id)

    def list_tasks(
        self,
        status: Optional[JobStatusEnum] = None,
        job_type: Optional[JobTypeEnum] = None,
        offset: int = 0,
        limit: int = 100,
    ) -> tuple[list[JobInfo], int]:
        filtered = list(self._tasks.values())
        if status:
            filtered = [t for t in filtered if t.status == status]
        if job_type:
            filtered = [t for t in filtered if t.job_type == job_type]
        filtered.sort(key=lambda t: (t.priority.value, t.created_at), reverse=True)
        total = len(filtered)
        page = filtered[offset:offset + limit]
        return [t.to_info() for t in page], total

    def cleanup_old_tasks(self, max_age_hours: int = 24) -> int:
        cutoff = datetime.utcnow().timestamp() - max_age_hours * 3600
        to_remove = [
            job_id
            for job_id, task in self._tasks.items()
            if task.completed_at and task.completed_at.timestamp() < cutoff
        ]
        for job_id in to_remove:
            del self._tasks[job_id]
        return len(to_remove)


_task_manager: Optional[BackgroundTaskManager] = None


def get_task_manager() -> BackgroundTaskManager:
    global _task_manager
    if _task_manager is None:
        _task_manager = BackgroundTaskManager(max_concurrent=4)
    return _task_manager
