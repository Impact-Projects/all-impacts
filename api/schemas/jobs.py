from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class JobTypeEnum(str, Enum):
    training = "training"
    benchmark = "benchmark"
    inference = "inference"
    plugin = "plugin"
    system = "system"


class JobStatusEnum(str, Enum):
    pending = "pending"
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


class JobPriorityEnum(int, Enum):
    low = 0
    normal = 1
    high = 2
    critical = 3


class JobInfo(BaseModel):
    job_id: str
    job_type: JobTypeEnum
    status: JobStatusEnum
    priority: JobPriorityEnum = JobPriorityEnum.normal
    name: Optional[str] = None
    description: Optional[str] = None
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    scheduled_at: Optional[datetime] = None
    timeout_seconds: Optional[int] = None
    error: Optional[str] = None
    result: Optional[dict[str, Any]] = None
    metadata: Optional[dict[str, Any]] = None


class JobListResponse(BaseModel):
    jobs: list[JobInfo]
    total: int


class JobCancelResponse(BaseModel):
    job_id: str
    cancelled: bool
    previous_status: JobStatusEnum


class JobLogsResponse(BaseModel):
    job_id: str
    logs: list[str]
    next_offset: int
    has_more: bool
    total_lines: int
