import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from uuid import uuid4


class JobStatus(str, Enum):
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobType(str, Enum):
    TRAINING = "training"
    BENCHMARK = "benchmark"
    BATCH_INFER = "batch_infer"
    CUSTOM = "custom"


VALID_TRANSITIONS: dict[JobStatus, set[JobStatus]] = {
    JobStatus.PENDING: {JobStatus.QUEUED, JobStatus.CANCELLED},
    JobStatus.QUEUED: {JobStatus.RUNNING, JobStatus.CANCELLED},
    JobStatus.RUNNING: {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED},
    JobStatus.COMPLETED: set(),
    JobStatus.FAILED: {JobStatus.QUEUED},
    JobStatus.CANCELLED: set(),
}


class LogEntry:
    def __init__(self, level: str, message: str, timestamp: Optional[str] = None) -> None:
        self.level = level
        self.message = message
        self.timestamp = timestamp or datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, str]:
        return {"level": self.level, "message": self.message, "timestamp": self.timestamp}

    @classmethod
    def from_dict(cls, data: dict[str, str]) -> "LogEntry":
        return cls(data["level"], data["message"], data.get("timestamp"))


class Job:
    def __init__(
        self,
        job_type: str,
        params: Optional[dict[str, Any]] = None,
        job_id: Optional[str] = None,
        status: Optional[str] = None,
        priority: int = 0,
        max_retries: int = 3,
        timeout_seconds: Optional[int] = None,
    ) -> None:
        self.id = job_id or str(uuid4())
        self.type = job_type
        self.status = JobStatus(status) if status else JobStatus.PENDING
        self.params = params or {}
        self.result: dict[str, Any] = {}
        self.error: str = ""
        self.progress: float = 0.0
        self.priority = priority
        self.max_retries = max_retries
        self.retry_count = 0
        self.timeout_seconds = timeout_seconds
        self.created_at = datetime.now(timezone.utc)
        self.started_at: Optional[datetime] = None
        self.completed_at: Optional[datetime] = None
        self.logs: list[LogEntry] = []

    def transition(self, new_status: JobStatus) -> None:
        current = JobStatus(self.status)
        if new_status not in VALID_TRANSITIONS.get(current, set()):
            raise ValueError(f"Invalid transition: {self.status} -> {new_status.value}")
        old = self.status
        self.status = new_status
        if new_status == JobStatus.RUNNING:
            self.started_at = datetime.now(timezone.utc)
        elif new_status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
            self.completed_at = datetime.now(timezone.utc)
        self.add_log("info", f"Status changed: {old} -> {new_status.value}")

    def set_progress(self, value: float) -> None:
        self.progress = max(0.0, min(1.0, value))
        self.add_log("debug", f"Progress: {self.progress:.1%}")

    def set_result(self, result: dict[str, Any]) -> None:
        self.result = result
        self.add_log("info", "Result set")

    def set_error(self, error: str) -> None:
        self.error = error
        self.add_log("error", f"Error: {error}")

    def add_log(self, level: str, message: str) -> None:
        self.logs.append(LogEntry(level, message))

    def can_retry(self) -> bool:
        return self.retry_count < self.max_retries

    def is_terminal(self) -> bool:
        return self.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "status": self.status.value if isinstance(self.status, JobStatus) else self.status,
            "progress": self.progress,
            "params": self.params,
            "result": self.result,
            "error": self.error,
            "priority": self.priority,
            "max_retries": self.max_retries,
            "retry_count": self.retry_count,
            "timeout_seconds": self.timeout_seconds,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "logs": [log.to_dict() for log in self.logs],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Job":
        job = cls(
            job_type=data["type"],
            params=data.get("params"),
            job_id=data.get("id"),
            status=data.get("status", "pending"),
            priority=data.get("priority", 0),
            max_retries=data.get("max_retries", 3),
            timeout_seconds=data.get("timeout_seconds"),
        )
        job.progress = data.get("progress", 0.0)
        job.result = data.get("result", {})
        job.error = data.get("error", "")
        job.retry_count = data.get("retry_count", 0)
        if "created_at" in data:
            job.created_at = datetime.fromisoformat(data["created_at"])
        if "started_at" in data and data["started_at"]:
            job.started_at = datetime.fromisoformat(data["started_at"])
        if "completed_at" in data and data["completed_at"]:
            job.completed_at = datetime.fromisoformat(data["completed_at"])
        job.logs = [LogEntry.from_dict(log) for log in data.get("logs", [])]
        return job

    def serialize(self) -> str:
        return json.dumps(self.to_dict(), default=str)

    @classmethod
    def deserialize(cls, data: str) -> "Job":
        return cls.from_dict(json.loads(data))
