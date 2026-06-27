import json
import logging
import queue as std_queue
import threading
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Optional

from .job import Job, JobStatus

logger = logging.getLogger(__name__)


class QueueBackend(ABC):
    @abstractmethod
    def enqueue(self, job: Job) -> None:
        raise NotImplementedError

    @abstractmethod
    def dequeue(self, timeout: Optional[float] = None) -> Optional[Job]:
        raise NotImplementedError

    @abstractmethod
    def acknowledge(self, job_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def requeue(self, job: Job) -> None:
        raise NotImplementedError

    @abstractmethod
    def length(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> None:
        raise NotImplementedError


class InProcessBackend(QueueBackend):
    def __init__(self) -> None:
        self._queue: std_queue.PriorityQueue[tuple[int, int, Job]] = std_queue.PriorityQueue()
        self._counter = 0
        self._lock = threading.Lock()

    def enqueue(self, job: Job) -> None:
        with self._lock:
            self._counter += 1
            priority = -job.priority
            self._queue.put((priority, self._counter, job))

    def dequeue(self, timeout: Optional[float] = None) -> Optional[Job]:
        try:
            _, _, job = self._queue.get(timeout=timeout or 0.1)
            return job
        except std_queue.Empty:
            return None

    def acknowledge(self, job_id: str) -> None:
        pass

    def requeue(self, job: Job) -> None:
        job.retry_count += 1
        self.enqueue(job)

    def length(self) -> int:
        return self._queue.qsize()

    def clear(self) -> None:
        with self._lock:
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except std_queue.Empty:
                    break


class RedisBackend(QueueBackend):
    def __init__(self, redis_url: str = "redis://localhost:6379/0", queue_name: str = "job_queue") -> None:
        import redis as redis_lib
        self._client = redis_lib.from_url(redis_url)
        self._queue_name = queue_name
        self._processing_set = f"{queue_name}:processing"

    def enqueue(self, job: Job) -> None:
        data = job.serialize()
        score = -job.priority
        self._client.zadd(self._queue_name, {data: score})

    def dequeue(self, timeout: Optional[float] = None) -> Optional[Job]:
        now = time.time()
        results = self._client.zpopmin(self._queue_name)
        if not results:
            return None
        data, _ = results[0]
        job = Job.deserialize(data)
        self._client.hset(self._processing_set, job.id, data)
        job.started_at = datetime.now(timezone.utc)
        return job

    def acknowledge(self, job_id: str) -> None:
        self._client.hdel(self._processing_set, job_id)

    def requeue(self, job: Job) -> None:
        job.retry_count += 1
        self.acknowledge(job.id)
        self.enqueue(job)

    def length(self) -> int:
        return self._client.zcard(self._queue_name)

    def clear(self) -> None:
        self._client.delete(self._queue_name)
        self._client.delete(self._processing_set)


class JobQueue:
    def __init__(self, backend: Optional[QueueBackend] = None) -> None:
        self._backend = backend or InProcessBackend()
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    @property
    def backend(self) -> QueueBackend:
        return self._backend

    def enqueue(self, job: Job) -> Job:
        job.transition(JobStatus.QUEUED)
        with self._lock:
            self._jobs[job.id] = job
        self._backend.enqueue(job)
        logger.info("Enqueued job %s (%s)", job.id, job.type)
        return job

    def dequeue(self, timeout: Optional[float] = None) -> Optional[Job]:
        job = self._backend.dequeue(timeout=timeout)
        if job is not None:
            with self._lock:
                self._jobs[job.id] = job
        return job

    def acknowledge(self, job_id: str) -> None:
        self._backend.acknowledge(job_id)

    def requeue(self, job: Job) -> None:
        self._backend.requeue(job)
        with self._lock:
            self._jobs[job.id] = job
        logger.info("Requeued job %s (retry %d/%d)", job.id, job.retry_count, job.max_retries)

    def get_job(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(
        self,
        status: Optional[str] = None,
        job_type: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Job]:
        with self._lock:
            jobs = list(self._jobs.values())
        if status:
            jobs = [j for j in jobs if j.status.value == status or j.status == status]
        if job_type:
            jobs = [j for j in jobs if j.type == job_type]
        jobs.sort(key=lambda j: (j.priority, j.created_at), reverse=True)
        return jobs[offset : offset + limit]

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            return False
        if job.is_terminal():
            return False
        try:
            job.transition(JobStatus.CANCELLED)
            return True
        except ValueError:
            return False

    def length(self) -> int:
        return self._backend.length()

    def clear(self) -> None:
        self._backend.clear()
        with self._lock:
            self._jobs.clear()
