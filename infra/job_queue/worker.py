import logging
import signal
import threading
import time
import traceback
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional

from .job import Job, JobStatus
from .queue import JobQueue

logger = logging.getLogger(__name__)


class TaskHandler(ABC):
    @abstractmethod
    def execute(self, job: Job) -> dict[str, Any]:
        raise NotImplementedError


class CallableTaskHandler(TaskHandler):
    def __init__(self, fn: Callable[[Job], dict[str, Any]]) -> None:
        self._fn = fn

    def execute(self, job: Job) -> dict[str, Any]:
        return self._fn(job)


class WorkerPool:
    def __init__(
        self,
        queue: JobQueue,
        num_workers: int = 2,
        poll_interval: float = 0.5,
    ) -> None:
        self._queue = queue
        self._num_workers = num_workers
        self._poll_interval = poll_interval
        self._handlers: dict[str, TaskHandler] = {}
        self._default_handler: Optional[TaskHandler] = None
        self._running = False
        self._workers: list[threading.Thread] = []
        self._executor = ThreadPoolExecutor(max_workers=num_workers)
        self._active_jobs: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def register_handler(self, job_type: str, handler: TaskHandler) -> None:
        self._handlers[job_type] = handler
        logger.info("Registered handler for job type: %s", job_type)

    def register_function(self, job_type: str, fn: Callable[[Job], dict[str, Any]]) -> None:
        self.register_handler(job_type, CallableTaskHandler(fn))

    def set_default_handler(self, handler: TaskHandler) -> None:
        self._default_handler = handler

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._workers = []
        for i in range(self._num_workers):
            t = threading.Thread(target=self._worker_loop, args=(i,), daemon=True)
            t.start()
            self._workers.append(t)
        logger.info("Worker pool started with %d workers", self._num_workers)

    def stop(self, wait: bool = True) -> None:
        self._running = False
        if wait:
            for t in self._workers:
                t.join(timeout=10)
        self._executor.shutdown(wait=False)
        logger.info("Worker pool stopped")

    def _worker_loop(self, worker_id: int) -> None:
        logger.debug("Worker %d started", worker_id)
        while self._running:
            try:
                job = self._queue.dequeue(timeout=self._poll_interval)
                if job is not None:
                    self._execute_job(job, worker_id)
            except Exception as e:
                logger.error("Worker %d error: %s", worker_id, e)

    def _execute_job(self, job: Job, worker_id: int) -> None:
        event = threading.Event()
        with self._lock:
            self._active_jobs[job.id] = event
        try:
            job.transition(JobStatus.RUNNING)
            handler = self._handlers.get(job.type) or self._default_handler
            if handler is None:
                raise ValueError(f"No handler registered for job type: {job.type}")
            result = handler.execute(job)
            job.set_result(result)
            job.transition(JobStatus.COMPLETED)
            job.set_progress(1.0)
            self._queue.acknowledge(job.id)
        except Exception as e:
            logger.error("Job %s failed: %s", job.id, e)
            job.set_error(f"{e}\n{traceback.format_exc()}")
            if job.can_retry():
                job.transition(JobStatus.FAILED)
                self._queue.requeue(job)
            else:
                job.transition(JobStatus.FAILED)
                self._queue.acknowledge(job.id)
        finally:
            with self._lock:
                self._active_jobs.pop(job.id, None)
            event.set()

    def get_active_jobs(self) -> list[str]:
        with self._lock:
            return list(self._active_jobs.keys())

    def wait_for_job(self, job_id: str, timeout: Optional[float] = None) -> bool:
        with self._lock:
            event = self._active_jobs.get(job_id)
        if event is None:
            return True
        return event.wait(timeout=timeout)

    def get_queue_length(self) -> int:
        return self._queue.length()
