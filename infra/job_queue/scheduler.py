import logging
import threading
import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from .job import Job, JobType
from .queue import JobQueue

logger = logging.getLogger(__name__)


class ScheduledJob:
    def __init__(
        self,
        schedule_id: str,
        job_type: str,
        params: Optional[dict[str, Any]] = None,
        cron_expr: Optional[str] = None,
        interval_seconds: Optional[int] = None,
        max_runs: Optional[int] = None,
    ) -> None:
        self.schedule_id = schedule_id
        self.job_type = job_type
        self.params = params or {}
        self.cron_expr = cron_expr
        self.interval_seconds = interval_seconds
        self.max_runs = max_runs
        self.run_count = 0
        self.enabled = True
        self.last_run: Optional[datetime] = None
        self.next_run: Optional[datetime] = None

    def should_run(self) -> bool:
        if not self.enabled:
            return False
        if self.max_runs is not None and self.run_count >= self.max_runs:
            return False
        if self.next_run is None:
            return True
        return datetime.now(timezone.utc) >= self.next_run

    def mark_run(self) -> None:
        self.run_count += 1
        self.last_run = datetime.now(timezone.utc)
        if self.interval_seconds is not None:
            from datetime import timedelta
            self.next_run = self.last_run + timedelta(seconds=self.interval_seconds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schedule_id": self.schedule_id,
            "job_type": self.job_type,
            "params": self.params,
            "cron_expr": self.cron_expr,
            "interval_seconds": self.interval_seconds,
            "max_runs": self.max_runs,
            "run_count": self.run_count,
            "enabled": self.enabled,
            "last_run": self.last_run.isoformat() if self.last_run else None,
            "next_run": self.next_run.isoformat() if self.next_run else None,
        }


class JobScheduler:
    def __init__(self, queue: JobQueue) -> None:
        self._queue = queue
        self._schedules: dict[str, ScheduledJob] = {}
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def add_schedule(
        self,
        schedule_id: str,
        job_type: str,
        params: Optional[dict[str, Any]] = None,
        cron_expr: Optional[str] = None,
        interval_seconds: Optional[int] = None,
        max_runs: Optional[int] = None,
    ) -> ScheduledJob:
        if cron_expr is None and interval_seconds is None:
            raise ValueError("Must specify cron_expr or interval_seconds")
        sjob = ScheduledJob(
            schedule_id=schedule_id,
            job_type=job_type,
            params=params,
            cron_expr=cron_expr,
            interval_seconds=interval_seconds,
            max_runs=max_runs,
        )
        with self._lock:
            self._schedules[schedule_id] = sjob
        logger.info("Added scheduled job %s (type=%s)", schedule_id, job_type)
        return sjob

    def remove_schedule(self, schedule_id: str) -> bool:
        with self._lock:
            if schedule_id in self._schedules:
                del self._schedules[schedule_id]
                return True
            return False

    def get_schedule(self, schedule_id: str) -> Optional[ScheduledJob]:
        with self._lock:
            return self._schedules.get(schedule_id)

    def list_schedules(self) -> list[ScheduledJob]:
        with self._lock:
            return list(self._schedules.values())

    def enable_schedule(self, schedule_id: str) -> bool:
        with self._lock:
            sjob = self._schedules.get(schedule_id)
            if sjob is None:
                return False
            sjob.enabled = True
            return True

    def disable_schedule(self, schedule_id: str) -> bool:
        with self._lock:
            sjob = self._schedules.get(schedule_id)
            if sjob is None:
                return False
            sjob.enabled = False
            return True

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        logger.info("Scheduler started")

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5)
        logger.info("Scheduler stopped")

    def _run_loop(self) -> None:
        while self._running:
            try:
                self._tick()
            except Exception as e:
                logger.error("Scheduler tick error: %s", e)
            time.sleep(1)

    def _tick(self) -> None:
        with self._lock:
            schedules = list(self._schedules.values())
        for sjob in schedules:
            if sjob.should_run():
                job = Job(job_type=sjob.job_type, params=sjob.params)
                self._queue.enqueue(job)
                sjob.mark_run()
                logger.debug(
                    "Scheduled job %s created job %s (run %d/%s)",
                    sjob.schedule_id, job.id, sjob.run_count,
                    sjob.max_runs or "unlimited",
                )
