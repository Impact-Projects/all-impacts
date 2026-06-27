import json
import time
from datetime import datetime, timezone

import pytest

from tests.common.infra.job_queue.job import Job, JobStatus, JobType, LogEntry, VALID_TRANSITIONS
from tests.common.infra.job_queue.queue import JobQueue, InProcessBackend, RedisBackend
from tests.common.infra.job_queue.scheduler import JobScheduler, ScheduledJob
from tests.common.infra.job_queue.worker import WorkerPool, CallableTaskHandler


@pytest.fixture
def job():
    return Job(job_type="training", params={"epochs": 10}, priority=1)


@pytest.fixture
def queue():
    return JobQueue()


@pytest.fixture
def scheduler(queue):
    return JobScheduler(queue)


class TestJob:
    def test_create_job(self):
        j = Job(job_type="benchmark", params={"bench": "pope"})
        assert j.status == JobStatus.PENDING
        assert j.type == "benchmark"
        assert j.params == {"bench": "pope"}
        assert j.progress == 0.0
        assert j.id is not None

    def test_job_id_generation(self):
        j1 = Job("training")
        j2 = Job("training")
        assert j1.id != j2.id

    def test_transition_pending_to_queued(self, job):
        job.transition(JobStatus.QUEUED)
        assert job.status == JobStatus.QUEUED

    def test_transition_queued_to_running(self, job):
        job.transition(JobStatus.QUEUED)
        job.transition(JobStatus.RUNNING)
        assert job.status == JobStatus.RUNNING
        assert job.started_at is not None

    def test_transition_running_to_completed(self, job):
        job.transition(JobStatus.QUEUED)
        job.transition(JobStatus.RUNNING)
        job.transition(JobStatus.COMPLETED)
        assert job.status == JobStatus.COMPLETED
        assert job.completed_at is not None

    def test_transition_running_to_failed(self, job):
        job.transition(JobStatus.QUEUED)
        job.transition(JobStatus.RUNNING)
        job.transition(JobStatus.FAILED)
        assert job.status == JobStatus.FAILED

    def test_transition_running_to_cancelled(self, job):
        job.transition(JobStatus.QUEUED)
        job.transition(JobStatus.RUNNING)
        job.transition(JobStatus.CANCELLED)
        assert job.status == JobStatus.CANCELLED

    def test_transition_cancelled_from_pending(self, job):
        job.transition(JobStatus.CANCELLED)
        assert job.status == JobStatus.CANCELLED

    def test_invalid_transition(self, job):
        job.transition(JobStatus.QUEUED)
        job.transition(JobStatus.RUNNING)
        job.transition(JobStatus.COMPLETED)
        with pytest.raises(ValueError):
            job.transition(JobStatus.RUNNING)

    def test_invalid_transition_pending_to_running(self, job):
        with pytest.raises(ValueError):
            job.transition(JobStatus.RUNNING)

    def test_retry_allowed(self, job):
        assert job.can_retry() is True
        job.retry_count = 3
        assert job.can_retry() is False

    def test_is_terminal(self, job):
        assert job.is_terminal() is False
        job.transition(JobStatus.CANCELLED)
        assert job.is_terminal() is True

    def test_set_progress(self, job):
        job.set_progress(0.5)
        assert job.progress == 0.5
        job.set_progress(1.5)
        assert job.progress == 1.0
        job.set_progress(-0.5)
        assert job.progress == 0.0

    def test_set_result(self, job):
        job.set_result({"accuracy": 0.95})
        assert job.result == {"accuracy": 0.95}

    def test_set_error(self, job):
        job.set_error("Something went wrong")
        assert job.error == "Something went wrong"

    def test_add_log(self, job):
        job.add_log("info", "Job started")
        job.add_log("debug", "Processing")
        assert len(job.logs) == 2
        assert job.logs[0].level == "info"
        assert job.logs[1].message == "Processing"

    def test_to_dict(self, job):
        job.transition(JobStatus.QUEUED)
        d = job.to_dict()
        assert d["id"] == job.id
        assert d["type"] == "training"
        assert d["status"] == "queued"
        assert d["progress"] == 0.0
        assert "created_at" in d
        assert "logs" in d

    def test_from_dict(self):
        original = Job(job_type="benchmark", params={"bench": "pope"}, priority=2)
        original.transition(JobStatus.QUEUED)
        original.set_progress(0.3)
        original.add_log("info", "test")
        d = original.to_dict()
        restored = Job.from_dict(d)
        assert restored.id == original.id
        assert restored.type == original.type
        assert restored.priority == original.priority
        assert restored.progress == original.progress
        assert len(restored.logs) == 2

    def test_serialize_deserialize(self, job):
        job.transition(JobStatus.QUEUED)
        s = job.serialize()
        restored = Job.deserialize(s)
        assert restored.id == job.id
        assert restored.type == job.type
        assert restored.status == job.status

    def test_log_entry(self):
        log = LogEntry("info", "test message")
        d = log.to_dict()
        assert d["level"] == "info"
        assert d["message"] == "test message"
        restored = LogEntry.from_dict(d)
        assert restored.message == "test message"


class TestJobQueue:
    def test_enqueue(self, queue):
        j = Job("training")
        queue.enqueue(j)
        assert queue.length() == 1

    def test_dequeue(self, queue):
        j = Job("training")
        queue.enqueue(j)
        dequeued = queue.dequeue(timeout=1.0)
        assert dequeued is not None
        assert dequeued.id == j.id

    def test_get_job(self, queue):
        j = Job("training")
        queue.enqueue(j)
        fetched = queue.get_job(j.id)
        assert fetched is not None
        assert fetched.id == j.id

    def test_get_job_not_found(self, queue):
        assert queue.get_job("nonexistent") is None

    def test_list_jobs(self, queue):
        j1 = Job("training")
        j2 = Job("benchmark")
        j3 = Job("batch_infer")
        queue.enqueue(j1)
        queue.enqueue(j2)
        queue.enqueue(j3)
        jobs = queue.list_jobs()
        assert len(jobs) == 3

    def test_list_jobs_by_status(self, queue):
        j = Job("training")
        queue.enqueue(j)
        jobs = queue.list_jobs(status="queued")
        assert len(jobs) == 1
        jobs = queue.list_jobs(status="completed")
        assert len(jobs) == 0

    def test_list_jobs_by_type(self, queue):
        queue.enqueue(Job("training"))
        queue.enqueue(Job("benchmark"))
        training = queue.list_jobs(job_type="training")
        assert len(training) == 1

    def test_list_jobs_with_limit(self, queue):
        for _ in range(10):
            queue.enqueue(Job("training"))
        jobs = queue.list_jobs(limit=3)
        assert len(jobs) == 3

    def test_cancel_job(self, queue):
        j = Job("training")
        queue.enqueue(j)
        assert queue.cancel_job(j.id) is True
        assert queue.get_job(j.id).status == JobStatus.CANCELLED

    def test_cancel_terminal_job(self, queue):
        j = Job("training")
        queue.enqueue(j)
        queue.get_job(j.id).transition(JobStatus.COMPLETED)
        assert queue.cancel_job(j.id) is False

    def test_cancel_nonexistent(self, queue):
        assert queue.cancel_job("nonexist") is False

    def test_clear(self, queue):
        queue.enqueue(Job("t"))
        queue.enqueue(Job("b"))
        queue.clear()
        assert queue.length() == 0

    def test_priority_ordering(self, queue):
        low = Job("training", priority=0)
        high = Job("training", priority=10)
        queue.enqueue(low)
        queue.enqueue(high)
        first = queue.dequeue(timeout=1.0)
        assert first.priority == 10

    def test_requeue(self, queue):
        j = Job("training")
        queue.enqueue(j)
        dequeued = queue.dequeue(timeout=1.0)
        queue.requeue(dequeued)
        assert dequeued.retry_count == 1

    def test_acknowledge(self, queue):
        j = Job("training")
        queue.enqueue(j)
        dequeued = queue.dequeue(timeout=1.0)
        queue.acknowledge(dequeued.id)

    def test_in_process_backend_clear(self):
        backend = InProcessBackend()
        backend.enqueue(Job("t"))
        backend.clear()
        assert backend.length() == 0


class TestJobScheduler:
    def test_add_schedule_interval(self, scheduler):
        sj = scheduler.add_schedule("sched1", "training", interval_seconds=60)
        assert sj.schedule_id == "sched1"
        assert sj.interval_seconds == 60

    def test_add_schedule_no_interval_or_cron(self, scheduler):
        with pytest.raises(ValueError):
            scheduler.add_schedule("bad", "training")

    def test_remove_schedule(self, scheduler):
        scheduler.add_schedule("s1", "training", interval_seconds=10)
        assert scheduler.remove_schedule("s1") is True
        assert scheduler.remove_schedule("s1") is False

    def test_get_schedule(self, scheduler):
        scheduler.add_schedule("s1", "training", interval_seconds=10)
        s = scheduler.get_schedule("s1")
        assert s is not None
        assert s.schedule_id == "s1"

    def test_list_schedules(self, scheduler):
        scheduler.add_schedule("s1", "t", interval_seconds=10)
        scheduler.add_schedule("s2", "b", interval_seconds=20)
        assert len(scheduler.list_schedules()) == 2

    def test_enable_disable(self, scheduler):
        scheduler.add_schedule("s1", "t", interval_seconds=10)
        assert scheduler.disable_schedule("s1") is True
        s = scheduler.get_schedule("s1")
        assert s.enabled is False
        assert scheduler.enable_schedule("s1") is True
        assert s.enabled is True

    def test_scheduled_job_should_run(self):
        sj = ScheduledJob("s1", "training", interval_seconds=10)
        assert sj.should_run() is True
        sj.mark_run()
        assert sj.run_count == 1
        assert sj.last_run is not None

    def test_scheduled_job_max_runs(self):
        sj = ScheduledJob("s1", "training", interval_seconds=10, max_runs=2)
        sj.mark_run()
        sj.mark_run()
        assert sj.should_run() is False

    def test_scheduled_job_disabled(self):
        sj = ScheduledJob("s1", "t", interval_seconds=10)
        sj.enabled = False
        assert sj.should_run() is False

    def test_scheduler_tick_creates_job(self, scheduler):
        scheduler.add_schedule("s1", "training", interval_seconds=1)
        scheduler._tick()
        jobs = scheduler._queue.list_jobs()
        assert len(jobs) == 1
        scheduler._tick()
        jobs_after = scheduler._queue.list_jobs()
        assert len(jobs_after) == 1

    def test_scheduler_start_stop(self, scheduler):
        scheduler.start()
        assert scheduler._running is True
        scheduler.stop()
        assert scheduler._running is False

    def test_scheduled_job_to_dict(self):
        sj = ScheduledJob("s1", "t", interval_seconds=10)
        d = sj.to_dict()
        assert d["schedule_id"] == "s1"
        assert d["enabled"] is True


class TestWorkerPool:
    def test_register_handler(self, queue):
        pool = WorkerPool(queue, num_workers=1)
        handler = CallableTaskHandler(lambda j: {"result": "ok"})
        pool.register_handler("training", handler)
        pool.start()
        pool.stop()

    def test_register_function(self, queue):
        pool = WorkerPool(queue, num_workers=1)
        def handler(job):
            return {"processed": True}
        pool.register_function("training", handler)
        pool.start()
        pool.stop()

    def test_execute_job_success(self, queue):
        pool = WorkerPool(queue, num_workers=1)
        results = []
        def handler(job):
            results.append("done")
            return {"ok": True}
        pool.register_function("training", handler)
        j = Job("training")
        queue.enqueue(j)
        pool.start()
        time.sleep(0.3)
        assert len(results) == 1
        assert j.status == JobStatus.COMPLETED
        pool.stop()

    def test_execute_job_failure_with_retry(self, queue):
        pool = WorkerPool(queue, num_workers=1, poll_interval=0.1)
        attempts = []
        def handler(job):
            attempts.append(1)
            raise ValueError("fail")
        pool.register_function("training", handler)
        j = Job("training")
        queue.enqueue(j)
        pool.start()
        time.sleep(0.5)
        assert len(attempts) >= 1
        pool.stop(wait=False)

    def test_get_active_jobs(self, queue):
        pool = WorkerPool(queue, num_workers=1)
        assert pool.get_active_jobs() == []
        pool.start()
        pool.stop()

    def test_wait_for_job(self, queue):
        pool = WorkerPool(queue, num_workers=1, poll_interval=0.05)
        def handler(job):
            import time
            time.sleep(0.1)
            return {"ok": True}
        pool.register_function("training", handler)
        j = Job("training")
        queue.enqueue(j)
        pool.start()
        assert pool.wait_for_job(j.id, timeout=2.0) is True
        pool.stop()
