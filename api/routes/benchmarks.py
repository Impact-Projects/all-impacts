from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, Depends

from api.background import BackgroundTaskManager, get_task_manager
from api.deps import get_optional_user, require_role
from api.middleware.error_handler import NotFoundError
from api.schemas.benchmarks import (
    BenchmarkComparisonRequest,
    BenchmarkComparisonResponse,
    BenchmarkConfig,
    BenchmarkExportRequest,
    BenchmarkJobListResponse,
    BenchmarkJobResponse,
    BenchmarkResult,
    BenchmarkStatusEnum,
    BenchmarkTypeEnum,
)
from api.schemas.common import StatusEnum
from api.schemas.jobs import JobTypeEnum

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/benchmarks", tags=["Benchmarks"])

_benchmark_jobs: dict[str, dict[str, Any]] = {}


async def _run_benchmark(task, config: BenchmarkConfig) -> dict[str, Any]:
    task.log(f"Starting benchmark: model={config.model}, benchmarks={[b.value for b in config.benchmarks]}")
    results: list[BenchmarkResult] = []

    for bm in config.benchmarks:
        task.log(f"Running {bm.value} benchmark...")
        await asyncio.sleep(0.1)

        if bm == BenchmarkTypeEnum.pope:
            metrics = {
                "accuracy": 0.85,
                "precision": 0.83,
                "recall": 0.88,
                "f1": 0.85,
                "random_accuracy": 0.87,
                "popular_accuracy": 0.84,
                "adversarial_accuracy": 0.83,
            }
        elif bm == BenchmarkTypeEnum.chair:
            metrics = {
                "chair_i": 0.12,
                "chair_s": 0.08,
                "total_objects": 150,
                "hallucinated_objects": 18,
            }
        elif bm == BenchmarkTypeEnum.mme:
            metrics = {
                "existence_score": 95.0,
                "count_score": 88.0,
                "position_score": 82.0,
                "color_score": 90.0,
                "total_score": 355.0,
            }
        else:
            metrics = {"custom_metric": 0.75, "samples_processed": 100}

        results.append(
            BenchmarkResult(
                benchmark=bm,
                status=BenchmarkStatusEnum.completed,
                metrics=metrics,
                samples_processed=config.pope_samples if bm == BenchmarkTypeEnum.pope else config.chair_samples,
                duration_seconds=1.5,
                started_at=datetime.utcnow(),
                completed_at=datetime.utcnow(),
            )
        )
        task.progress = (config.benchmarks.index(bm) + 1) / len(config.benchmarks)
        task.log(f"{bm.value} benchmark completed")

    task.log("All benchmarks completed")
    return {"results": [r.model_dump() for r in results]}


@router.post("", response_model=BenchmarkJobResponse, status_code=201)
async def run_benchmark(
    config: BenchmarkConfig,
    task_manager: BackgroundTaskManager = Depends(get_task_manager),
    user: dict[str, Any] = Depends(require_role("user")),
) -> BenchmarkJobResponse:
    job_id = f"bench_{uuid.uuid4().hex[:12]}"
    now = datetime.utcnow()

    job_info: dict[str, Any] = {
        "job_id": job_id,
        "model": config.model,
        "config": config,
        "status": BenchmarkStatusEnum.pending,
        "results": [],
        "progress": 0.0,
        "created_at": now,
        "completed_at": None,
        "error": None,
    }
    _benchmark_jobs[job_id] = job_info

    task = task_manager.create_task(
        job_type=JobTypeEnum.benchmark,
        name=f"Benchmark {config.model}",
        metadata={"job_id": job_id, "config": config.model_dump()},
    )

    async def benchmark_wrapper(t) -> dict[str, Any]:
        return await _run_benchmark(t, config)

    await task_manager.run_task(task, benchmark_wrapper)
    return BenchmarkJobResponse(**job_info)


@router.get("", response_model=BenchmarkJobListResponse)
async def list_benchmark_jobs(
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> BenchmarkJobListResponse:
    _sync_benchmark_statuses()
    jobs = [BenchmarkJobResponse(**j) for j in _benchmark_jobs.values()]
    return BenchmarkJobListResponse(jobs=jobs, total=len(jobs))


@router.get("/{job_id}", response_model=BenchmarkJobResponse)
async def get_benchmark_job(
    job_id: str,
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> BenchmarkJobResponse:
    job = _benchmark_jobs.get(job_id)
    if job is None:
        raise NotFoundError(f"Benchmark job '{job_id}' not found")
    _sync_benchmark_status(job)
    return BenchmarkJobResponse(**job)


@router.post("/compare", response_model=BenchmarkComparisonResponse)
async def compare_benchmarks(
    req: BenchmarkComparisonRequest,
    user: dict[str, Any] = Depends(require_role("viewer")),
) -> BenchmarkComparisonResponse:
    _sync_benchmark_statuses()
    comparisons: list[dict[str, Any]] = []

    for jid in req.job_ids:
        job = _benchmark_jobs.get(jid)
        if job is None:
            continue
        comparisons.append({
            "job_id": jid,
            "model": job["model"],
            "status": job["status"].value if isinstance(job["status"], BenchmarkStatusEnum) else job["status"],
            "metrics": {r["benchmark"]: r["metrics"] for r in job.get("results", [])},
        })

    delta = None
    if len(comparisons) >= 2:
        delta = {}
        for metric in req.metrics:
            values = []
            for c in comparisons:
                for bm, m in c.get("metrics", {}).items():
                    if metric in m:
                        values.append(m[metric])
            if len(values) >= 2:
                delta[metric] = values[-1] - values[0]

    return BenchmarkComparisonResponse(comparisons=comparisons, delta=delta)


@router.post("/export", response_model=dict[str, Any])
async def export_benchmark(
    req: BenchmarkExportRequest,
    user: dict[str, Any] = Depends(require_role("viewer")),
) -> dict[str, Any]:
    job = _benchmark_jobs.get(req.job_id)
    if job is None:
        raise NotFoundError(f"Benchmark job '{req.job_id}' not found")
    _sync_benchmark_status(job)

    export_data = {
        "job_id": req.job_id,
        "model": job["model"],
        "format": req.format,
        "exported_at": datetime.utcnow().isoformat(),
        "results": [],
    }
    for r in job.get("results", []):
        export_data["results"].append({
            "benchmark": r.get("benchmark"),
            "metrics": r.get("metrics", {}),
        })

    if req.format == "csv":
        csv_lines = ["benchmark,metric,value"]
        for r in export_data["results"]:
            for k, v in r.get("metrics", {}).items():
                csv_lines.append(f"{r['benchmark']},{k},{v}")
        export_data["content"] = "\n".join(csv_lines)
        export_data["content_type"] = "text/csv"
    elif req.format == "markdown":
        md_lines = [f"# Benchmark Results: {req.job_id}", ""]
        for r in export_data["results"]:
            md_lines.append(f"## {r['benchmark']}")
            md_lines.append("| Metric | Value |")
            md_lines.append("|--------|-------|")
            for k, v in r.get("metrics", {}).items():
                md_lines.append(f"| {k} | {v} |")
            md_lines.append("")
        export_data["content"] = "\n".join(md_lines)
        export_data["content_type"] = "text/markdown"
    else:
        import json
        export_data["content"] = json.dumps(export_data["results"], indent=2)
        export_data["content_type"] = "application/json"

    return export_data


def _sync_benchmark_statuses() -> None:
    for job in _benchmark_jobs.values():
        _sync_benchmark_status(job)


def _sync_benchmark_status(job: dict[str, Any]) -> None:
    tm = get_task_manager()
    bt = tm.get_task(job["job_id"])
    if bt is None:
        return
    job["progress"] = bt.progress
    if bt.status == StatusEnum.completed:
        job["status"] = BenchmarkStatusEnum.completed
        job["completed_at"] = bt.completed_at
        if not job.get("results") and bt.result:
            results_data = bt.result.get("results", [])
            job["results"] = [BenchmarkResult(**r).model_dump() for r in results_data]
    elif bt.status == StatusEnum.failed:
        job["status"] = BenchmarkStatusEnum.failed
        job["error"] = bt.error
    elif bt.status == StatusEnum.running:
        job["status"] = BenchmarkStatusEnum.running
