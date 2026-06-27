from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.middleware.error_handler import ErrorHandlingMiddleware
from api.middleware.logging_mw import RequestLoggingMiddleware
from api.middleware.rate_limit import RateLimitMiddleware
from api.routes import auth, benchmarks, datasets, inference, jobs, models, plugins, training
from api.schemas.common import HealthResponse

logger = logging.getLogger(__name__)

_start_time: float = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("LMDD API starting up...")
    yield
    logger.info("LMDD API shutting down...")


app = FastAPI(
    title="LMDD REST API",
    description="REST API for the LMDD hallucination-mitigation platform. "
    "Provides model management, inference (sync/stream/batch), "
    "training orchestration, benchmarking, dataset management, "
    "job monitoring, plugin management, and authentication.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/api/v1/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(ErrorHandlingMiddleware)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(
    RateLimitMiddleware,
    max_requests=int(os.getenv("RATE_LIMIT_MAX", "100")),
    window_seconds=int(os.getenv("RATE_LIMIT_WINDOW", "60")),
)

app.include_router(models.router)
app.include_router(inference.router)
app.include_router(training.router)
app.include_router(benchmarks.router)
app.include_router(datasets.router)
app.include_router(jobs.router)
app.include_router(plugins.router)
app.include_router(auth.router)


@app.get("/api/v1/health", response_model=HealthResponse, tags=["System"])
async def health_check(request: Request) -> HealthResponse:
    register_model_count = 0
    active_jobs = 0

    try:
        from api.deps import get_registry, get_task_manager
        registry = get_registry()
        register_model_count = registry.get_loaded_count()
    except Exception:
        pass

    try:
        from api.background import get_task_manager as get_btm
        btm = get_btm()
        from api.schemas.jobs import JobStatusEnum
        jobs_list, _ = btm.list_tasks(status=JobStatusEnum.running)
        active_jobs = len(jobs_list)
    except Exception:
        pass

    import torch
    gpu_available = torch.cuda.is_available() if hasattr(torch, "cuda") else False
    mem_mb = 0.0
    if gpu_available:
        try:
            mem_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        except Exception:
            pass

    return HealthResponse(
        status="ok",
        version="1.0.0",
        uptime=time.time() - _start_time,
        model_count=register_model_count,
        active_jobs=active_jobs,
        memory_usage_mb=mem_mb,
        gpu_available=gpu_available,
    )


@app.get("/", tags=["System"])
async def root() -> dict[str, str]:
    return {
        "name": "LMDD API",
        "version": "1.0.0",
        "docs": "/docs",
        "openapi": "/api/v1/openapi.json",
    }
