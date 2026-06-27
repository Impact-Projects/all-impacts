from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class BenchmarkTypeEnum(str, Enum):
    pope = "pope"
    chair = "chair"
    mme = "mme"
    custom = "custom"


class BenchmarkStatusEnum(str, Enum):
    pending = "pending"
    running = "running"
    completed = "completed"
    failed = "failed"


class BenchmarkConfig(BaseModel):
    model: str = Field(..., description="Model name to benchmark")
    benchmarks: list[BenchmarkTypeEnum] = Field(..., min_length=1)
    pope_splits: list[str] = Field(default_factory=lambda: ["random", "popular", "adversarial"])
    pope_samples: int = Field(default=500, ge=1, le=5000)
    chair_samples: int = Field(default=500, ge=1, le=5000)
    mme_samples: int = Field(default=500, ge=1, le=5000)
    max_tokens: int = Field(default=128, ge=1, le=512)
    batch_size: int = Field(default=8, ge=1, le=128)
    components: Optional[list[str]] = Field(default=None)
    custom_dataset: Optional[str] = Field(default=None)
    seed: int = Field(default=42)


class BenchmarkResult(BaseModel):
    benchmark: BenchmarkTypeEnum
    status: BenchmarkStatusEnum
    metrics: dict[str, Any] = Field(default_factory=dict)
    samples_processed: int = 0
    errors: int = 0
    duration_seconds: float = 0.0
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


class BenchmarkJobResponse(BaseModel):
    job_id: str
    model: str
    config: BenchmarkConfig
    status: BenchmarkStatusEnum
    results: list[BenchmarkResult] = Field(default_factory=list)
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    created_at: datetime
    completed_at: Optional[datetime] = None
    error: Optional[str] = None


class BenchmarkJobListResponse(BaseModel):
    jobs: list[BenchmarkJobResponse]
    total: int


class BenchmarkComparisonRequest(BaseModel):
    job_ids: list[str] = Field(..., min_length=2, max_length=10)
    metrics: list[str] = Field(default_factory=lambda: ["accuracy", "f1", "chair_i", "chair_s"])


class BenchmarkComparisonResponse(BaseModel):
    comparisons: list[dict[str, Any]]
    delta: Optional[dict[str, Any]] = None


class BenchmarkExportRequest(BaseModel):
    job_id: str
    format: str = Field(default="json", pattern="^(json|csv|markdown|html)$")
