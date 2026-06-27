from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class InferRequest(BaseModel):
    model: str = Field(..., description="Model name to use for inference")
    prompt: str = Field(..., description="Input prompt/question")
    image: Optional[str] = Field(default=None, description="Base64-encoded image or file path")
    image_url: Optional[str] = Field(default=None, description="URL to fetch image from")
    max_tokens: int = Field(default=256, ge=1, le=4096)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    top_k: Optional[int] = Field(default=None, ge=1)
    do_sample: bool = Field(default=False)
    seed: Optional[int] = Field(default=None)
    components: Optional[dict[str, Any]] = Field(default=None, description="Component-specific overrides")


class InferResponse(BaseModel):
    model: str
    prompt: str
    generated_text: str
    tokens_generated: int
    total_tokens: int
    timing_ms: float
    mad_weights: Optional[dict[str, float]] = None
    visual_ratio: Optional[float] = None
    metrics: Optional[dict[str, Any]] = None


class StreamChunk(BaseModel):
    token: str
    token_id: Optional[int] = None
    is_final: bool = False
    finish_reason: Optional[str] = None
    metrics: Optional[dict[str, Any]] = None


class BatchInferRequest(BaseModel):
    model: str
    items: list[InferRequest] = Field(..., min_length=1, max_length=128)
    max_concurrency: int = Field(default=4, ge=1, le=16)


class BatchInferResponse(BaseModel):
    model: str
    results: list[InferResponse]
    total_time_ms: float
    errors: list[dict[str, Any]] = Field(default_factory=list)


class InferenceMetrics(BaseModel):
    model_name: str
    total_requests: int = 0
    total_tokens: int = 0
    avg_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    tokens_per_second: float = 0.0
    uptime_seconds: float = 0.0
    error_count: int = 0
