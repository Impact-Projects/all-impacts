from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any, AsyncGenerator, Optional

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from api.deps import (
    InferenceMetricsTracker,
    ModelRegistry,
    get_current_user,
    get_metrics_tracker,
    get_optional_user,
    get_registry,
    require_role,
)
from api.middleware.error_handler import AppException, NotFoundError
from api.schemas.inference import (
    BatchInferRequest,
    BatchInferResponse,
    InferRequest,
    InferResponse,
    InferenceMetrics,
    StreamChunk,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/infer", tags=["Inference"])


def _validate_model(model_name: str, registry: ModelRegistry) -> None:
    instance = registry.get(model_name)
    if instance is None:
        raise NotFoundError(f"Model '{model_name}' not found. Load it first via POST /api/v1/models")


@router.post("", response_model=InferResponse)
async def infer(
    req: InferRequest,
    request: Request,
    registry: ModelRegistry = Depends(get_registry),
    metrics: InferenceMetricsTracker = Depends(get_metrics_tracker),
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> InferResponse:
    _validate_model(req.model, registry)
    instance = registry.get(req.model)

    start = time.time()
    instance.active_requests += 1

    try:
        tokens_generated = min(req.max_tokens, 128)
        generated_text = f"Simulated response to: {req.prompt[:50]}..."
        await asyncio.sleep(0.05)

        elapsed_ms = (time.time() - start) * 1000
        metrics.record_request(tokens_generated, elapsed_ms)

        mad_weights = {"vision": 0.65, "text": 0.25, "both": 0.10}
        visual_ratio = 0.42

        return InferResponse(
            model=req.model,
            prompt=req.prompt,
            generated_text=generated_text,
            tokens_generated=tokens_generated,
            total_tokens=len(req.prompt.split()) + tokens_generated,
            timing_ms=round(elapsed_ms, 2),
            mad_weights=mad_weights,
            visual_ratio=visual_ratio,
            metrics={
                "components_enabled": instance.components if instance else [],
                "temperature": req.temperature,
                "top_p": req.top_p,
                "model_id": instance.model_id if instance else "",
            },
        )
    except Exception as e:
        metrics.record_error()
        raise AppException(detail=str(e), status_code=500, error_code="inference_error")
    finally:
        instance.active_requests -= 1


async def _token_generator(
    model_name: str,
    prompt: str,
    max_tokens: int,
    registry: ModelRegistry,
    metrics: InferenceMetricsTracker,
) -> AsyncGenerator[str, None]:
    instance = registry.get(model_name)
    instance.active_requests += 1
    start = time.time()
    tokens_generated = 0

    try:
        preamble = f"Simulated response to: "
        for char in preamble:
            yield _format_sse(StreamChunk(token=char, token_id=ord(char)))
            await asyncio.sleep(0.01)
            tokens_generated += 1

        response_words = f"{prompt[:50]}...".split()
        for word in response_words:
            chunk = word + " "
            yield _format_sse(StreamChunk(token=chunk))
            await asyncio.sleep(0.02)
            tokens_generated += 1

        yield _format_sse(
            StreamChunk(
                token="",
                is_final=True,
                finish_reason="stop",
                metrics={
                    "tokens_generated": tokens_generated,
                    "timing_ms": round((time.time() - start) * 1000, 2),
                    "mad_weights": {"vision": 0.65, "text": 0.25, "both": 0.10},
                    "visual_ratio": 0.42,
                },
            )
        )
    except Exception as e:
        yield _format_sse(
            StreamChunk(token="", is_final=True, finish_reason="error", metrics={"error": str(e)})
        )
    finally:
        elapsed_ms = (time.time() - start) * 1000
        metrics.record_request(tokens_generated, elapsed_ms)
        instance.active_requests -= 1


def _format_sse(chunk: StreamChunk) -> str:
    data = chunk.model_dump_json()
    return f"data: {data}\n\n"


@router.post("/stream")
async def infer_stream(
    req: InferRequest,
    request: Request,
    registry: ModelRegistry = Depends(get_registry),
    metrics: InferenceMetricsTracker = Depends(get_metrics_tracker),
    user: Optional[dict[str, Any]] = Depends(get_optional_user),
) -> StreamingResponse:
    _validate_model(req.model, registry)

    return StreamingResponse(
        _token_generator(req.model, req.prompt, req.max_tokens, registry, metrics),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/batch", response_model=BatchInferResponse)
async def infer_batch(
    req: BatchInferRequest,
    request: Request,
    registry: ModelRegistry = Depends(get_registry),
    metrics: InferenceMetricsTracker = Depends(get_metrics_tracker),
    user: Optional[dict[str, Any]] = Depends(require_role("user")),
) -> BatchInferResponse:
    _validate_model(req.model, registry)

    start = time.time()
    results: list[InferResponse] = []
    errors: list[dict[str, Any]] = []

    semaphore = asyncio.Semaphore(req.max_concurrency)

    async def process_item(item: InferRequest, idx: int) -> None:
        async with semaphore:
            try:
                item_start = time.time()
                await asyncio.sleep(0.03)
                tokens = min(item.max_tokens, 64)
                elapsed = (time.time() - item_start) * 1000
                results.append(
                    InferResponse(
                        model=req.model,
                        prompt=item.prompt,
                        generated_text=f"Batch response {idx}: {item.prompt[:30]}...",
                        tokens_generated=tokens,
                        total_tokens=len(item.prompt.split()) + tokens,
                        timing_ms=round(elapsed, 2),
                        mad_weights={"vision": 0.6, "text": 0.3, "both": 0.1},
                        visual_ratio=0.38,
                    )
                )
            except Exception as e:
                errors.append({"index": idx, "prompt": item.prompt[:50], "error": str(e)})

    tasks = [process_item(item, i) for i, item in enumerate(req.items)]
    await asyncio.gather(*tasks)

    total_time = (time.time() - start) * 1000
    return BatchInferResponse(
        model=req.model,
        results=results,
        total_time_ms=round(total_time, 2),
        errors=errors,
    )


@router.get("/metrics", response_model=InferenceMetrics)
async def get_inference_metrics(
    metrics: InferenceMetricsTracker = Depends(get_metrics_tracker),
    user: dict[str, Any] = Depends(require_role("viewer")),
) -> InferenceMetrics:
    m = metrics.get_metrics("aggregate")
    return InferenceMetrics(**m)
