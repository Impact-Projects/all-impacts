from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

from sdk.client import LMDDClient, LMDDResponse
from sdk.exceptions import LMDDInferenceError, LMDDStreamInterruptedError
from sdk.types import (
    AMetadata,
    BatchInferenceRequest,
    BatchInferenceResponse,
    ImageInput,
    ImageInputType,
    InferenceConfig,
    InferenceRequest,
    InferenceResponse,
    MADWeights,
    StreamEvent,
    TokenTiming,
)
from sdk.utils import encode_image, to_json_dict

logger = logging.getLogger(__name__)


class InferenceAPI:
    def __init__(self, client: LMDDClient) -> None:
        self._client = client

    def run(
        self,
        model: str,
        image: Optional[Union[ImageInput, str]] = None,
        prompt: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
        config: Optional[InferenceConfig] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        do_sample: Optional[bool] = None,
        stream: bool = False,
    ) -> InferenceResponse:
        if config is None:
            config = InferenceConfig()
        if max_new_tokens is not None:
            config.max_new_tokens = max_new_tokens
        if temperature is not None:
            config.temperature = temperature
            if do_sample is None:
                config.do_sample = temperature > 0
        if top_p is not None:
            config.top_p = top_p
        if repetition_penalty is not None:
            config.repetition_penalty = repetition_penalty
        if do_sample is not None:
            config.do_sample = do_sample
        image_data = None
        if image is not None:
            if isinstance(image, str):
                image_input = ImageInput(data=image)
            else:
                image_input = image
            image_data = encode_image(image_input)
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "config": to_json_dict(config),
            "stream": stream,
        }
        if image_data is not None:
            payload["image"] = image_data
        if messages is not None:
            payload["messages"] = messages
        if stream:
            return self._run_stream(payload, model)
        logger.debug("Inference request: model=%s prompt_len=%d stream=%s",
                      model, len(prompt), stream)
        response = self._client._post("/infer", json_data=payload)
        return _parse_inference_response(response, model)

    def _run_stream(self, payload: Dict[str, Any], model: str) -> InferenceResponse:
        collected_text = ""
        metadata = AMetadata()
        start_time = time.monotonic()
        try:
            for chunk in self._client._request_stream("POST", "/infer/stream", json_data=payload):
                data = chunk.data
                if not isinstance(data, dict):
                    continue
                event_type = data.get("type", "token")
                event_data = data.get("data", {})
                if event_type == "token":
                    token = event_data.get("token", "")
                    collected_text += token
                    timing = TokenTiming(
                        token=token,
                        token_id=int(event_data.get("token_id", 0)),
                        time_ms=float(event_data.get("time_ms", 0)),
                        logprob=_safe_float(event_data.get("logprob")),
                    )
                    metadata.token_timings.append(timing)
                elif event_type == "metadata":
                    _merge_metadata(metadata, event_data)
                elif event_type == "error":
                    raise LMDDInferenceError(
                        event_data.get("message", "Stream error"),
                        model=model,
                    )
                elif event_type == "done":
                    break
        except LMDDInferenceError:
            raise
        except Exception as e:
            raise LMDDStreamInterruptedError(str(e))
        total_time = time.monotonic() - start_time
        metadata.total_time_ms = total_time * 1000
        metadata.num_tokens = len(metadata.token_timings)
        if metadata.num_tokens > 0 and total_time > 0:
            metadata.tokens_per_second = metadata.num_tokens / total_time
        return InferenceResponse(text=collected_text, model=model, metadata=metadata)

    def run_async(
        self,
        model: str,
        image: Optional[Union[ImageInput, str]] = None,
        prompt: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
        config: Optional[InferenceConfig] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Any:
        import asyncio
        return asyncio.ensure_future(
            self._run_async_impl(model, image, prompt, messages, config, max_new_tokens, temperature)
        )

    async def _run_async_impl(
        self,
        model: str,
        image: Optional[Union[ImageInput, str]] = None,
        prompt: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
        config: Optional[InferenceConfig] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> InferenceResponse:
        if config is None:
            config = InferenceConfig()
        if max_new_tokens is not None:
            config.max_new_tokens = max_new_tokens
        if temperature is not None:
            config.temperature = temperature
            config.do_sample = temperature > 0
        image_data = None
        if image is not None:
            if isinstance(image, str):
                image_input = ImageInput(data=image)
            else:
                image_input = image
            image_data = encode_image(image_input)
        payload: Dict[str, Any] = {
            "model": model,
            "image": image_data,
            "prompt": prompt,
            "config": to_json_dict(config),
            "stream": False,
        }
        if messages is not None:
            payload["messages"] = messages
        response = await self._client._post_async("/infer", json_data=payload)
        return _parse_inference_response(response, model)

    def batch(
        self,
        items: Sequence[InferenceRequest],
        max_concurrency: int = 4,
    ) -> BatchInferenceResponse:
        payload: Dict[str, Any] = {
            "items": [_inference_request_to_dict(item) for item in items],
            "max_concurrency": max_concurrency,
        }
        start_time = time.monotonic()
        response = self._client._post("/infer/batch", json_data=payload)
        total_time = time.monotonic() - start_time
        data = response.data
        if not isinstance(data, dict):
            raise LMDDInferenceError("Invalid batch inference response")
        results_list = data.get("results") or data.get("items") or []
        results = [_parse_inference_result(r) for r in results_list if isinstance(r, dict)]
        num_results = len(results)
        return BatchInferenceResponse(
            results=results,
            total_time_ms=total_time * 1000,
            average_time_ms=(total_time * 1000 / num_results) if num_results > 0 else 0.0,
            successes=sum(1 for r in results if r.text.strip() != ""),
            failures=sum(1 for r in results if r.text.strip() == ""),
        )

    def stream(
        self,
        model: str,
        image: Optional[Union[ImageInput, str]] = None,
        prompt: str = "",
        config: Optional[InferenceConfig] = None,
    ) -> Iterator[StreamEvent]:
        payload: Dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "stream": True,
        }
        if image is not None:
            if isinstance(image, str):
                image_input = ImageInput(data=image)
            else:
                image_input = image
            payload["image"] = encode_image(image_input)
        if config is not None:
            payload["config"] = to_json_dict(config)
        for chunk in self._client._request_stream("POST", "/infer/stream", json_data=payload):
            data = chunk.data
            if not isinstance(data, dict):
                continue
            yield StreamEvent(
                event_type=data.get("type", "unknown"),
                data=data.get("data", {}),
            )

    def cancel(self, request_id: str) -> bool:
        response = self._client._post(f"/infer/{request_id}/cancel")
        return response.status_code == 200


def _parse_inference_response(response: LMDDResponse, model: str) -> InferenceResponse:
    data = response.data
    if not isinstance(data, dict):
        raise LMDDInferenceError("Invalid inference response format", model=model)
    text = str(data.get("text", "") or data.get("response", "") or data.get("output", "") or "")
    response_metadata = data.get("metadata") or data.get("meta") or {}
    metadata = _parse_metadata(response_metadata, text)
    return InferenceResponse(text=text, model=model, metadata=metadata)


def _parse_inference_result(data: Dict[str, Any]) -> InferenceResponse:
    text = str(data.get("text", "") or data.get("response", "") or data.get("output", "") or "")
    model = str(data.get("model", ""))
    response_metadata = data.get("metadata") or data.get("meta") or {}
    metadata = _parse_metadata(response_metadata, text)
    return InferenceResponse(text=text, model=model, metadata=metadata)


def _parse_metadata(data: Dict[str, Any], text: str) -> AMetadata:
    mad_weights_data = data.get("mad_weights")
    mad_weights = None
    if isinstance(mad_weights_data, dict):
        mad_weights = MADWeights(
            vision=float(mad_weights_data.get("vision", 0)),
            text=float(mad_weights_data.get("text", 0)),
            both=float(mad_weights_data.get("both", 0)),
        )
    timings = data.get("token_timings") or data.get("timings") or []
    token_timings = [
        TokenTiming(
            token=str(t.get("token", "")),
            token_id=int(t.get("token_id", 0)),
            time_ms=float(t.get("time_ms", 0)),
            logprob=_safe_float(t.get("logprob")),
        )
        for t in timings
    ]
    total_time = float(data.get("total_time_ms", 0))
    num_tokens = int(data.get("num_tokens", len(token_timings)))
    if num_tokens == 0 and text:
        num_tokens = len(text.split())
    tokens_per_sec = float(data.get("tokens_per_second", 0))
    if tokens_per_sec == 0 and total_time > 0 and num_tokens > 0:
        tokens_per_sec = num_tokens / (total_time / 1000)
    return AMetadata(
        mad_weights=mad_weights,
        token_timings=token_timings,
        visual_ratio=_safe_float(data.get("visual_ratio")),
        num_tokens=num_tokens,
        total_time_ms=total_time,
        tokens_per_second=tokens_per_sec,
        num_interruptions=int(data.get("num_interruptions", 0)),
        num_corrections=int(data.get("num_corrections", 0)),
    )


def _merge_metadata(metadata: AMetadata, data: Dict[str, Any]) -> None:
    if "mad_weights" in data and isinstance(data["mad_weights"], dict):
        metadata.mad_weights = MADWeights(
            vision=float(data["mad_weights"].get("vision", 0)),
            text=float(data["mad_weights"].get("text", 0)),
            both=float(data["mad_weights"].get("both", 0)),
        )
    if "visual_ratio" in data:
        metadata.visual_ratio = _safe_float(data["visual_ratio"])
    if "num_tokens" in data:
        metadata.num_tokens = int(data["num_tokens"])
    if "num_interruptions" in data:
        metadata.num_interruptions = int(data["num_interruptions"])
    if "num_corrections" in data:
        metadata.num_corrections = int(data["num_corrections"])


def _inference_request_to_dict(request: InferenceRequest) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "model": request.model,
        "prompt": request.prompt,
        "config": to_json_dict(request.config),
        "stream": request.stream,
    }
    if request.image is not None:
        result["image"] = encode_image(request.image)
    if request.messages is not None:
        result["messages"] = request.messages
    return result


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None
