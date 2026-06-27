from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

from sdk.client import LMDDClient
from sdk.exceptions import LMDDTrainingError
from sdk.types import (
    JobStatus,
    PaginatedResponse,
    TrainingConfig,
    TrainingJobInfo,
    TrainingStrategy,
)
from sdk.utils import to_json_dict

logger = logging.getLogger(__name__)


class TrainingAPI:
    def __init__(self, client: LMDDClient) -> None:
        self._client = client

    def start(
        self,
        model: str,
        dataset: str,
        strategy: Union[TrainingStrategy, str] = TrainingStrategy.DPO,
        learning_rate: float = 5e-7,
        batch_size: int = 4,
        grad_accum_steps: int = 4,
        num_epochs: int = 2,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[Sequence[str]] = None,
        beta: float = 0.1,
        lambda_cvp: float = 0.1,
        max_seq_length: int = 2048,
        warmup_steps: int = 100,
        sft_epochs: int = 1,
        sft_learning_rate: float = 2e-5,
        k_preference_samples: int = 5,
        preference_temperature: float = 0.7,
        dpo_rounds: int = 2,
        output_dir: str = "./iris_output",
        freeze_vision_encoder: bool = True,
        use_noisy_pixel_values: bool = True,
        noise_scale: float = 0.05,
        resume_from_checkpoint: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TrainingJobInfo:
        if lora_target_modules is None:
            lora_target_modules = ["q_proj", "v_proj"]
        config = TrainingConfig(
            strategy=TrainingStrategy(strategy) if isinstance(strategy, str) else strategy,
            model=model,
            dataset=dataset,
            learning_rate=learning_rate,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            num_epochs=num_epochs,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_target_modules=list(lora_target_modules),
            beta=beta,
            lambda_cvp=lambda_cvp,
            max_seq_length=max_seq_length,
            warmup_steps=warmup_steps,
            sft_epochs=sft_epochs,
            sft_learning_rate=sft_learning_rate,
            k_preference_samples=k_preference_samples,
            preference_temperature=preference_temperature,
            dpo_rounds=dpo_rounds,
            output_dir=output_dir,
            freeze_vision_encoder=freeze_vision_encoder,
            use_noisy_pixel_values=use_noisy_pixel_values,
            noise_scale=noise_scale,
            resume_from_checkpoint=resume_from_checkpoint,
            metadata=metadata or {},
        )
        logger.info("Starting training: model=%s dataset=%s strategy=%s lr=%e epochs=%d",
                     model, dataset, config.strategy.value, learning_rate, num_epochs)
        response = self._client._post("/training", json_data=to_json_dict(config))
        data = response.data
        if not isinstance(data, dict):
            raise LMDDTrainingError("Invalid training start response")
        return _dict_to_training_job_info(data)

    def list(
        self,
        status: Optional[Union[JobStatus, str]] = None,
        model: Optional[str] = None,
        strategy: Optional[Union[TrainingStrategy, str]] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> PaginatedResponse[TrainingJobInfo]:
        params: Dict[str, Any] = {"page": page, "page_size": page_size}
        if status is not None:
            params["status"] = status.value if isinstance(status, JobStatus) else status
        if model is not None:
            params["model"] = model
        if strategy is not None:
            params["strategy"] = strategy.value if isinstance(strategy, TrainingStrategy) else strategy
        response = self._client._get("/training", params=params)
        data = response.data
        if not isinstance(data, dict):
            return PaginatedResponse(items=[], total=0, page=page, page_size=page_size, pages=0)
        items = [_dict_to_training_job_info(j) for j in (data.get("items") or data.get("jobs") or []) if isinstance(j, dict)]
        total = int(data.get("total", len(items)))
        pages = max(1, (total + page_size - 1) // page_size)
        return PaginatedResponse(items=items, total=total, page=page, page_size=page_size, pages=pages)

    def get(self, job_id: str) -> TrainingJobInfo:
        response = self._client._get(f"/training/{job_id}")
        data = response.data
        if not isinstance(data, dict):
            raise LMDDTrainingError("Invalid training job info response", job_id=job_id)
        return _dict_to_training_job_info(data)

    def cancel(self, job_id: str) -> bool:
        response = self._client._post(f"/training/{job_id}/cancel")
        return response.status_code == 200

    def logs(
        self,
        job_id: str,
        offset: int = 0,
        limit: int = 100,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {"offset": offset, "limit": limit}
        response = self._client._get(f"/training/{job_id}/logs", params=params)
        data = response.data
        if not isinstance(data, dict):
            return {"entries": [], "next_offset": offset, "has_more": False}
        return {
            "entries": data.get("entries") or data.get("logs") or [],
            "next_offset": int(data.get("next_offset", offset)),
            "has_more": bool(data.get("has_more", False)),
        }

    def download_checkpoint(self, job_id: str, output_path: str) -> str:
        import os
        response = self._client._get(f"/training/{job_id}/checkpoint")
        dir_name = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(dir_name, exist_ok=True)
        with open(output_path, "wb") as f:
            f.write(response.content)
        logger.info("Training checkpoint saved to %s", output_path)
        return output_path

    def monitor(
        self,
        job_id: str,
        poll_interval: float = 5.0,
        timeout: Optional[float] = None,
    ) -> TrainingJobInfo:
        start_time = time.monotonic()
        last_loss: Optional[float] = None
        unchanged_steps = 0
        while True:
            job_info = self.get(job_id)
            if job_info.status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
                if job_info.status == JobStatus.COMPLETED:
                    logger.info("Training job %s completed successfully", job_id)
                elif job_info.status == JobStatus.FAILED:
                    logger.error("Training job %s failed: %s", job_id, job_info.error_message)
                else:
                    logger.warning("Training job %s was cancelled", job_id)
                return job_info
            current_loss = job_info.loss
            if current_loss is not None and last_loss is not None:
                if abs(current_loss - last_loss) < 1e-8:
                    unchanged_steps += 1
                    if unchanged_steps >= 3:
                        logger.warning("Training loss unchanged for %d checks, continuing...", unchanged_steps)
                else:
                    unchanged_steps = 0
            last_loss = current_loss
            if timeout is not None and (time.monotonic() - start_time) > timeout:
                raise LMDDTrainingError(
                    f"Training monitor timed out after {timeout:.0f}s",
                    job_id=job_id,
                )
            time.sleep(poll_interval)

    def wait_for_completion(
        self,
        job_id: str,
        poll_interval: float = 5.0,
        timeout: Optional[float] = None,
    ) -> TrainingJobInfo:
        return self.monitor(job_id, poll_interval, timeout)

    def list_checkpoints(self, job_id: str) -> List[Dict[str, Any]]:
        response = self._client._get(f"/training/{job_id}/checkpoints")
        data = response.data
        if isinstance(data, list):
            return [dict(d) for d in data]
        if isinstance(data, dict):
            return [dict(d) for d in (data.get("checkpoints") or data.get("items") or [])]
        return []

    def get_loss_curve(self, job_id: str) -> List[Dict[str, Any]]:
        response = self._client._get(f"/training/{job_id}/loss")
        data = response.data
        if isinstance(data, list):
            return [dict(d) for d in data]
        if isinstance(data, dict):
            return [dict(d) for d in (data.get("loss_curve") or data.get("data") or [])]
        return []


def _dict_to_training_job_info(data: Dict[str, Any]) -> TrainingJobInfo:
    return TrainingJobInfo(
        id=str(data.get("id", "")),
        model=str(data.get("model", "")),
        dataset=str(data.get("dataset", "")),
        strategy=TrainingStrategy(data.get("strategy", "dpo")),
        status=JobStatus(data.get("status", "pending")),
        created_at=_parse_iso(data.get("created_at")),
        updated_at=_parse_iso(data.get("updated_at")),
        current_epoch=int(data.get("current_epoch", 0)),
        total_epochs=int(data.get("total_epochs", 0)),
        current_round=int(data.get("current_round", 0)),
        total_rounds=int(data.get("total_rounds", 0)),
        loss=_safe_float(data.get("loss")),
        checkpoint_path=data.get("checkpoint_path"),
        error_message=data.get("error_message"),
        metadata=dict(data.get("metadata") or {}),
    )


def _parse_iso(value: Any) -> datetime:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            pass
    return datetime.utcnow()


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None
