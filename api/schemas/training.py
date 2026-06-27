from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class TrainingStrategyEnum(str, Enum):
    sft = "sft"
    dpo = "dpo"
    sft_dpo = "sft_dpo"


class TrainingStatusEnum(str, Enum):
    created = "created"
    queued = "queued"
    running = "running"
    completed = "completed"
    failed = "failed"
    cancelled = "cancelled"


class TrainingConfig(BaseModel):
    model_name: str = Field(..., description="Base model name")
    dataset: str = Field(..., description="Dataset name or path")
    strategy: TrainingStrategyEnum = Field(default=TrainingStrategyEnum.sft_dpo)
    learning_rate: float = Field(default=2e-5, gt=0.0)
    num_epochs: int = Field(default=1, ge=1, le=100)
    batch_size: int = Field(default=4, ge=1, le=256)
    gradient_accumulation_steps: int = Field(default=4, ge=1, le=128)
    lora_r: int = Field(default=16, ge=1, le=256)
    lora_alpha: float = Field(default=32.0, ge=1.0)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=1.0)
    lora_target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "v_proj"])
    warmup_steps: int = Field(default=100, ge=0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    weight_decay: float = Field(default=0.01, ge=0.0)
    lambda_cvp: float = Field(default=0.1, ge=0.0, le=1.0)
    beta_dpo: float = Field(default=0.1, gt=0.0)
    max_seq_length: int = Field(default=2048, ge=128)
    save_every_steps: int = Field(default=500, ge=1)
    eval_every_steps: int = Field(default=500, ge=1)
    max_train_samples: Optional[int] = Field(default=None)
    seed: int = Field(default=42)


class TrainingJobResponse(BaseModel):
    job_id: str
    model_name: str
    dataset: str
    strategy: TrainingStrategyEnum
    status: TrainingStatusEnum
    config: TrainingConfig
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    current_epoch: int = Field(default=0)
    current_step: int = Field(default=0)
    loss: Optional[float] = None
    metrics: Optional[dict[str, Any]] = None
    checkpoint_path: Optional[str] = None
    error: Optional[str] = None


class TrainingJobListResponse(BaseModel):
    jobs: list[TrainingJobResponse]
    total: int


class TrainingMetrics(BaseModel):
    step: int
    epoch: int
    loss: float
    learning_rate: float
    grad_norm: Optional[float] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class TrainingLogResponse(BaseModel):
    logs: list[str]
    next_offset: int
    has_more: bool
