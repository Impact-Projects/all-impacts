from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class QuantizationEnum(str, Enum):
    int8 = "int8"
    int4 = "int4"
    fp16 = "fp16"
    bf16 = "bf16"
    nf4 = "nf4"
    none = "none"


class ModelArchitectureEnum(str, Enum):
    llava = "llava"
    qwen_omni = "qwen_omni"
    videollama2 = "videollama2"
    idefics2 = "idefics2"
    internvl = "internvl"
    phi3_vision = "phi3_vision"


class ComponentEnum(str, Enum):
    mad = "mad"
    ara = "ara"
    lime = "lime"
    iris = "iris"
    avcr = "avcr"


class ModelLoadRequest(BaseModel):
    model_id: str = Field(..., description="HuggingFace model ID")
    name: Optional[str] = Field(default=None, description="Friendly name")
    quantization: QuantizationEnum = Field(default=QuantizationEnum.int8)
    architecture: ModelArchitectureEnum = Field(default=ModelArchitectureEnum.llava)
    components: list[ComponentEnum] = Field(default_factory=lambda: [c for c in ComponentEnum if c != ComponentEnum.iris], description="Mitigation components to enable")
    iris_checkpoint: Optional[str] = Field(default=None, description="Path to IRIS fine-tuned checkpoint")
    device_map: str = Field(default="auto")
    max_gpu_memory: Optional[str] = Field(default=None)
    load_in_8bit: bool = Field(default=True)
    attn_implementation: str = Field(default="sdpa")


class ModelInfo(BaseModel):
    name: str
    model_id: str
    architecture: ModelArchitectureEnum
    quantization: QuantizationEnum
    components: list[ComponentEnum]
    device_map: str
    loaded_at: datetime
    iris_checkpoint: Optional[str] = None
    num_parameters: Optional[int] = None
    memory_usage_mb: Optional[float] = None
    is_loaded: bool = True


class ModelUpdateRequest(BaseModel):
    name: Optional[str] = None
    components: Optional[list[ComponentEnum]] = None
    iris_checkpoint: Optional[str] = None


class ModelInUseStatus(BaseModel):
    model_name: str
    active_requests: int = 0
    total_tokens_generated: int = 0
    uptime_seconds: float = 0.0


class ModelListResponse(BaseModel):
    models: list[ModelInfo]
    total: int
