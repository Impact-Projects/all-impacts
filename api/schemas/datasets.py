from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class DatasetTypeEnum(str, Enum):
    image_caption = "image_caption"
    vqa = "vqa"
    preference = "preference"
    custom = "custom"


class DatasetSourceEnum(str, Enum):
    huggingface = "huggingface"
    local = "local"
    upload = "upload"


class DatasetRegisterRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=256)
    dataset_type: DatasetTypeEnum
    source: DatasetSourceEnum
    source_path: str = Field(..., description="HuggingFace dataset ID, local path, or upload reference")
    description: Optional[str] = Field(default=None)
    split: str = Field(default="train")
    image_column: str = Field(default="image")
    text_column: str = Field(default="text")
    question_column: Optional[str] = Field(default=None)
    answer_column: Optional[str] = Field(default=None)
    chosen_column: Optional[str] = Field(default=None)
    rejected_column: Optional[str] = Field(default=None)
    max_samples: Optional[int] = Field(default=None)
    cache_enabled: bool = Field(default=True)


class DatasetInfo(BaseModel):
    name: str
    dataset_type: DatasetTypeEnum
    source: DatasetSourceEnum
    source_path: str
    description: Optional[str] = None
    split: str
    num_samples: int = 0
    num_images: int = 0
    size_bytes: int = 0
    registered_at: datetime
    last_accessed: Optional[datetime] = None
    cache_enabled: bool = True


class DatasetListResponse(BaseModel):
    datasets: list[DatasetInfo]
    total: int


class DatasetRemoveResponse(BaseModel):
    name: str
    removed: bool
    freed_bytes: int = 0
