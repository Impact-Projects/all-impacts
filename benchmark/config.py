import enum
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class BenchmarkType(str, enum.Enum):
    POPE = "pope"
    CHAIR = "chair"
    MME = "mme"
    CUSTOM = "custom"


class POPESplit(str, enum.Enum):
    RANDOM = "random"
    POPULAR = "popular"
    ADVERSARIAL = "adversarial"


class MMESubset(str, enum.Enum):
    EXISTENCE = "existence"
    COUNT = "count"
    POSITION = "position"
    COLOR = "color"


@dataclass
class BenchmarkConfig:
    benchmark_type: BenchmarkType
    model_id: str = "default"
    max_new_tokens: int = 128
    batch_size: int = 1
    num_samples: Optional[int] = None
    seed: int = 42
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {k: v.value if isinstance(v, enum.Enum) else v for k, v in self.__dict__.items()}


@dataclass
class POPEConfig(BenchmarkConfig):
    benchmark_type: BenchmarkType = BenchmarkType.POPE
    splits: List[POPESplit] = field(default_factory=lambda: [s for s in POPESplit])
    max_new_tokens: int = 5
    pope_annotation_dir: Optional[str] = None
    coco_img_dir: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.benchmark_type, str):
            self.benchmark_type = BenchmarkType(self.benchmark_type)


@dataclass
class CHAIRConfig(BenchmarkConfig):
    benchmark_type: BenchmarkType = BenchmarkType.CHAIR
    max_new_tokens: int = 128
    coco_img_dir: Optional[str] = None
    coco_ann_dir: Optional[str] = None
    num_samples: int = 500

    def __post_init__(self) -> None:
        if isinstance(self.benchmark_type, str):
            self.benchmark_type = BenchmarkType(self.benchmark_type)


@dataclass
class MMEConfig(BenchmarkConfig):
    benchmark_type: BenchmarkType = BenchmarkType.MME
    subsets: List[MMESubset] = field(default_factory=lambda: [s for s in MMESubset])
    max_new_tokens: int = 5
    mme_dir: Optional[str] = None

    def __post_init__(self) -> None:
        if isinstance(self.benchmark_type, str):
            self.benchmark_type = BenchmarkType(self.benchmark_type)


@dataclass
class CustomBenchmarkConfig(BenchmarkConfig):
    benchmark_type: BenchmarkType = BenchmarkType.CUSTOM
    dataset_path: Optional[str] = None
    dataset_format: str = "json"
    question_col: str = "question"
    answer_col: str = "answer"
    image_col: Optional[str] = None
    id_col: Optional[str] = None
    metric: str = "accuracy"
    max_new_tokens: int = 32

    def __post_init__(self) -> None:
        if isinstance(self.benchmark_type, str):
            self.benchmark_type = BenchmarkType(self.benchmark_type)


@dataclass
class BenchmarkResult:
    run_id: str
    benchmark_type: BenchmarkType
    model_id: str
    metrics: Dict[str, Any]
    config: BenchmarkConfig
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    samples: int = 0
    errors: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "benchmark_type": self.benchmark_type.value,
            "model_id": self.model_id,
            "metrics": self.metrics,
            "config": self.config.to_dict(),
            "created_at": self.created_at,
            "samples": self.samples,
            "errors": self.errors,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkResult":
        btype = BenchmarkType(data["benchmark_type"])
        config_data = data.pop("config", {})
        btype_val = config_data.pop("benchmark_type", btype.value)
        config_cls: Any = {
            BenchmarkType.POPE: POPEConfig,
            BenchmarkType.CHAIR: CHAIRConfig,
            BenchmarkType.MME: MMEConfig,
            BenchmarkType.CUSTOM: CustomBenchmarkConfig,
        }.get(BenchmarkType(btype_val), BenchmarkConfig)
        config = config_cls(**{k: v for k, v in config_data.items() if k != "benchmark_type"})
        config.benchmark_type = BenchmarkType(btype_val) if isinstance(btype_val, str) else btype_val
        return cls(config=config, **{k: v for k, v in data.items() if k != "config"})
