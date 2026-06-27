from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, AsyncIterator, Dict, Generic, Iterator, List, Optional, Sequence, Tuple, TypeVar, Union


T = TypeVar("T")


class ImageInputType(str, Enum):
    URL = "url"
    BASE64 = "base64"
    PATH = "path"
    PIL = "pil"
    TENSOR = "tensor"


class ModelStatus(str, Enum):
    LOADING = "loading"
    READY = "ready"
    UNLOADED = "unloaded"
    ERROR = "error"


class ModelArchitecture(str, Enum):
    LLAVA = "llava"
    QWEN_OMNI = "qwen_omni"
    VIDEILLAMA2 = "videollama2"
    IDEFICS2 = "idefics2"
    INTERNVL = "internvl"
    PHI3_VISION = "phi3_vision"
    LLAMA32_VISION = "llama32_vision"


class Quantization(str, Enum):
    NONE = "none"
    FP16 = "fp16"
    INT8 = "int8"
    INT4 = "int4"
    NF4 = "nf4"
    AQLM = "aqlm"


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TrainingStrategy(str, Enum):
    SFT = "sft"
    DPO = "dpo"
    SFT_DPO = "sft_dpo"


class BenchmarkType(str, Enum):
    POPE = "pope"
    CHAIR = "chair"
    MME = "mme"
    CUSTOM = "custom"


class LogLevel(str, Enum):
    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class ComponentName(str, Enum):
    MAD = "mad"
    ARA = "ara"
    LIME = "lime"
    AVCR = "avcr"
    IRIS = "iris"


@dataclass
class ImageInput:
    data: Union[str, bytes, io.IOBase, Any]
    type: ImageInputType = ImageInputType.PATH

    def __post_init__(self) -> None:
        if self.type == ImageInputType.PATH and isinstance(self.data, str):
            import os
            if not os.path.exists(self.data):
                raise FileNotFoundError(f"Image path does not exist: {self.data}")

    @classmethod
    def from_path(cls, path: str) -> ImageInput:
        return cls(data=path, type=ImageInputType.PATH)

    @classmethod
    def from_url(cls, url: str) -> ImageInput:
        return cls(data=url, type=ImageInputType.URL)

    @classmethod
    def from_base64(cls, b64: str) -> ImageInput:
        return cls(data=b64, type=ImageInputType.BASE64)


@dataclass
class ModelConfig:
    model_id: str
    name: Optional[str] = None
    architecture: ModelArchitecture = ModelArchitecture.LLAVA
    quantization: Quantization = Quantization.INT8
    components: List[ComponentName] = field(default_factory=lambda: [c for c in ComponentName if c != ComponentName.IRIS])
    device_map: str = "auto"
    torch_dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    trust_remote_code: bool = False
    revision: Optional[str] = None
    cache_dir: Optional[str] = None
    iris_checkpoint: Optional[str] = None
    mad_gamma: float = 2.5
    ara_threshold: float = 0.3
    ara_amplification: float = 2.0
    lime_balance_threshold: float = 0.3
    lime_scale: float = 2.0
    avcr_max_fold_interval: int = 200
    avcr_image_token_id: int = 32000
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.name is None:
            self.name = self.model_id.split("/")[-1] if "/" in self.model_id else self.model_id


@dataclass
class ModelInfo:
    name: str
    model_id: str
    architecture: ModelArchitecture
    quantization: Quantization
    status: ModelStatus
    components: List[ComponentName]
    created_at: datetime
    device_map: str
    gpu_memory_usage_gb: Optional[float] = None
    iris_checkpoint: Optional[str] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class InferenceConfig:
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 50
    do_sample: bool = False
    repetition_penalty: float = 1.0
    length_penalty: float = 1.0
    num_beams: int = 1
    mad_gamma: float = 2.5
    ara_amplification: float = 2.0
    ara_threshold: float = 0.3
    lime_balance_threshold: float = 0.3
    lime_scale: float = 2.0
    avcr_max_fold_interval: int = 200
    skip_interruption_if_vision_confident: bool = True


@dataclass
class InferenceRequest:
    model: str
    image: Optional[ImageInput] = None
    prompt: str = ""
    messages: Optional[List[Dict[str, Any]]] = None
    config: InferenceConfig = field(default_factory=InferenceConfig)
    stream: bool = False


@dataclass
class TokenTiming:
    token: str
    token_id: int
    time_ms: float
    logprob: Optional[float] = None


@dataclass
class MADWeights:
    vision: float = 0.0
    text: float = 0.0
    both: float = 0.0


@dataclass
class AMetadata:
    mad_weights: Optional[MADWeights] = None
    token_timings: List[TokenTiming] = field(default_factory=list)
    visual_ratio: Optional[float] = None
    num_tokens: int = 0
    total_time_ms: float = 0.0
    tokens_per_second: float = 0.0
    num_interruptions: int = 0
    num_corrections: int = 0


@dataclass
class InferenceResponse:
    text: str
    model: str
    metadata: AMetadata = field(default_factory=AMetadata)


@dataclass
class StreamEvent:
    event_type: str
    data: Any
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class BatchInferenceRequest:
    items: List[InferenceRequest]
    max_concurrency: int = 4


@dataclass
class BatchInferenceResponse:
    results: List[InferenceResponse]
    total_time_ms: float
    average_time_ms: float
    successes: int
    failures: int


@dataclass
class TrainingConfig:
    strategy: TrainingStrategy = TrainingStrategy.DPO
    model: str = ""
    dataset: str = ""
    learning_rate: float = 5e-7
    batch_size: int = 4
    grad_accum_steps: int = 4
    num_epochs: int = 2
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    beta: float = 0.1
    lambda_cvp: float = 0.1
    max_seq_length: int = 2048
    warmup_steps: int = 100
    sft_epochs: int = 1
    sft_learning_rate: float = 2e-5
    k_preference_samples: int = 5
    preference_temperature: float = 0.7
    dpo_rounds: int = 2
    output_dir: str = "./iris_output"
    resume_from_checkpoint: Optional[str] = None
    freeze_vision_encoder: bool = True
    use_noisy_pixel_values: bool = True
    noise_scale: float = 0.05
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainingJobInfo:
    id: str
    model: str
    dataset: str
    strategy: TrainingStrategy
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    current_epoch: int = 0
    total_epochs: int = 0
    current_round: int = 0
    total_rounds: int = 0
    loss: Optional[float] = None
    checkpoint_path: Optional[str] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkConfig:
    type: BenchmarkType = BenchmarkType.POPE
    model: str = ""
    dataset: str = ""
    max_samples: Optional[int] = None
    batch_size: int = 1
    max_new_tokens: int = 128
    pope_splits: List[str] = field(default_factory=lambda: ["random", "popular", "adversarial"])
    chair_sample_size: int = 500
    mme_subsets: List[str] = field(default_factory=lambda: ["existence", "count", "position", "color"])
    custom_questions_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkResult:
    id: str
    model: str
    type: BenchmarkType
    status: JobStatus
    created_at: datetime
    completed_at: Optional[datetime] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    raw_data_path: Optional[str] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkComparison:
    baseline_id: str
    comparison_id: str
    baseline_model: str
    comparison_model: str
    metrics_before: Dict[str, Any]
    metrics_after: Dict[str, Any]
    deltas: Dict[str, float]
    improved: List[str]
    regressed: List[str]


@dataclass
class DatasetInfo:
    name: str
    source: str
    num_samples: int
    size_bytes: int
    created_at: datetime
    subsets: List[str] = field(default_factory=list)
    description: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetConfig:
    source: str
    name: str
    split: str = "train"
    subset: Optional[str] = None
    max_samples: Optional[int] = None
    cache_dir: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class JobInfo:
    id: str
    type: str
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    progress: float = 0.0
    message: str = ""
    error_message: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class JobLog:
    job_id: str
    entries: List[Dict[str, Any]] = field(default_factory=list)
    next_offset: int = 0
    has_more: bool = False


@dataclass
class PluginInfo:
    name: str
    version: str
    description: str
    enabled: bool
    module_path: str
    dependencies: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PluginConfig:
    source: str
    name: str
    enable: bool = True
    config: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PaginatedResponse(Generic[T]):
    items: List[T]
    total: int
    page: int
    page_size: int
    pages: int

    def __bool__(self) -> bool:
        return len(self.items) > 0

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[T]:
        return iter(self.items)

    def __getitem__(self, index: int) -> T:
        return self.items[index]


@dataclass
class HealthInfo:
    status: str
    version: str
    uptime_seconds: float
    gpu_available: bool
    gpu_name: Optional[str] = None
    gpu_memory_total_gb: Optional[float] = None
    gpu_memory_used_gb: Optional[float] = None
    loaded_models: int = 0
    active_jobs: int = 0


@dataclass
class ModelMetrics:
    pope_random_f1: Optional[float] = None
    pope_popular_f1: Optional[float] = None
    pope_adversarial_f1: Optional[float] = None
    chair_i: Optional[float] = None
    chair_s: Optional[float] = None
    mme_existence: Optional[int] = None
    mme_count: Optional[int] = None
    mme_position: Optional[int] = None
    mme_color: Optional[int] = None
    mme_total: Optional[int] = None


@dataclass
class DeploymentInfo:
    model_name: str
    status: ModelStatus
    uptime_seconds: float
    requests_served: int = 0
    average_latency_ms: float = 0.0
    error_rate: float = 0.0
    gpu_utilization: Optional[float] = None
    memory_utilization: Optional[float] = None
