from __future__ import annotations

from sdk.benchmarks import BenchmarksAPI
from sdk.client import LMDDClient
from sdk.config import LMDDConfig, load_config
from sdk.datasets import DatasetsAPI
from sdk.exceptions import (
    LMDDAuthenticationError,
    LMDDBenchmarkError,
    LMDDConfigurationError,
    LMDDConnectionError,
    LMDDDatasetError,
    LMDDError,
    LMDDFileError,
    LMDDInferenceError,
    LMDDJobError,
    LMDDModelLoadError,
    LMDDNotFoundError,
    LMDDPermissionError,
    LMDDPluginError,
    LMDDRateLimitError,
    LMDDServerError,
    LMDDStreamInterruptedError,
    LMDDTimeoutError,
    LMDDTrainingError,
    LMDDValidationError,
    LMDDVersionError,
)
from sdk.inference import InferenceAPI
from sdk.jobs import JobsAPI
from sdk.models import ModelsAPI
from sdk.plugins import PluginsAPI
from sdk.training import TrainingAPI
from sdk.config import ProxyConfig, RetryConfig, TimeoutConfig
from sdk.types import (
    AMetadata,
    BenchmarkComparison,
    BenchmarkConfig,
    BenchmarkResult,
    BenchmarkType,
    ComponentName,
    DatasetConfig,
    DatasetInfo,
    DeploymentInfo,
    HealthInfo,
    ImageInput,
    ImageInputType,
    InferenceConfig,
    InferenceRequest,
    InferenceResponse,
    JobInfo,
    JobLog,
    JobStatus,
    LogLevel,
    MADWeights,
    ModelArchitecture,
    ModelConfig,
    ModelInfo,
    ModelMetrics,
    ModelStatus,
    PaginatedResponse,
    PluginConfig,
    PluginInfo,
    Quantization,
    StreamEvent,
    TokenTiming,
    TrainingConfig,
    TrainingJobInfo,
    TrainingStrategy,
)

__version__ = "0.1.0"

_core_classes = [
    "LMDDClient",
    "LMDDConfig",
    "load_config",
    "ModelsAPI",
    "InferenceAPI",
    "TrainingAPI",
    "BenchmarksAPI",
    "DatasetsAPI",
    "JobsAPI",
    "PluginsAPI",
]

_type_classes = [
    "ModelConfig",
    "ModelInfo",
    "ModelMetrics",
    "ModelStatus",
    "ModelArchitecture",
    "Quantization",
    "ComponentName",
    "InferenceConfig",
    "InferenceRequest",
    "InferenceResponse",
    "AMetadata",
    "MADWeights",
    "TokenTiming",
    "StreamEvent",
    "ImageInput",
    "ImageInputType",
    "TrainingConfig",
    "TrainingJobInfo",
    "TrainingStrategy",
    "BenchmarkConfig",
    "BenchmarkResult",
    "BenchmarkType",
    "BenchmarkComparison",
    "DatasetConfig",
    "DatasetInfo",
    "JobInfo",
    "JobLog",
    "JobStatus",
    "PluginConfig",
    "PluginInfo",
    "PaginatedResponse",
    "HealthInfo",
    "DeploymentInfo",
    "LogLevel",
    "TimeoutConfig",
    "RetryConfig",
    "ProxyConfig",
]

_error_classes = [
    "LMDDError",
    "LMDDConfigurationError",
    "LMDDConnectionError",
    "LMDDAuthenticationError",
    "LMDDPermissionError",
    "LMDDNotFoundError",
    "LMDDValidationError",
    "LMDDRateLimitError",
    "LMDDTimeoutError",
    "LMDDServerError",
    "LMDDModelLoadError",
    "LMDDInferenceError",
    "LMDDTrainingError",
    "LMDDBenchmarkError",
    "LMDDJobError",
    "LMDDPluginError",
    "LMDDDatasetError",
    "LMDDStreamInterruptedError",
    "LMDDVersionError",
    "LMDDFileError",
]

_config_classes = ["ProxyConfig", "RetryConfig", "TimeoutConfig"]

__all__ = _core_classes + _type_classes + _error_classes + _config_classes
