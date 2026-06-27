from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


class LMDDError(Exception):
    def __init__(self, message: str, status_code: Optional[int] = None, details: Optional[Dict[str, Any]] = None) -> None:
        self.message = message
        self.status_code = status_code
        self.details = details or {}
        super().__init__(self.message)

    def __str__(self) -> str:
        parts = [self.message]
        if self.status_code:
            parts.insert(0, f"[{self.status_code}]")
        if self.details:
            parts.append(f"({self.details})")
        return " ".join(parts)


class LMDDConfigurationError(LMDDError):
    def __init__(self, message: str, key: Optional[str] = None, value: Any = None) -> None:
        self.key = key
        self.value = value
        detail = {}
        if key:
            detail["key"] = key
        if value is not None:
            detail["value"] = str(value)
        super().__init__(message, status_code=None, details=detail or None)


class LMDDConnectionError(LMDDError):
    def __init__(self, message: str, host: Optional[str] = None, port: Optional[int] = None, url: Optional[str] = None) -> None:
        self.host = host
        self.port = port
        self.url = url
        detail: Dict[str, Any] = {}
        if host:
            detail["host"] = host
        if port:
            detail["port"] = port
        if url:
            detail["url"] = url
        super().__init__(f"Connection failed: {message}", status_code=None, details=detail or None)


class LMDDAuthenticationError(LMDDError):
    def __init__(self, message: str = "Authentication failed. Check your API key.", details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message, status_code=401, details=details)


class LMDDPermissionError(LMDDError):
    def __init__(self, message: str = "Permission denied", required_role: Optional[str] = None, user_roles: Optional[Sequence[str]] = None) -> None:
        self.required_role = required_role
        self.user_roles = list(user_roles) if user_roles else []
        detail: Dict[str, Any] = {}
        if required_role:
            detail["required_role"] = required_role
        if user_roles:
            detail["user_roles"] = list(user_roles)
        super().__init__(message, status_code=403, details=detail or None)


class LMDDNotFoundError(LMDDError):
    def __init__(self, resource_type: str, resource_id: str) -> None:
        self.resource_type = resource_type
        self.resource_id = resource_id
        message = f"{resource_type} not found: {resource_id}"
        detail = {"resource_type": resource_type, "resource_id": resource_id}
        super().__init__(message, status_code=404, details=detail)


class LMDDValidationError(LMDDError):
    def __init__(self, message: str = "Validation failed", errors: Optional[Dict[str, Any]] = None, field_errors: Optional[Dict[str, List[str]]] = None) -> None:
        self.errors = errors or {}
        self.field_errors = field_errors or {}
        detail: Dict[str, Any] = {}
        if errors:
            detail["errors"] = errors
        if field_errors:
            detail["field_errors"] = field_errors
        super().__init__(message, status_code=422, details=detail or None)


class LMDDRateLimitError(LMDDError):
    def __init__(self, message: str = "Rate limit exceeded", retry_after: Optional[int] = None, limit: Optional[int] = None, remaining: Optional[int] = None) -> None:
        self.retry_after = retry_after
        self.limit = limit
        self.remaining = remaining
        detail: Dict[str, Any] = {}
        if retry_after is not None:
            detail["retry_after_seconds"] = retry_after
        if limit is not None:
            detail["rate_limit"] = limit
        if remaining is not None:
            detail["remaining"] = remaining
        super().__init__(message, status_code=429, details=detail or None)


class LMDDTimeoutError(LMDDError):
    def __init__(self, message: str = "Request timed out", timeout_seconds: Optional[float] = None, operation: Optional[str] = None) -> None:
        self.timeout_seconds = timeout_seconds
        self.operation = operation
        detail: Dict[str, Any] = {}
        if timeout_seconds is not None:
            detail["timeout_seconds"] = timeout_seconds
        if operation:
            detail["operation"] = operation
        super().__init__(message, status_code=None, details=detail or None)


class LMDDServerError(LMDDError):
    def __init__(self, message: str = "Internal server error", status_code: int = 500, traceback: Optional[str] = None) -> None:
        self.traceback = traceback
        detail: Dict[str, Any] = {}
        if traceback:
            detail["traceback"] = traceback
        super().__init__(message, status_code=status_code, details=detail or None)


class LMDDModelLoadError(LMDDError):
    def __init__(self, model_id: str, reason: str, quantization: Optional[str] = None, architecture: Optional[str] = None) -> None:
        self.model_id = model_id
        self.reason = reason
        detail: Dict[str, Any] = {"model_id": model_id, "reason": reason}
        if quantization:
            detail["quantization"] = quantization
        if architecture:
            detail["architecture"] = architecture
        super().__init__(f"Failed to load model '{model_id}': {reason}", status_code=500, details=detail)


class LMDDInferenceError(LMDDError):
    def __init__(self, message: str = "Inference failed", model: Optional[str] = None, input_details: Optional[Dict[str, Any]] = None) -> None:
        self.model = model
        self.input_details = input_details
        detail: Dict[str, Any] = {}
        if model:
            detail["model"] = model
        if input_details:
            detail["input"] = input_details
        super().__init__(f"Inference failed: {message}" if not model else f"Inference failed for {model}: {message}", status_code=500, details=detail or None)


class LMDDTrainingError(LMDDError):
    def __init__(self, message: str = "Training failed", job_id: Optional[str] = None, stage: Optional[str] = None, loss: Optional[float] = None) -> None:
        self.job_id = job_id
        self.stage = stage
        self.loss = loss
        detail: Dict[str, Any] = {}
        if job_id:
            detail["job_id"] = job_id
        if stage:
            detail["stage"] = stage
        if loss is not None:
            detail["loss"] = loss
        super().__init__(message, status_code=500, details=detail or None)


class LMDDBenchmarkError(LMDDError):
    def __init__(self, message: str = "Benchmark failed", benchmark_type: Optional[str] = None, model: Optional[str] = None, split: Optional[str] = None) -> None:
        self.benchmark_type = benchmark_type
        self.model = model
        self.split = split
        detail: Dict[str, Any] = {}
        if benchmark_type:
            detail["benchmark_type"] = benchmark_type
        if model:
            detail["model"] = model
        if split:
            detail["split"] = split
        super().__init__(message, status_code=500, details=detail or None)


class LMDDJobError(LMDDError):
    def __init__(self, message: str = "Job error", job_id: Optional[str] = None, job_type: Optional[str] = None, current_status: Optional[str] = None) -> None:
        self.job_id = job_id
        self.job_type = job_type
        self.current_status = current_status
        detail: Dict[str, Any] = {}
        if job_id:
            detail["job_id"] = job_id
        if job_type:
            detail["job_type"] = job_type
        if current_status:
            detail["current_status"] = current_status
        super().__init__(message, status_code=500, details=detail or None)


class LMDDPluginError(LMDDError):
    def __init__(self, message: str = "Plugin error", plugin_name: Optional[str] = None, operation: Optional[str] = None, dependency: Optional[str] = None) -> None:
        self.plugin_name = plugin_name
        self.operation = operation
        self.dependency = dependency
        detail: Dict[str, Any] = {}
        if plugin_name:
            detail["plugin_name"] = plugin_name
        if operation:
            detail["operation"] = operation
        if dependency:
            detail["dependency"] = dependency
        super().__init__(message, status_code=500, details=detail or None)


class LMDDDatasetError(LMDDError):
    def __init__(self, message: str = "Dataset error", dataset_name: Optional[str] = None, source: Optional[str] = None, split: Optional[str] = None) -> None:
        self.dataset_name = dataset_name
        self.source = source
        self.split = split
        detail: Dict[str, Any] = {}
        if dataset_name:
            detail["dataset_name"] = dataset_name
        if source:
            detail["source"] = source
        if split:
            detail["split"] = split
        super().__init__(message, status_code=500, details=detail or None)


class LMDDStreamInterruptedError(LMDDError):
    def __init__(self, message: str = "Stream was interrupted", bytes_received: Optional[int] = None, tokens_received: Optional[int] = None) -> None:
        self.bytes_received = bytes_received
        self.tokens_received = tokens_received
        detail: Dict[str, Any] = {}
        if bytes_received is not None:
            detail["bytes_received"] = bytes_received
        if tokens_received is not None:
            detail["tokens_received"] = tokens_received
        super().__init__(message, status_code=None, details=detail or None)


class LMDDVersionError(LMDDError):
    def __init__(self, message: str, client_version: str, server_version: str) -> None:
        self.client_version = client_version
        self.server_version = server_version
        detail = {"client_version": client_version, "server_version": server_version}
        super().__init__(f"{message} (client: {client_version}, server: {server_version})", status_code=400, details=detail)


class LMDDFileError(LMDDError):
    def __init__(self, message: str = "File operation failed", file_path: Optional[str] = None, operation: Optional[str] = None) -> None:
        self.file_path = file_path
        self.operation = operation
        detail: Dict[str, Any] = {}
        if file_path:
            detail["file_path"] = file_path
        if operation:
            detail["operation"] = operation
        super().__init__(message, status_code=None, details=detail or None)
