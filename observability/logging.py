import gzip
import io
import json
import logging
import os
import re
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Set


LOG_LEVELS: Dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


class LogRotator:
    def __init__(self, max_bytes: int = 10 * 1024 * 1024, backup_count: int = 5,
                 compress: bool = True) -> None:
        self.max_bytes = max_bytes
        self.backup_count = backup_count
        self.compress = compress

    def rotate_if_needed(self, path: str) -> None:
        if not os.path.isfile(path):
            return
        size = os.path.getsize(path)
        if size < self.max_bytes:
            return
        for i in range(self.backup_count - 1, 0, -1):
            src = f"{path}.{i}"
            dst = f"{path}.{i + 1}"
            if os.path.isfile(src):
                os.rename(src, dst)
        if self.compress:
            compressed = f"{path}.1.gz"
            with open(path, "rb") as f_in:
                with gzip.open(compressed, "wb") as f_out:
                    f_out.write(f_in.read())
            with open(path, "w", encoding="utf-8") as f:
                f.write("")
        else:
            os.rename(path, f"{path}.1")


class LogBuffer:
    def __init__(self, max_records: int = 1000) -> None:
        self._records: deque = deque(maxlen=max_records)
        self._lock = threading.Lock()

    def append(self, record: Dict[str, Any]) -> None:
        with self._lock:
            self._records.append(record)

    def flush(self, output_path: str, rotator: Optional[LogRotator] = None) -> int:
        if rotator:
            rotator.rotate_if_needed(output_path)
        count = 0
        with self._lock:
            records = list(self._records)
            self._records.clear()
        if not records:
            return 0
        mode = "a" if os.path.isfile(output_path) else "w"
        with open(output_path, "a", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, default=str) + "\n")
                count += 1
        return count

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._records)

    def get_all(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._records)


class StructuredLogger:
    def __init__(self, name: str, level: int = logging.INFO,
                 output_path: Optional[str] = None,
                 buffer_size: int = 0,
                 rotator: Optional[LogRotator] = None) -> None:
        self._name = name
        self._level = level
        self._logger = logging.getLogger(name)
        self._logger.setLevel(level)
        self._logger.handlers.clear()
        self._local = threading.local()
        self._local.context: Dict[str, Any] = {}
        self._local.exclude_keys: Set[str] = set()
        handler: logging.Handler
        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
            handler = logging.FileHandler(output_path, mode="a", encoding="utf-8")
        else:
            handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        self._logger.addHandler(handler)
        self._output_path = output_path
        self._buffer = LogBuffer(buffer_size) if buffer_size > 0 else None
        self._rotator = rotator
        self._json_enc = JsonEncoder

    @property
    def name(self) -> str:
        return self._name

    @property
    def level(self) -> int:
        return self._level

    def bind(self, **kwargs: Any) -> "StructuredLogger":
        self._local.context.update(kwargs)
        return self

    def unbind(self, *keys: str) -> "StructuredLogger":
        for key in keys:
            self._local.context.pop(key, None)
        return self

    def clear_context(self) -> None:
        self._local.context.clear()

    def exclude_from_context(self, *keys: str) -> None:
        self._local.exclude_keys.update(keys)

    def include_in_context(self, *keys: str) -> None:
        for key in keys:
            self._local.exclude_keys.discard(key)

    @contextmanager
    def context(self, **kwargs: Any) -> Iterator["StructuredLogger"]:
        saved = dict(self._local.context)
        saved_exclude = set(self._local.exclude_keys)
        self._local.context.update(kwargs)
        try:
            yield self
        finally:
            self._local.context = saved
            self._local.exclude_keys = saved_exclude

    @contextmanager
    def trace_context(self, trace_id: str, span_id: Optional[str] = None) -> Iterator["StructuredLogger"]:
        ctx = {"trace_id": trace_id}
        if span_id:
            ctx["span_id"] = span_id
        with self.context(**ctx):
            yield self

    def _build_record(self, level: str, event: str, **extra: Any) -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        ts = now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"
        record: Dict[str, Any] = {
            "timestamp": ts,
            "level": level,
            "event": event,
            "logger": self._name,
        }
        for k, v in self._local.context.items():
            if k not in self._local.exclude_keys:
                record[k] = v
        record.update(extra)
        if "error" in record and record["error"] is not None:
            record["error"] = str(record["error"])
        if "duration_ms" in record and record["duration_ms"] is not None:
            record["duration_ms"] = round(float(record["duration_ms"]), 2)
        return record

    def _log(self, level: str, event: str, **extra: Any) -> None:
        if LOG_LEVELS.get(level, logging.INFO) < self._level:
            return
        record = self._build_record(level, event, **extra)
        line = _json_serialize(record)
        if self._buffer is not None:
            self._buffer.append(record)
        log_fn = getattr(self._logger, level.lower(), self._logger.info)
        log_fn(line)
        if not self._buffer and self._output_path and self._rotator:
            self._rotator.rotate_if_needed(self._output_path)

    def info(self, event: str, **extra: Any) -> None:
        self._log("INFO", event, **extra)

    def warning(self, event: str, **extra: Any) -> None:
        self._log("WARNING", event, **extra)

    def error(self, event: str, **extra: Any) -> None:
        self._log("ERROR", event, **extra)

    def debug(self, event: str, **extra: Any) -> None:
        self._log("DEBUG", event, **extra)

    def critical(self, event: str, **extra: Any) -> None:
        self._log("CRITICAL", event, **extra)

    def flush_buffer(self) -> int:
        if self._buffer and self._output_path:
            return self._buffer.flush(self._output_path, self._rotator)
        return 0

    def get_buffered_records(self) -> List[Dict[str, Any]]:
        if self._buffer:
            return self._buffer.get_all()
        return []

    def log_inference(self, model_id: str, duration_ms: float, token_count: int,
                      tokens_per_second: float,
                      mad_weights: Optional[Dict[str, float]] = None,
                      lime_visual_ratio: Optional[float] = None,
                      lime_boost_applied: bool = False,
                      ara_amplified: bool = False,
                      avcr_interruptions: int = 0,
                      peak_gpu_memory_mb: Optional[float] = None,
                      error: Optional[str] = None,
                      attention_data: Optional[Dict[str, Any]] = None,
                      **extra: Any) -> None:
        self.info("inference.complete",
                  model_id=model_id, duration_ms=duration_ms,
                  token_count=token_count, tokens_per_second=tokens_per_second,
                  mad_weights=mad_weights, lime_visual_ratio=lime_visual_ratio,
                  lime_boost_applied=lime_boost_applied,
                  ara_amplified=ara_amplified,
                  avcr_interruptions=avcr_interruptions,
                  peak_gpu_memory_mb=peak_gpu_memory_mb,
                  error=error, attention_data=attention_data,
                  **extra)

    def log_training(self, model_id: str, epoch: int, step: int,
                     loss: float, learning_rate: float,
                     grad_norm: Optional[float] = None,
                     **extra: Any) -> None:
        self.info("training.step",
                  model_id=model_id, epoch=epoch, step=step,
                  loss=loss, learning_rate=learning_rate,
                  grad_norm=grad_norm, **extra)

    def log_system(self, event: str, **extra: Any) -> None:
        self.info(f"system.{event}", **extra)

    def log_benchmark(self, benchmark_name: str, model_id: str,
                      metrics: Dict[str, float], **extra: Any) -> None:
        self.info("benchmark.complete",
                  benchmark_name=benchmark_name, model_id=model_id,
                  metrics=metrics, **extra)

    @staticmethod
    def generate_trace_id() -> str:
        return uuid.uuid4().hex[:16]

    @staticmethod
    def get_iso_timestamp() -> str:
        now = datetime.now(timezone.utc)
        return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"

    @staticmethod
    def parse_log_line(line: str) -> Optional[Dict[str, Any]]:
        line = line.strip()
        if not line:
            return None
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            return None

    @staticmethod
    def filter_logs(records: List[Dict[str, Any]], level: Optional[str] = None,
                    event: Optional[str] = None,
                    **filters: Any) -> List[Dict[str, Any]]:
        result = list(records)
        if level:
            result = [r for r in result if r.get("level") == level.upper()]
        if event:
            pattern = re.compile(event.replace("*", ".*"), re.IGNORECASE)
            result = [r for r in result if pattern.search(r.get("event", ""))]
        for key, value in filters.items():
            result = [r for r in result if r.get(key) == value]
        return result


class JsonEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> str:
        if isinstance(obj, (set, frozenset)):
            return list(obj)
        if isinstance(obj, bytes):
            return obj.decode("utf-8", errors="replace")
        return str(obj)


def _json_serialize(record: Dict[str, Any]) -> str:
    return json.dumps(record, cls=JsonEncoder, default=str)


def get_logger(name: str, level: int = logging.INFO,
               output_path: Optional[str] = None,
               buffer_size: int = 0,
               rotator: Optional[LogRotator] = None) -> StructuredLogger:
    return StructuredLogger(
        name, level=level, output_path=output_path,
        buffer_size=buffer_size, rotator=rotator,
    )
