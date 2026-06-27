import contextlib
import json
import os
import threading
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Generator, List, Optional


_current_trace_id: ContextVar[Optional[str]] = ContextVar("_current_trace_id", default=None)
_current_span_id: ContextVar[Optional[str]] = ContextVar("_current_span_id", default=None)


class Span:
    def __init__(self, span_id: str, parent_id: Optional[str], operation: str,
                 trace_id: str, tags: Optional[Dict[str, Any]] = None) -> None:
        self.span_id = span_id
        self.parent_id = parent_id
        self.operation = operation
        self.trace_id = trace_id
        self.tags = dict(tags or {})
        self.start_time: float = time.monotonic()
        self.end_time: Optional[float] = None
        self.status: str = "ok"
        self.error: Optional[str] = None
        self.children: List["Span"] = []
        self._closed: bool = False
        self._logs: List[Dict[str, Any]] = []

    def finish(self, status: str = "ok", error: Optional[str] = None) -> None:
        self.end_time = time.monotonic()
        self.status = status
        self.error = error
        self._closed = True

    def log(self, event: str, **fields: Any) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
        }
        record.update(fields)
        self._logs.append(record)

    def set_tag(self, key: str, value: Any) -> None:
        self.tags[key] = value

    @property
    def duration_ms(self) -> float:
        end = self.end_time if self._closed else time.monotonic()
        return (end - self.start_time) * 1000.0

    @property
    def is_closed(self) -> bool:
        return self._closed

    def to_dict(self) -> Dict[str, Any]:
        return {
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "trace_id": self.trace_id,
            "operation": self.operation,
            "tags": dict(self.tags),
            "duration_ms": round(self.duration_ms, 3),
            "start_time": self.start_time,
            "end_time": self.end_time,
            "status": self.status,
            "error": self.error,
            "children": [c.to_dict() for c in self.children],
            "logs": list(self._logs),
        }

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)


class SpanExporter:
    def export(self, span: Span) -> None:
        ...


class ConsoleSpanExporter(SpanExporter):
    def export(self, span: Span) -> None:
        print(json.dumps(span.to_dict(), default=str))


class FileSpanExporter(SpanExporter):
    def __init__(self, path: str) -> None:
        self._path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

    def export(self, span: Span) -> None:
        with open(self._path, "a", encoding="utf-8") as f:
            f.write(span.to_json() + "\n")


class Tracer:
    def __init__(self, service_name: str = "lmdd") -> None:
        self._service_name = service_name
        self._lock = threading.Lock()
        self._spans: Dict[str, Span] = {}
        self._exporters: List[SpanExporter] = []
        self._span_processors: List[Callable[[Span], None]] = []

    @property
    def service_name(self) -> str:
        return self._service_name

    def add_exporter(self, exporter: SpanExporter) -> None:
        self._exporters.append(exporter)

    def add_span_processor(self, processor: Callable[[Span], None]) -> None:
        self._span_processors.append(processor)

    @staticmethod
    def _generate_id(length: int = 16) -> str:
        return uuid.uuid4().hex[:length]

    def start_trace(self, operation: str,
                    tags: Optional[Dict[str, Any]] = None) -> Span:
        trace_id = self._generate_id()
        span_id = self._generate_id()
        span = Span(span_id=span_id, parent_id=None, operation=operation,
                    trace_id=trace_id, tags=tags)
        _current_trace_id.set(trace_id)
        _current_span_id.set(span_id)
        with self._lock:
            self._spans[span_id] = span
        return span

    def start_span(self, operation: str,
                   tags: Optional[Dict[str, Any]] = None,
                   parent: Optional[Span] = None) -> Span:
        trace_id = _current_trace_id.get()
        parent_id = _current_span_id.get()
        if trace_id is None:
            trace_id = self._generate_id()
        span_id = self._generate_id()
        span = Span(span_id=span_id, parent_id=parent_id,
                    operation=operation, trace_id=trace_id, tags=tags)
        if parent is not None:
            parent.children.append(span)
        _current_span_id.set(span_id)
        with self._lock:
            self._spans[span_id] = span
        return span

    def end_span(self, span: Span, status: str = "ok",
                 error: Optional[str] = None) -> None:
        span.finish(status=status, error=error)
        for processor in self._span_processors:
            try:
                processor(span)
            except Exception:
                pass
        for exporter in self._exporters:
            try:
                exporter.export(span)
            except Exception:
                pass
        if span.parent_id:
            _current_span_id.set(span.parent_id)
        else:
            _current_trace_id.set(None)
            _current_span_id.set(None)

    @contextlib.contextmanager
    def trace(self, operation: str,
              tags: Optional[Dict[str, Any]] = None) -> Generator[Span, None, None]:
        span = self.start_trace(operation, tags=tags)
        try:
            yield span
        except Exception as exc:
            self.end_span(span, status="error", error=str(exc))
            raise
        else:
            self.end_span(span, status="ok")

    @contextlib.contextmanager
    def span(self, operation: str,
             tags: Optional[Dict[str, Any]] = None) -> Generator[Span, None, None]:
        parent_id = _current_span_id.get()
        parent = self._spans.get(parent_id) if parent_id else None
        span = self.start_span(operation, tags=tags, parent=parent)
        try:
            yield span
        except Exception as exc:
            self.end_span(span, status="error", error=str(exc))
            raise
        else:
            self.end_span(span, status="ok")

    def get_trace_spans(self, trace_id: str) -> List[Span]:
        with self._lock:
            return [s for s in self._spans.values() if s.trace_id == trace_id]

    def get_span(self, span_id: str) -> Optional[Span]:
        with self._lock:
            return self._spans.get(span_id)

    def get_current_trace_id(self) -> Optional[str]:
        return _current_trace_id.get()

    def get_current_span_id(self) -> Optional[str]:
        return _current_span_id.get()

    def trace_to_dict(self, trace_id: str) -> Optional[Dict[str, Any]]:
        spans = self.get_trace_spans(trace_id)
        if not spans:
            return None
        root = next((s for s in spans if s.parent_id is None), spans[0])
        return root.to_dict()

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()


_default_tracer = Tracer()


def get_default_tracer() -> Tracer:
    return _default_tracer
