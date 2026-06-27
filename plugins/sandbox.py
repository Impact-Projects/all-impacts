import faulthandler
import logging
import signal
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, TypeVar

from plugins.base import HallucinationMitigationPlugin

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class ResourceLimits:
    timeout_seconds: float = 30.0
    max_memory_mb: float = 2048.0
    max_output_length: int = 100000
    max_iterations: int = 10000

    @classmethod
    def default(cls) -> "ResourceLimits":
        return cls()

    @classmethod
    def restrictive(cls) -> "ResourceLimits":
        return cls(
            timeout_seconds=5.0,
            max_memory_mb=512.0,
            max_output_length=10000,
            max_iterations=1000,
        )

    @classmethod
    def permissive(cls) -> "ResourceLimits":
        return cls(
            timeout_seconds=120.0,
            max_memory_mb=8192.0,
            max_output_length=500000,
            max_iterations=100000,
        )


class SandboxTimeoutError(Exception):
    pass


class SandboxMemoryError(Exception):
    pass


class SandboxExecutionError(Exception):
    def __init__(self, plugin_name: str, original_exception: Exception) -> None:
        self.plugin_name = plugin_name
        self.original_exception = original_exception
        super().__init__(
            f"Plugin '{plugin_name}' raised an error: {original_exception}"
        )


@dataclass
class SandboxResult:
    success: bool
    result: Any = None
    error: Optional[str] = None
    traceback: Optional[str] = None
    execution_time: float = 0.0

    @classmethod
    def ok(cls, result: Any, execution_time: float = 0.0) -> "SandboxResult":
        return cls(success=True, result=result, execution_time=execution_time)

    @classmethod
    def fail(
        cls,
        error: str,
        traceback_str: Optional[str] = None,
        execution_time: float = 0.0,
    ) -> "SandboxResult":
        return cls(
            success=False, error=error,
            traceback=traceback_str, execution_time=execution_time,
        )


class PluginSandbox:
    def __init__(
        self,
        plugin: HallucinationMitigationPlugin,
        limits: Optional[ResourceLimits] = None,
    ) -> None:
        self._plugin = plugin
        self._limits = limits or ResourceLimits.default()
        self._interrupt_lock = threading.Lock()
        self._timed_out = False

    @property
    def plugin(self) -> HallucinationMitigationPlugin:
        return self._plugin

    @property
    def limits(self) -> ResourceLimits:
        return self._limits

    def set_limits(self, limits: ResourceLimits) -> None:
        self._limits = limits

    def run(
        self,
        fn: Callable[..., T],
        *args: Any,
        **kwargs: Any,
    ) -> SandboxResult:
        self._timed_out = False
        start = time.monotonic()
        result_container: list[T] = []
        error_container: list[Exception] = []
        traceback_container: list[str] = []

        def target() -> None:
            try:
                faulthandler.enable()
                result_container.append(fn(*args, **kwargs))
            except Exception as exc:
                error_container.append(exc)
                traceback_container.append(traceback.format_exc())

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        thread.join(timeout=self._limits.timeout_seconds)

        elapsed = time.monotonic() - start

        if thread.is_alive():
            with self._interrupt_lock:
                self._timed_out = True
            return SandboxResult.fail(
                error=(
                    f"Plugin '{self._plugin.name}' timed out after "
                    f"{self._limits.timeout_seconds}s"
                ),
                execution_time=elapsed,
            )

        if error_container:
            exc = error_container[0]
            tb = traceback_container[0] if traceback_container else None
            if isinstance(exc, MemoryError):
                return SandboxResult.fail(
                    error=(
                        f"Plugin '{self._plugin.name}' ran out of memory "
                        f"(limit: {self._limits.max_memory_mb}MB)"
                    ),
                    traceback_str=tb,
                    execution_time=elapsed,
                )
            return SandboxResult.fail(
                error=str(exc),
                traceback_str=tb,
                execution_time=elapsed,
            )

        return SandboxResult.ok(result_container[0], execution_time=elapsed)

    def run_hook_safe(
        self,
        hook_name: str,
        *args: Any,
        **kwargs: Any,
    ) -> SandboxResult:
        fn = getattr(self._plugin, hook_name, None)
        if fn is None:
            return SandboxResult.fail(
                error=f"Plugin '{self._plugin.name}' has no hook '{hook_name}'"
            )
        return self.run(fn, *args, **kwargs)

    def check_memory(self) -> float:
        try:
            import psutil
            process = psutil.Process()
            memory_info = process.memory_info()
            memory_mb = memory_info.rss / (1024 * 1024)
            if memory_mb > self._limits.max_memory_mb:
                raise SandboxMemoryError(
                    f"Memory usage {memory_mb:.1f}MB exceeds limit "
                    f"{self._limits.max_memory_mb}MB"
                )
            return memory_mb
        except ImportError:
            return 0.0

    def timed_out(self) -> bool:
        return self._timed_out

    def reset(self) -> None:
        self._timed_out = False
