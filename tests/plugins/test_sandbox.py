import time
from typing import Any

import pytest

from plugins.base import HallucinationMitigationPlugin
from plugins.sandbox import (
    PluginSandbox,
    ResourceLimits,
    SandboxResult,
    SandboxTimeoutError,
    SandboxMemoryError,
    SandboxExecutionError,
)


class FastPlugin(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "fast"

    @property
    def version(self) -> str:
        return "1.0"

    def fast_fn(self) -> str:
        return "done"


class SlowPlugin(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "slow"

    @property
    def version(self) -> str:
        return "1.0"

    def slow_fn(self) -> str:
        time.sleep(10)
        return "never"


class ErrorPlugin(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "error"

    @property
    def version(self) -> str:
        return "1.0"

    def error_fn(self) -> None:
        raise ValueError("plugin error")


class MemoryPlugin(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "memory"

    @property
    def version(self) -> str:
        return "1.0"

    def alloc_fn(self) -> None:
        data: list[bytes] = []
        for _ in range(100):
            data.append(bytearray(1024 * 1024))


class HooksPlugin(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "hooks_plugin"

    @property
    def version(self) -> str:
        return "1.0"

    def my_custom_hook(self) -> str:
        return "custom_hook_called"


class TestResourceLimits:
    def test_default_limits(self):
        limits = ResourceLimits.default()
        assert limits.timeout_seconds == 30.0
        assert limits.max_memory_mb == 2048.0

    def test_restrictive_limits(self):
        limits = ResourceLimits.restrictive()
        assert limits.timeout_seconds == 5.0
        assert limits.max_memory_mb == 512.0

    def test_permissive_limits(self):
        limits = ResourceLimits.permissive()
        assert limits.timeout_seconds == 120.0
        assert limits.max_memory_mb == 8192.0

    def test_custom_limits(self):
        limits = ResourceLimits(timeout_seconds=10.0, max_memory_mb=1024.0)
        assert limits.timeout_seconds == 10.0
        assert limits.max_memory_mb == 1024.0


class TestSandboxResult:
    def test_ok(self):
        result = SandboxResult.ok("value", execution_time=1.5)
        assert result.success is True
        assert result.result == "value"
        assert result.execution_time == 1.5
        assert result.error is None

    def test_fail(self):
        result = SandboxResult.fail("error msg", traceback_str="trace")
        assert result.success is False
        assert result.error == "error msg"
        assert result.traceback == "trace"


class TestPluginSandbox:
    def test_run_success(self):
        plugin = FastPlugin()
        sandbox = PluginSandbox(plugin)
        result = sandbox.run(plugin.fast_fn)
        assert result.success
        assert result.result == "done"

    def test_run_timeout(self):
        plugin = SlowPlugin()
        limits = ResourceLimits(timeout_seconds=0.1)
        sandbox = PluginSandbox(plugin, limits=limits)
        result = sandbox.run(plugin.slow_fn)
        assert not result.success
        assert "timed out" in (result.error or "")

    def test_run_error(self):
        plugin = ErrorPlugin()
        sandbox = PluginSandbox(plugin)
        result = sandbox.run(plugin.error_fn)
        assert not result.success
        assert "plugin error" in (result.error or "")

    def test_run_hook_safe(self):
        plugin = HooksPlugin()
        sandbox = PluginSandbox(plugin)
        result = sandbox.run_hook_safe("my_custom_hook")
        assert result.success
        assert result.result == "custom_hook_called"

    def test_run_hook_safe_missing(self):
        plugin = FastPlugin()
        sandbox = PluginSandbox(plugin)
        result = sandbox.run_hook_safe("nonexistent_hook")
        assert not result.success
        assert "no such hook" in (result.error or "").lower() or "has no hook" in (result.error or "")

    def test_timed_out_flag(self):
        plugin = SlowPlugin()
        limits = ResourceLimits(timeout_seconds=0.05)
        sandbox = PluginSandbox(plugin, limits=limits)
        assert sandbox.timed_out() is False
        sandbox.run(plugin.slow_fn)
        assert sandbox.timed_out() is True

    def test_reset(self):
        plugin = SlowPlugin()
        limits = ResourceLimits(timeout_seconds=0.05)
        sandbox = PluginSandbox(plugin, limits=limits)
        sandbox.run(plugin.slow_fn)
        assert sandbox.timed_out() is True
        sandbox.reset()
        assert sandbox.timed_out() is False

    def test_plugin_property(self):
        plugin = FastPlugin()
        sandbox = PluginSandbox(plugin)
        assert sandbox.plugin is plugin

    def test_limits_property(self):
        plugin = FastPlugin()
        limits = ResourceLimits.restrictive()
        sandbox = PluginSandbox(plugin, limits=limits)
        assert sandbox.limits is limits

    def test_set_limits(self):
        plugin = FastPlugin()
        sandbox = PluginSandbox(plugin)
        new_limits = ResourceLimits.restrictive()
        sandbox.set_limits(new_limits)
        assert sandbox.limits is new_limits

    def test_check_memory_returns_float(self):
        plugin = FastPlugin()
        sandbox = PluginSandbox(plugin)
        memory = sandbox.check_memory()
        assert isinstance(memory, float)

    def test_run_hook_safe_nonexistent_hook(self):
        plugin = FastPlugin()
        sandbox = PluginSandbox(plugin)
        result = sandbox.run_hook_safe("nonexistent_hook")
        assert not result.success

    def test_sandbox_execution_error_attributes(self):
        try:
            try:
                raise ValueError("original error")
            except ValueError as exc:
                raise SandboxExecutionError("my_plugin", exc)
        except SandboxExecutionError as e:
            assert e.plugin_name == "my_plugin"
            assert "original error" in str(e)
