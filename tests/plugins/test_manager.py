import tempfile
from pathlib import Path
from typing import Any

import pytest

from plugins.base import HallucinationMitigationPlugin
from plugins.manager import (
    PluginManager,
    DependencyCycleError,
    DependencyMissingError,
    PluginExecutionError,
)
from plugins.registry import PluginRegistry


class PluginAlpha(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "alpha"

    @property
    def version(self) -> str:
        return "1.0"

    @property
    def dependencies(self) -> list[str]:
        return []


class PluginBeta(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "beta"

    @property
    def version(self) -> str:
        return "1.0"

    @property
    def dependencies(self) -> list[str]:
        return ["alpha"]


class PluginGamma(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "gamma"

    @property
    def version(self) -> str:
        return "1.0"

    @property
    def dependencies(self) -> list[str]:
        return ["beta", "alpha"]


class PluginWithCycle(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "cycle"

    @property
    def version(self) -> str:
        return "1.0"

    @property
    def dependencies(self) -> list[str]:
        return ["cycle"]


class PluginFailingBefore(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "fail_before"

    @property
    def version(self) -> str:
        return "1.0"

    def on_before_generate(self, model, inputs, pipeline_ctx) -> None:
        raise ValueError("before hook failed")


class PluginFailingPerToken(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "fail_token"

    @property
    def version(self) -> str:
        return "1.0"

    def on_per_token(self, model, logits, past_key_values, pipeline_ctx, step):
        raise ValueError("per_token hook failed")


class PluginModifyingLogits(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "modifier"

    @property
    def version(self) -> str:
        return "1.0"

    def on_per_token(self, model, logits, past_key_values, pipeline_ctx, step):
        from plugins.base import LogitTransform
        return LogitTransform.modified("modified_" + str(logits))


class TestPluginManager:
    @pytest.fixture
    def registry(self):
        reg = PluginRegistry()
        reg.register_class(PluginAlpha)
        reg.register_class(PluginBeta)
        reg.register_class(PluginGamma)
        return reg

    @pytest.fixture
    def manager(self, registry):
        mgr = PluginManager(registry)
        mgr.load_all()
        return mgr

    def test_load_all(self, registry):
        mgr = PluginManager(registry)
        instances = mgr.load_all()
        assert len(instances) == 3

    def test_enable_disable(self, manager):
        assert manager.is_enabled("alpha")
        manager.disable("alpha")
        assert not manager.is_enabled("alpha")
        assert "alpha" not in {p.name for p in manager.enabled_plugins}
        manager.enable("alpha")
        assert manager.is_enabled("alpha")

    def test_enable_disabled_toggle(self, manager):
        manager.disable("alpha")
        assert not manager.is_enabled("alpha")
        manager.enable("alpha")
        assert manager.is_enabled("alpha")

    def test_disable_not_registered_raises(self, manager):
        with pytest.raises(KeyError):
            manager.disable("nonexistent")

    def test_enable_not_registered_raises(self, manager):
        with pytest.raises(KeyError):
            manager.enable("nonexistent")

    def test_enabled_plugins_property(self, manager):
        enabled = manager.enabled_plugins
        assert len(enabled) == 3
        manager.disable("alpha")
        enabled = manager.enabled_plugins
        assert len(enabled) == 2
        assert "alpha" not in {p.name for p in enabled}

    def test_disabled_plugins_property(self, manager):
        assert len(manager.disabled_plugins) == 0
        manager.disable("alpha")
        assert len(manager.disabled_plugins) == 1
        assert manager.disabled_plugins[0].name == "alpha"

    def test_resolve_dependencies_simple(self, registry):
        mgr = PluginManager(registry)
        order = mgr.resolve_dependencies()
        assert order.index("alpha") < order.index("beta")
        assert order.index("alpha") < order.index("gamma")
        assert order.index("beta") < order.index("gamma")

    def test_resolve_dependencies_subset(self, registry):
        mgr = PluginManager(registry)
        order = mgr.resolve_dependencies(["beta"])
        assert order == ["alpha", "beta"]

    def test_resolve_cycle_detected(self, registry):
        registry.register_class(PluginWithCycle)
        mgr = PluginManager(registry)
        with pytest.raises(DependencyCycleError):
            mgr.resolve_dependencies()

    def test_resolve_missing_dependency(self, registry):
        reg = PluginRegistry()
        reg.register_class(PluginBeta)
        mgr = PluginManager(reg)
        with pytest.raises(DependencyMissingError):
            mgr.resolve_dependencies()

    def test_execute_before_generate(self, manager):
        pipeline_ctx: dict[str, Any] = {}
        manager.execute_before_generate(None, {}, pipeline_ctx)
        assert pipeline_ctx == {}

    def test_execute_before_generate_failure(self, registry):
        registry.register_class(PluginFailingBefore)
        mgr = PluginManager(registry)
        mgr.load_all()
        with pytest.raises(PluginExecutionError) as excinfo:
            mgr.execute_before_generate(None, {}, {})
        assert "fail_before" in str(excinfo.value)

    def test_execute_per_token_chain(self, manager):
        pipeline_ctx: dict[str, Any] = {}
        result = manager.execute_per_token(None, "base_logits", None, pipeline_ctx, 0)
        assert result == "base_logits"

    def test_execute_per_token_with_modifier(self, registry):
        registry.register_class(PluginModifyingLogits)
        mgr = PluginManager(registry)
        mgr.load_all()
        result = mgr.execute_per_token(None, "base_logits", None, {}, 0)
        assert "modified" in str(result)

    def test_execute_per_token_failure(self, registry):
        registry.register_class(PluginFailingPerToken)
        mgr = PluginManager(registry)
        mgr.load_all()
        with pytest.raises(PluginExecutionError) as excinfo:
            mgr.execute_per_token(None, "logits", None, {}, 0)
        assert "fail_token" in str(excinfo.value)

    def test_execute_after_generate(self, manager):
        result = manager.execute_after_generate(None, "outputs", {})
        assert result is None

    def test_execute_disabled_plugin_skipped(self, manager):
        manager.disable("alpha")
        pipeline_ctx: dict[str, Any] = {}
        manager.execute_before_generate(None, {}, pipeline_ctx)
        assert pipeline_ctx == {}

    def test_install_directory(self, registry):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "my_plugin"
            src.mkdir()
            (src / "__init__.py").write_text(
                "from plugins.base import HallucinationMitigationPlugin\n"
                "class MyPlugin(HallucinationMitigationPlugin):\n"
                "    @property\n"
                "    def name(self): return 'my_plugin'\n"
                "    @property\n"
                "    def version(self): return '1.0'\n"
            )
            mgr = PluginManager(registry)
            with tempfile.TemporaryDirectory() as install_dir:
                mgr.set_install_path(Path(install_dir))
                msg = mgr.install(str(src))
                assert "Installed" in msg
                assert (Path(install_dir) / "my_plugin").exists()

    def test_install_single_file(self, registry):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "single_plugin.py"
            src.write_text(
                "from plugins.base import HallucinationMitigationPlugin\n"
                "class SinglePlugin(HallucinationMitigationPlugin):\n"
                "    @property\n"
                "    def name(self): return 'single'\n"
                "    @property\n"
                "    def version(self): return '1.0'\n"
            )
            mgr = PluginManager(registry)
            with tempfile.TemporaryDirectory() as install_dir:
                mgr.set_install_path(Path(install_dir))
                msg = mgr.install(str(src))
                assert "Installed" in msg
                assert (Path(install_dir) / "single_plugin.py").exists()

    def test_install_invalid_source(self, manager):
        with pytest.raises(ValueError, match="Unsupported"):
            manager.install("unknown.invalid")

    def test_remove_plugin(self, manager):
        manager.remove("alpha")
        assert "alpha" not in manager.registry.plugin_names
        assert "alpha" not in {p.name for p in manager.enabled_plugins}

    def test_set_install_path(self, manager):
        p = Path("/tmp/test_plugins")
        manager.set_install_path(p)
        assert manager._install_path == p

    def test_registry_property(self, manager, registry):
        assert manager.registry is registry

    def test_execute_with_dependency_order(self, registry):
        reg = PluginRegistry()
        reg.register_class(PluginAlpha)
        reg.register_class(PluginBeta)
        mgr = PluginManager(reg)
        mgr.load_all()
        call_order: list[str] = []

        class TrackingAlpha(PluginAlpha):
            def on_before_generate(self, model, inputs, pipeline_ctx) -> None:
                call_order.append("alpha")

        class TrackingBeta(PluginBeta):
            def on_before_generate(self, model, inputs, pipeline_ctx) -> None:
                call_order.append("beta")

        reg._classes["alpha"] = TrackingAlpha
        reg._classes["beta"] = TrackingBeta
        mgr.load_all()
        pipeline_ctx: dict[str, Any] = {}
        mgr.execute_before_generate(None, {}, pipeline_ctx)
        assert call_order == ["alpha", "beta"]

    def test_install_directory_twice_overwrites(self, registry):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "dup_plugin"
            src.mkdir()
            (src / "__init__.py").write_text("# test")
            mgr = PluginManager(registry)
            with tempfile.TemporaryDirectory() as install_dir:
                mgr.set_install_path(Path(install_dir))
                mgr.install(str(src))
                mgr.install(str(src))
                assert (Path(install_dir) / "dup_plugin").exists()

    def test_get_install_path_default(self, manager):
        path = manager._get_install_path()
        assert ".config" in str(path) or "lmdd" in str(path)

    def test_execution_error_attributes(self):
        try:
            try:
                raise ValueError("test error")
            except ValueError as exc:
                raise PluginExecutionError("test_plugin", "on_before_generate", exc)
        except PluginExecutionError as e:
            assert e.plugin_name == "test_plugin"
            assert e.hook == "on_before_generate"
            assert "test error" in str(e)
