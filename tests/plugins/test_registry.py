import importlib
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

import pytest

from plugins.base import HallucinationMitigationPlugin
from plugins.registry import PluginRegistry, PluginDiscoveryResult


class MockPluginA(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "mock_a"

    @property
    def version(self) -> str:
        return "1.0.0"


class MockPluginB(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "mock_b"

    @property
    def version(self) -> str:
        return "2.0.0"

    @property
    def dependencies(self) -> list[str]:
        return ["mock_a"]


class BrokenPlugin(HallucinationMitigationPlugin):
    def __init__(self) -> None:
        raise RuntimeError("Cannot instantiate")


class AbstractPluginChild(HallucinationMitigationPlugin):
    pass


class TestPluginRegistry:
    def test_register_class(self):
        registry = PluginRegistry()
        registry.register_class(MockPluginA)
        assert "mock_a" in registry.plugin_names

    def test_register_twice_raises(self):
        registry = PluginRegistry()
        registry.register_class(MockPluginA)
        with pytest.raises(ValueError, match="already registered"):
            registry.register_class(MockPluginA)

    def test_register_non_plugin_raises(self):
        registry = PluginRegistry()
        with pytest.raises(TypeError, match="must extend"):
            registry.register_class(dict)  # type: ignore

    def test_register_abstract_raises(self):
        registry = PluginRegistry()
        with pytest.raises(TypeError, match="abstract"):
            registry.register_class(AbstractPluginChild)

    def test_register_broken_plugin_raises(self):
        registry = PluginRegistry()
        with pytest.raises(RuntimeError, match="Cannot instantiate"):
            registry.register_class(BrokenPlugin)

    def test_unregister_plugin(self):
        registry = PluginRegistry()
        registry.register_class(MockPluginA)
        registry.instantiate("mock_a")
        registry.unregister("mock_a")
        assert "mock_a" not in registry.plugin_names
        assert registry.get_instance("mock_a") is None

    def test_get_class(self):
        registry = PluginRegistry()
        registry.register_class(MockPluginA)
        assert registry.get_class("mock_a") is MockPluginA
        assert registry.get_class("nonexistent") is None

    def test_get_instance(self):
        registry = PluginRegistry()
        registry.register_class(MockPluginA)
        inst = registry.instantiate("mock_a")
        assert registry.get_instance("mock_a") is inst
        assert registry.get_instance("nonexistent") is None

    def test_instantiate(self):
        registry = PluginRegistry()
        registry.register_class(MockPluginA)
        inst = registry.instantiate("mock_a")
        assert isinstance(inst, MockPluginA)
        assert inst.name == "mock_a"

    def test_instantiate_caches(self):
        registry = PluginRegistry()
        registry.register_class(MockPluginA)
        inst1 = registry.instantiate("mock_a")
        inst2 = registry.instantiate("mock_a")
        assert inst1 is inst2

    def test_instantiate_nonexistent_raises(self):
        registry = PluginRegistry()
        with pytest.raises(KeyError, match="not registered"):
            registry.instantiate("nonexistent")

    def test_instantiate_all(self):
        registry = PluginRegistry()
        registry.register_class(MockPluginA)
        registry.register_class(MockPluginB)
        instances = registry.instantiate_all()
        assert len(instances) == 2
        names = {p.name for p in instances}
        assert names == {"mock_a", "mock_b"}

    def test_instantiate_all_skips_broken(self):
        registry = PluginRegistry()
        registry.register_class(MockPluginA)
        registry.register_class(BrokenPlugin)
        instances = registry.instantiate_all()
        assert len(instances) == 1
        assert instances[0].name == "mock_a"

    def test_loaded_instances(self):
        registry = PluginRegistry()
        registry.register_class(MockPluginA)
        assert registry.loaded_instances == []
        registry.instantiate("mock_a")
        assert len(registry.loaded_instances) == 1

    def test_clear(self):
        registry = PluginRegistry()
        registry.register_class(MockPluginA)
        registry.instantiate("mock_a")
        registry.clear()
        assert registry.plugin_names == []
        assert registry.loaded_instances == []

    def test_discover_entry_points_empty(self):
        registry = PluginRegistry()
        registry.set_entry_point_group("nonexistent.group")
        results = registry.discover_entry_points()
        assert isinstance(results, list)

    def test_discover_filesystem_nonexistent(self):
        registry = PluginRegistry()
        registry.set_filesystem_dirs([Path("/nonexistent/path")])
        results = registry.discover_filesystem()
        assert results == []

    def test_discover_filesystem_with_plugin(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            plugin_dir = Path(tmpdir) / "test_fs_plugin"
            plugin_dir.mkdir()
            init_file = plugin_dir / "__init__.py"
            init_file.write_text(
                "from plugins.base import HallucinationMitigationPlugin\n"
                "class FsPlugin(HallucinationMitigationPlugin):\n"
                "    @property\n"
                "    def name(self): return 'fs_plugin'\n"
                "    @property\n"
                "    def version(self): return '1.0'\n"
            )
            registry = PluginRegistry()
            registry.set_filesystem_dirs([Path(tmpdir)])
            results = registry.discover_filesystem()
            assert len(results) >= 1
            assert any(r.metadata and r.metadata.name == "fs_plugin" for r in results)

    def test_auto_register_from_filesystem(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            plugin_dir = Path(tmpdir) / "auto_fs"
            plugin_dir.mkdir()
            init_file = plugin_dir / "__init__.py"
            init_file.write_text(
                "from plugins.base import HallucinationMitigationPlugin\n"
                "class AutoPlugin(HallucinationMitigationPlugin):\n"
                "    @property\n"
                "    def name(self): return 'auto_fs'\n"
                "    @property\n"
                "    def version(self): return '0.1'\n"
            )
            registry = PluginRegistry()
            registry.set_filesystem_dirs([Path(tmpdir)])
            registry.set_entry_point_group("nonexistent")
            names = registry.auto_register()
            assert "auto_fs" in names

    def test_discovery_result_dataclass(self):
        result = PluginDiscoveryResult(
            plugin_class=MockPluginA,
            source="test",
            error="something failed",
        )
        assert result.error == "something failed"
        assert result.source == "test"

    def test_auto_register_skips_invalid(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            plugin_dir = Path(tmpdir) / "bad_plugin"
            plugin_dir.mkdir()
            init_file = plugin_dir / "__init__.py"
            init_file.write_text(
                "class NotAPlugin:\n"
                "    pass\n"
            )
            registry = PluginRegistry()
            registry.set_filesystem_dirs([Path(tmpdir)])
            registry.set_entry_point_group("nonexistent")
            names = registry.auto_register()
            assert names == []

    def test_auto_register_handles_broken_init(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            plugin_dir = Path(tmpdir) / "broken_init"
            plugin_dir.mkdir()
            init_file = plugin_dir / "__init__.py"
            init_file.write_text("import nonexistent_module\n")
            registry = PluginRegistry()
            registry.set_filesystem_dirs([Path(tmpdir)])
            registry.set_entry_point_group("nonexistent")
            results = registry.discover_all()
            broken = [r for r in results if r.error is not None]
            assert len(broken) >= 1
