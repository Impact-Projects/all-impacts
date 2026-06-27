import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from plugins.base import HallucinationMitigationPlugin, PipelineContext
from plugins.registry import PluginRegistry

logger = logging.getLogger(__name__)


class DependencyCycleError(Exception):
    pass


class DependencyMissingError(Exception):
    pass


class PluginExecutionError(Exception):
    def __init__(
        self,
        plugin_name: str,
        hook: str,
        original_exception: Exception,
    ) -> None:
        self.plugin_name = plugin_name
        self.hook = hook
        self.original_exception = original_exception
        super().__init__(
            f"Plugin '{plugin_name}' failed on hook '{hook}': {original_exception}"
        )


class PluginManager:
    def __init__(self, registry: PluginRegistry) -> None:
        self._registry = registry
        self._enabled: set[str] = set()
        self._disabled: set[str] = set()
        self._install_path: Optional[Path] = None

    @property
    def registry(self) -> PluginRegistry:
        return self._registry

    @property
    def enabled_plugins(self) -> list[HallucinationMitigationPlugin]:
        return [
            p for p in self._registry.loaded_instances
            if p.name in self._enabled
        ]

    @property
    def disabled_plugins(self) -> list[HallucinationMitigationPlugin]:
        return [
            p for p in self._registry.loaded_instances
            if p.name in self._disabled
        ]

    def enable(self, name: str) -> None:
        if name not in self._registry.plugin_names:
            raise KeyError(f"Plugin '{name}' is not registered")
        self._disabled.discard(name)
        self._enabled.add(name)
        inst = self._registry.get_instance(name)
        if inst is not None:
            inst.enabled = True

    def disable(self, name: str) -> None:
        if name not in self._registry.plugin_names:
            raise KeyError(f"Plugin '{name}' is not registered")
        self._enabled.discard(name)
        self._disabled.add(name)
        inst = self._registry.get_instance(name)
        if inst is not None:
            inst.enabled = False

    def is_enabled(self, name: str) -> bool:
        return name in self._enabled

    def resolve_dependencies(
        self, plugin_names: Optional[list[str]] = None
    ) -> list[str]:
        names = plugin_names if plugin_names is not None else self._registry.plugin_names
        graph: dict[str, list[str]] = {}
        for name in names:
            cls = self._registry.get_class(name)
            if cls is None:
                raise DependencyMissingError(f"Plugin '{name}' is not registered")
            try:
                inst = cls()
                deps = inst.dependencies
            except Exception as exc:
                raise DependencyMissingError(
                    f"Cannot inspect dependencies of '{name}': {exc}"
                ) from exc
            for dep in deps:
                if dep not in self._registry.plugin_names:
                    raise DependencyMissingError(
                        f"Plugin '{name}' depends on '{dep}' which is not registered"
                    )
            graph[name] = deps
        return self._topological_sort(graph)

    def _topological_sort(self, graph: dict[str, list[str]]) -> list[str]:
        visited: set[str] = set()
        in_stack: set[str] = set()
        order: list[str] = []

        def dfs(node: str) -> None:
            visited.add(node)
            in_stack.add(node)
            for dep in graph.get(node, []):
                if dep not in visited:
                    dfs(dep)
                elif dep in in_stack:
                    raise DependencyCycleError(
                        f"Dependency cycle detected: {node} -> {dep}"
                    )
            in_stack.discard(node)
            order.append(node)

        for node in graph:
            if node not in visited:
                dfs(node)
        return order

    def execute_before_generate(
        self,
        model: Any,
        inputs: dict[str, Any],
        pipeline_ctx: PipelineContext,
    ) -> None:
        order = self.resolve_dependencies(list(self._enabled))
        for name in order:
            if name not in self._enabled:
                continue
            inst = self._registry.get_instance(name)
            if inst is None or not inst.enabled:
                continue
            try:
                inst.on_before_generate(model, inputs, pipeline_ctx)
            except Exception as exc:
                raise PluginExecutionError(name, "on_before_generate", exc) from exc

    def execute_per_token(
        self,
        model: Any,
        logits: Any,
        past_key_values: Any,
        pipeline_ctx: PipelineContext,
        step: int,
    ) -> Any:
        order = self.resolve_dependencies(list(self._enabled))
        current_logits = logits
        for name in order:
            if name not in self._enabled:
                continue
            inst = self._registry.get_instance(name)
            if inst is None or not inst.enabled:
                continue
            try:
                result = inst.on_per_token(
                    model, current_logits, past_key_values, pipeline_ctx, step
                )
                if result is not None and result.modified:
                    current_logits = result.logits
            except Exception as exc:
                raise PluginExecutionError(name, "on_per_token", exc) from exc
        return current_logits

    def execute_after_generate(
        self,
        model: Any,
        outputs: Any,
        pipeline_ctx: PipelineContext,
    ) -> None:
        order = self.resolve_dependencies(list(self._enabled))
        for name in order:
            if name not in self._enabled:
                continue
            inst = self._registry.get_instance(name)
            if inst is None or not inst.enabled:
                continue
            try:
                inst.on_after_generate(model, outputs, pipeline_ctx)
            except Exception as exc:
                raise PluginExecutionError(name, "on_after_generate", exc) from exc

    def install(self, source: str) -> str:
        install_root = self._get_install_path()
        install_root.mkdir(parents=True, exist_ok=True)
        if source.endswith(".whl") or source.endswith(".tar.gz"):
            target_dir = install_root / "pip"
            target_dir.mkdir(parents=True, exist_ok=True)
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", source, "--target", str(target_dir)],
                capture_output=True, text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    f"pip install failed: {result.stderr}"
                )
            return f"Installed from {source}"
        src_path = Path(source)
        if src_path.is_dir():
            target = install_root / src_path.name
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(src_path, target)
            return f"Installed from directory {source} to {target}"
        if src_path.is_file() and src_path.suffix == ".py":
            target = install_root / src_path.name
            shutil.copy2(src_path, target)
            return f"Installed single-file plugin {source}"
        raise ValueError(
            f"Unsupported plugin source: {source}. Must be .whl, .tar.gz, "
            f"directory, or .py file."
        )

    def remove(self, name: str) -> None:
        self._registry.unregister(name)
        self._enabled.discard(name)
        self._disabled.discard(name)
        install_root = self._get_install_path()
        plugin_dir = install_root / name
        if plugin_dir.exists():
            shutil.rmtree(plugin_dir)
        plugin_file = install_root / f"{name}.py"
        if plugin_file.exists():
            plugin_file.unlink()

    def load_all(self) -> list[HallucinationMitigationPlugin]:
        self._registry.auto_register()
        instances = self._registry.instantiate_all()
        for inst in instances:
            self._enabled.add(inst.name)
        return instances

    def set_install_path(self, path: Path) -> None:
        self._install_path = path

    def _get_install_path(self) -> Path:
        if self._install_path is not None:
            return self._install_path
        return Path.home() / ".config" / "lmdd" / "plugins"
