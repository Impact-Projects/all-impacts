import importlib
import importlib.metadata
import inspect
import logging
import os
import sys
from pathlib import Path
from typing import Any, Optional, Type

from plugins.base import HallucinationMitigationPlugin, PluginMetadata

logger = logging.getLogger(__name__)

PLUGIN_ENTRY_POINT_GROUP = "lmdd.plugins"
FILESYSTEM_PLUGIN_DIRS = [
    Path.home() / ".config" / "lmdd" / "plugins",
    Path.cwd() / "plugins" / "external",
]


class PluginDiscoveryResult:
    def __init__(
        self,
        plugin_class: Type[HallucinationMitigationPlugin],
        source: str,
        metadata: Optional[PluginMetadata] = None,
        error: Optional[str] = None,
    ) -> None:
        self.plugin_class = plugin_class
        self.source = source
        self.metadata = metadata
        self.error = error


class PluginRegistry:
    def __init__(self) -> None:
        self._classes: dict[str, Type[HallucinationMitigationPlugin]] = {}
        self._instances: dict[str, HallucinationMitigationPlugin] = {}
        self._discovery_results: list[PluginDiscoveryResult] = []
        self._entry_point_group: str = PLUGIN_ENTRY_POINT_GROUP
        self._filesystem_dirs: list[Path] = list(FILESYSTEM_PLUGIN_DIRS)

    @property
    def plugin_names(self) -> list[str]:
        return list(self._classes.keys())

    @property
    def loaded_instances(self) -> list[HallucinationMitigationPlugin]:
        return list(self._instances.values())

    def set_entry_point_group(self, group: str) -> None:
        self._entry_point_group = group

    def set_filesystem_dirs(self, dirs: list[Path]) -> None:
        self._filesystem_dirs = dirs

    def register_class(
        self, plugin_class: Type[HallucinationMitigationPlugin]
    ) -> None:
        if not issubclass(plugin_class, HallucinationMitigationPlugin):
            raise TypeError(
                f"{plugin_class.__name__} must extend HallucinationMitigationPlugin"
            )
        name = plugin_class.name if isinstance(plugin_class.name, str) else "unnamed"
        if inspect.isabstract(plugin_class):
            raise TypeError(f"Cannot register abstract plugin class {plugin_class.__name__}")
        try:
            instance = plugin_class()
            name = instance.name
        except Exception as exc:
            raise RuntimeError(
                f"Failed to instantiate {plugin_class.__name__}: {exc}"
            ) from exc
        if name in self._classes:
            raise ValueError(f"Plugin '{name}' is already registered")
        self._classes[name] = plugin_class

    def unregister(self, name: str) -> None:
        if name in self._classes:
            inst = self._instances.pop(name, None)
            if inst is not None:
                inst.on_unload()
            del self._classes[name]

    def get_class(self, name: str) -> Optional[Type[HallucinationMitigationPlugin]]:
        return self._classes.get(name)

    def get_instance(self, name: str) -> Optional[HallucinationMitigationPlugin]:
        return self._instances.get(name)

    def instantiate(self, name: str) -> HallucinationMitigationPlugin:
        cls = self.get_class(name)
        if cls is None:
            raise KeyError(f"Plugin '{name}' is not registered")
        if name in self._instances:
            return self._instances[name]
        instance = cls()
        instance._metadata = self._build_metadata(instance)
        instance.on_load()
        self._instances[name] = instance
        return instance

    def instantiate_all(self) -> list[HallucinationMitigationPlugin]:
        instances: list[HallucinationMitigationPlugin] = []
        for name in list(self._classes.keys()):
            try:
                inst = self.instantiate(name)
                instances.append(inst)
            except Exception as exc:
                logger.error("Failed to instantiate plugin '%s': %s", name, exc)
        return instances

    def discover_entry_points(self) -> list[PluginDiscoveryResult]:
        results: list[PluginDiscoveryResult] = []
        try:
            entry_points = importlib.metadata.entry_points(
                group=self._entry_point_group
            )
        except TypeError:
            entry_points = importlib.metadata.entry_points()
            entry_points = entry_points.get(self._entry_point_group, [])

        for ep in entry_points:
            try:
                plugin_class = ep.load()
                if not (inspect.isclass(plugin_class) and issubclass(
                    plugin_class, HallucinationMitigationPlugin
                )):
                    results.append(PluginDiscoveryResult(
                        plugin_class=plugin_class,
                        source=f"entry_point:{ep.name}",
                        error=f"{ep.name} does not extend HallucinationMitigationPlugin",
                    ))
                    continue
                results.append(PluginDiscoveryResult(
                    plugin_class=plugin_class,
                    source=f"entry_point:{ep.name}",
                    metadata=self._extract_metadata(plugin_class),
                ))
            except Exception as exc:
                results.append(PluginDiscoveryResult(
                    plugin_class=HallucinationMitigationPlugin,
                    source=f"entry_point:{ep.name}",
                    error=str(exc),
                ))
        self._discovery_results.extend(results)
        return results

    def discover_filesystem(self) -> list[PluginDiscoveryResult]:
        results: list[PluginDiscoveryResult] = []
        for plugin_dir in self._filesystem_dirs:
            if not plugin_dir.is_dir():
                continue
            for item in plugin_dir.iterdir():
                if not item.is_dir():
                    continue
                init_file = item / "__init__.py"
                if not init_file.is_file():
                    continue
                try:
                    module_name = f"lmdd_plugins_{item.name}"
                    spec = importlib.util.spec_from_file_location(
                        module_name, str(init_file)
                    )
                    if spec is None or spec.loader is None:
                        continue
                    module = importlib.util.module_from_spec(spec)
                    sys.modules[module_name] = module
                    spec.loader.exec_module(module)
                    for attr_name in dir(module):
                        attr = getattr(module, attr_name)
                        if (
                            inspect.isclass(attr)
                            and issubclass(attr, HallucinationMitigationPlugin)
                            and attr is not HallucinationMitigationPlugin
                        ):
                            results.append(PluginDiscoveryResult(
                                plugin_class=attr,
                                source=f"filesystem:{item}",
                                metadata=self._extract_metadata(attr),
                            ))
                except Exception as exc:
                    results.append(PluginDiscoveryResult(
                        plugin_class=HallucinationMitigationPlugin,
                        source=f"filesystem:{item}",
                        error=str(exc),
                    ))
        self._discovery_results.extend(results)
        return results

    def discover_all(self) -> list[PluginDiscoveryResult]:
        results: list[PluginDiscoveryResult] = []
        results.extend(self.discover_entry_points())
        results.extend(self.discover_filesystem())
        return results

    def auto_register(self) -> list[str]:
        names: list[str] = []
        for result in self.discover_all():
            if result.error is not None:
                logger.warning(
                    "Skipping plugin from %s: %s", result.source, result.error
                )
                continue
            try:
                self.register_class(result.plugin_class)
                names.append(result.plugin_class.name if isinstance(
                    result.plugin_class.name, str
                ) else "unnamed")
            except (TypeError, ValueError, RuntimeError) as exc:
                logger.error(
                    "Failed to register plugin from %s: %s", result.source, exc
                )
        return names

    def clear(self) -> None:
        for inst in self._instances.values():
            try:
                inst.on_unload()
            except Exception:
                pass
        self._classes.clear()
        self._instances.clear()
        self._discovery_results.clear()

    def _build_metadata(
        self, instance: HallucinationMitigationPlugin
    ) -> PluginMetadata:
        return PluginMetadata(
            name=instance.name,
            version=instance.version,
            dependencies=instance.dependencies,
        )

    def _extract_metadata(
        self, plugin_class: Type[HallucinationMitigationPlugin]
    ) -> Optional[PluginMetadata]:
        try:
            instance = plugin_class()
            return self._build_metadata(instance)
        except Exception:
            return None
