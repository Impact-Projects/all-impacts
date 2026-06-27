from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Union

from sdk.client import LMDDClient
from sdk.exceptions import LMDDPluginError
from sdk.types import PaginatedResponse, PluginConfig, PluginInfo
from sdk.utils import to_json_dict

logger = logging.getLogger(__name__)


class PluginsAPI:
    def __init__(self, client: LMDDClient) -> None:
        self._client = client

    def list(
        self,
        enabled_only: bool = False,
        page: int = 1,
        page_size: int = 20,
    ) -> PaginatedResponse[PluginInfo]:
        params: Dict[str, Any] = {"page": page, "page_size": page_size}
        if enabled_only:
            params["enabled"] = "true"
        response = self._client._get("/plugins", params=params)
        data = response.data
        if not isinstance(data, dict):
            return PaginatedResponse(items=[], total=0, page=page, page_size=page_size, pages=0)
        items = [_dict_to_plugin_info(p) for p in (data.get("items") or data.get("plugins") or []) if isinstance(p, dict)]
        total = int(data.get("total", len(items)))
        pages = max(1, (total + page_size - 1) // page_size)
        return PaginatedResponse(items=items, total=total, page=page, page_size=page_size, pages=pages)

    def get(self, name: str) -> PluginInfo:
        response = self._client._get(f"/plugins/{name}")
        data = response.data
        if not isinstance(data, dict):
            raise LMDDPluginError("Invalid plugin info response", plugin_name=name)
        return _dict_to_plugin_info(data)

    def install(
        self,
        source: str,
        name: str,
        enable: bool = True,
        config: Optional[Dict[str, Any]] = None,
    ) -> PluginInfo:
        plugin_config = PluginConfig(
            source=source,
            name=name,
            enable=enable,
            config=config or {},
        )
        logger.info("Installing plugin: source=%s name=%s enable=%s", source, name, enable)
        response = self._client._post("/plugins", json_data=to_json_dict(plugin_config))
        data = response.data
        if not isinstance(data, dict):
            raise LMDDPluginError("Invalid plugin install response", plugin_name=name)
        return _dict_to_plugin_info(data)

    def uninstall(self, name: str) -> bool:
        response = self._client._delete(f"/plugins/{name}")
        return response.status_code == 200

    def enable(self, name: str) -> PluginInfo:
        response = self._client._post(f"/plugins/{name}/enable")
        data = response.data
        if not isinstance(data, dict):
            raise LMDDPluginError("Invalid plugin enable response", plugin_name=name)
        return _dict_to_plugin_info(data)

    def disable(self, name: str) -> PluginInfo:
        response = self._client._post(f"/plugins/{name}/disable")
        data = response.data
        if not isinstance(data, dict):
            raise LMDDPluginError("Invalid plugin disable response", plugin_name=name)
        return _dict_to_plugin_info(data)

    def search(self, query: str) -> List[PluginInfo]:
        response = self._client._get("/plugins/search", params={"q": query})
        data = response.data
        if isinstance(data, list):
            return [_dict_to_plugin_info(p) for p in data if isinstance(p, dict)]
        if isinstance(data, dict):
            items = data.get("results") or data.get("items") or data.get("plugins") or []
            return [_dict_to_plugin_info(p) for p in items if isinstance(p, dict)]
        return []

    def get_config(self, name: str) -> Dict[str, Any]:
        response = self._client._get(f"/plugins/{name}/config")
        data = response.data
        if isinstance(data, dict):
            return dict(data)
        return {}

    def update_config(self, name: str, config: Dict[str, Any]) -> PluginInfo:
        response = self._client._put(f"/plugins/{name}/config", json_data=config)
        data = response.data
        if not isinstance(data, dict):
            raise LMDDPluginError("Invalid plugin config update response", plugin_name=name)
        return _dict_to_plugin_info(data)

    def exists(self, name: str) -> bool:
        try:
            self.get(name)
            return True
        except Exception:
            return False

    def info(self, name: str) -> PluginInfo:
        return self.get(name)

    def toggle(self, name: str) -> PluginInfo:
        plugin = self.get(name)
        if plugin.enabled:
            return self.disable(name)
        return self.enable(name)


def _dict_to_plugin_info(data: Dict[str, Any]) -> PluginInfo:
    return PluginInfo(
        name=str(data.get("name", "")),
        version=str(data.get("version", "0.0.0")),
        description=str(data.get("description", "")),
        enabled=bool(data.get("enabled", False)),
        module_path=str(data.get("module_path", "")),
        dependencies=[str(d) for d in (data.get("dependencies") or [])],
        metadata=dict(data.get("metadata") or {}),
    )
