import abc
import enum
from dataclasses import dataclass, field
from typing import Any, Optional


class LogitTransform:
    def __init__(self, logits: Any, modified: bool = False) -> None:
        self.logits = logits
        self.modified = modified

    @classmethod
    def identity(cls, logits: Any) -> "LogitTransform":
        return cls(logits=logits, modified=False)

    @classmethod
    def modified(cls, logits: Any) -> "LogitTransform":
        return cls(logits=logits, modified=True)


PipelineContext = dict[str, Any]


class PluginHook(enum.Enum):
    BEFORE_GENERATE = "before_generate"
    PER_TOKEN = "per_token"
    AFTER_GENERATE = "after_generate"


@dataclass
class PluginMetadata:
    name: str
    version: str
    description: str = ""
    author: str = ""
    homepage: str = ""
    license: str = ""
    dependencies: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    hooks: list[PluginHook] = field(default_factory=lambda: list(PluginHook))
    wraps_component: Optional[str] = None
    requires_gpu: bool = False
    requires_torch: bool = False


class HallucinationMitigationPlugin(abc.ABC):
    def __init__(self) -> None:
        self._enabled: bool = True
        self._metadata: Optional[PluginMetadata] = None

    @property
    @abc.abstractmethod
    def name(self) -> str:
        ...

    @property
    @abc.abstractmethod
    def version(self) -> str:
        ...

    @property
    def metadata(self) -> PluginMetadata:
        if self._metadata is None:
            self._metadata = PluginMetadata(
                name=self.name,
                version=self.version,
                dependencies=self.dependencies,
            )
        return self._metadata

    @property
    def dependencies(self) -> list[str]:
        return []

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = value

    def on_before_generate(
        self,
        model: Any,
        inputs: dict[str, Any],
        pipeline_ctx: PipelineContext,
    ) -> None:
        return None

    def on_per_token(
        self,
        model: Any,
        logits: Any,
        past_key_values: Any,
        pipeline_ctx: PipelineContext,
        step: int,
    ) -> LogitTransform:
        return LogitTransform.identity(logits)

    def on_after_generate(
        self,
        model: Any,
        outputs: Any,
        pipeline_ctx: PipelineContext,
    ) -> None:
        return None

    def on_load(self) -> None:
        pass

    def on_unload(self) -> None:
        pass

    def __repr__(self) -> str:
        return f"<{type(self).__name__} '{self.name}' v{self.version}>"
