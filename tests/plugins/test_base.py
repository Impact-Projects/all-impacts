import pytest
from plugins.base import (
    HallucinationMitigationPlugin,
    PluginMetadata,
    PluginHook,
    LogitTransform,
    PipelineContext,
)


class SimplePlugin(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "simple_test"

    @property
    def version(self) -> str:
        return "1.0.0"

    @property
    def dependencies(self) -> list[str]:
        return []


class FullPlugin(HallucinationMitigationPlugin):
    @property
    def name(self) -> str:
        return "full_test"

    @property
    def version(self) -> str:
        return "2.1.0"

    @property
    def dependencies(self) -> list[str]:
        return ["dep_a", "dep_b"]

    def on_before_generate(
        self, model, inputs, pipeline_ctx
    ) -> None:
        pipeline_ctx["before_called"] = True

    def on_per_token(self, model, logits, past_key_values, pipeline_ctx, step):
        pipeline_ctx["per_token_called"] = step
        return LogitTransform.modified(logits)

    def on_after_generate(self, model, outputs, pipeline_ctx) -> None:
        pipeline_ctx["after_called"] = True

    def on_load(self) -> None:
        self._loaded = True

    def on_unload(self) -> None:
        self._loaded = False


class TestHallucinationMitigationPlugin:
    def test_abstract_cannot_instantiate(self):
        with pytest.raises(TypeError):
            HallucinationMitigationPlugin()

    def test_simple_plugin_instantiation(self):
        plugin = SimplePlugin()
        assert plugin.name == "simple_test"
        assert plugin.version == "1.0.0"
        assert plugin.dependencies == []
        assert plugin.enabled is True
        assert "simple_test" in repr(plugin)

    def test_plugin_enabled_setter(self):
        plugin = SimplePlugin()
        assert plugin.enabled is True
        plugin.enabled = False
        assert plugin.enabled is False

    def test_default_hooks_do_nothing(self):
        plugin = SimplePlugin()
        pipeline_ctx: PipelineContext = {}
        result = plugin.on_before_generate(None, {}, pipeline_ctx)
        assert result is None
        assert pipeline_ctx == {}

        logit_result = plugin.on_per_token(None, "logits", None, {}, 0)
        assert isinstance(logit_result, LogitTransform)
        assert logit_result.modified is False
        assert logit_result.logits == "logits"

        result2 = plugin.on_after_generate(None, None, pipeline_ctx)
        assert result2 is None

    def test_full_plugin_hooks(self):
        plugin = FullPlugin()
        assert plugin.name == "full_test"
        assert plugin.version == "2.1.0"
        assert "dep_a" in plugin.dependencies

        pipeline_ctx: PipelineContext = {}
        plugin.on_before_generate(None, {}, pipeline_ctx)
        assert pipeline_ctx.get("before_called") is True

        result = plugin.on_per_token(None, "logits", None, pipeline_ctx, 3)
        assert pipeline_ctx.get("per_token_called") == 3
        assert result.modified is True
        assert result.logits == "logits"

        plugin.on_after_generate(None, None, pipeline_ctx)
        assert pipeline_ctx.get("after_called") is True

    def test_load_unload(self):
        plugin = FullPlugin()
        assert not getattr(plugin, "_loaded", False)
        plugin.on_load()
        assert plugin._loaded is True
        plugin.on_unload()
        assert plugin._loaded is False

    def test_metadata_generation(self):
        plugin = SimplePlugin()
        meta = plugin.metadata
        assert isinstance(meta, PluginMetadata)
        assert meta.name == "simple_test"
        assert meta.version == "1.0.0"
        assert meta.dependencies == []

    def test_metadata_caching(self):
        plugin = SimplePlugin()
        meta1 = plugin.metadata
        meta2 = plugin.metadata
        assert meta1 is meta2

    def test_metadata_with_full_plugin(self):
        plugin = FullPlugin()
        meta = plugin.metadata
        assert meta.name == "full_test"
        assert meta.version == "2.1.0"
        assert meta.dependencies == ["dep_a", "dep_b"]

    def test_logit_transform_identity(self):
        lt = LogitTransform.identity("test_logits")
        assert lt.logits == "test_logits"
        assert lt.modified is False

    def test_logit_transform_modified(self):
        lt = LogitTransform.modified("modified_logits")
        assert lt.logits == "modified_logits"
        assert lt.modified is True

    def test_plugin_hook_enum_values(self):
        assert PluginHook.BEFORE_GENERATE.value == "before_generate"
        assert PluginHook.PER_TOKEN.value == "per_token"
        assert PluginHook.AFTER_GENERATE.value == "after_generate"

    def test_metadata_dataclass_defaults(self):
        meta = PluginMetadata(name="test", version="1.0")
        assert meta.description == ""
        assert meta.author == ""
        assert meta.dependencies == []
        assert meta.tags == []
        assert meta.hooks == [PluginHook.BEFORE_GENERATE, PluginHook.PER_TOKEN, PluginHook.AFTER_GENERATE]

    def test_metadata_custom_values(self):
        meta = PluginMetadata(
            name="custom",
            version="0.5",
            description="A custom plugin",
            author="developer",
            dependencies=["other"],
            hooks=[PluginHook.PER_TOKEN],
            wraps_component="MAD",
        )
        assert meta.wraps_component == "MAD"
        assert meta.hooks == [PluginHook.PER_TOKEN]

    def test_plugin_repr(self):
        plugin = SimplePlugin()
        r = repr(plugin)
        assert "SimplePlugin" in r
        assert "simple_test" in r
        assert "1.0.0" in r


class TestPipelineContext:
    def test_dict_behavior(self):
        ctx: PipelineContext = {"key": "value", "count": 42}
        assert ctx["key"] == "value"
        assert ctx.get("missing") is None
        ctx["new"] = "added"
        assert ctx["new"] == "added"
