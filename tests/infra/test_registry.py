import json
import os
import tempfile
import pytest
from unittest.mock import Mock, patch
from pathlib import Path
from datetime import datetime, timezone

from tests.common.infra.registry.model_registry import ModelRegistry, RegistryDatabase
from tests.common.infra.registry.model_store import ModelStore
from tests.common.infra.registry.model_cache import LRUModelCache
from tests.common.infra.registry.model_serializer import ModelSerializer, SerializedModel, SerializedCheckpoint
from tests.common.infra.registry.model_loader import ModelLoader, ModelLoaderConfig, LoadSource, ModelLoadError, S3Client


@pytest.fixture
def registry():
    db = RegistryDatabase(":memory:")
    mr = ModelRegistry(db)
    yield mr
    mr.close()


@pytest.fixture
def store():
    tmp = tempfile.mkdtemp()
    ms = ModelStore(tmp)
    yield ms


@pytest.fixture
def cache():
    c = LRUModelCache(max_memory_mb=1, max_disk_mb=2)
    yield c
    c.close()


class TestModelRegistry:
    @pytest.fixture
    def registry(self):
        db = RegistryDatabase(":memory:")
        mr = ModelRegistry(db)
        yield mr
        mr.close()

    def test_register_with_components(self, registry):
        m = registry.register_model("comp-model", "org/model", "qwen2", components=["mad", "ara"])
        assert m["components"] == ["mad", "ara"]

    def test_register_with_metadata(self, registry):
        m = registry.register_model("meta-model", "org/m", "phi", metadata={"lr": 1e-5, "batch": 8})
        assert m["metadata"]["lr"] == 1e-5
        assert m["metadata"]["batch"] == 8

    def test_get_model(self, registry):
        m = registry.register_model("get-test", "user/test", "llava")
        fetched = registry.get_model(m["id"])
        assert fetched is not None
        assert fetched["id"] == m["id"]
        assert fetched["name"] == "get-test"

    def test_get_model_not_found(self, registry):
        assert registry.get_model("nonexistent") is None

    def test_get_model_by_name(self, registry):
        registry.register_model("by-name", "user/m", "llava")
        fetched = registry.get_model_by_name("by-name")
        assert fetched is not None
        assert fetched["name"] == "by-name"

    def test_update_model(self, registry):
        m = registry.register_model("upd", "user/m", "llava")
        updated = registry.update_model(m["id"], name="updated-name", quantization="4-bit")
        assert updated["name"] == "updated-name"
        assert updated["quantization"] == "4-bit"

    def test_update_model_not_found(self, registry):
        assert registry.update_model("nonexistent", name="x") is None

    def test_delete_model(self, registry):
        m = registry.register_model("del", "user/m", "llava")
        assert registry.delete_model(m["id"]) is True
        assert registry.get_model(m["id"]) is None

    def test_delete_model_not_found(self, registry):
        assert registry.delete_model("nonexist") is False

    def test_set_model_status(self, registry):
        m = registry.register_model("status-test", "user/m", "llava")
        updated = registry.set_model_status(m["id"], "loading")
        assert updated["status"] == "loading"
        updated2 = registry.set_model_status(m["id"], "ready")
        assert updated2["status"] == "ready"

    def test_set_model_status_invalid(self, registry):
        m = registry.register_model("status-bad", "user/m", "llava")
        with pytest.raises(ValueError):
            registry.set_model_status(m["id"], "invalid_status")

    def test_list_models(self, registry):
        registry.register_model("a", "u/a", "llava")
        registry.register_model("b", "u/b", "qwen")
        registry.register_model("c", "u/c", "llava")
        models = registry.list_models()
        assert len(models) == 3

    def test_list_models_by_status(self, registry):
        m = registry.register_model("stat", "u/s", "llava")
        registry.set_model_status(m["id"], "ready")
        pending = registry.list_models(status="pending")
        ready = registry.list_models(status="ready")
        assert len(ready) == 1
        assert len(pending) == 0

    def test_list_models_by_architecture(self, registry):
        registry.register_model("a1", "u/a", "llava")
        registry.register_model("a2", "u/b", "qwen")
        llava_list = registry.list_models(architecture="llava")
        assert len(llava_list) == 1

    def test_search_models(self, registry):
        registry.register_model("my-special-model", "user/my", "llava")
        registry.register_model("other", "user/o", "qwen")
        results = registry.search_models("special")
        assert len(results) == 1
        assert results[0]["name"] == "my-special-model"

    def test_checkpoint_lifecycle(self, registry):
        m = registry.register_model("ckpt-test", "user/m", "llava")
        cp = registry.add_checkpoint(m["id"], "/path/to/ckpt", metrics={"loss": 0.5})
        assert cp["model_id"] == m["id"]
        assert cp["path"] == "/path/to/ckpt"
        assert cp["metrics"]["loss"] == 0.5
        cps = registry.list_checkpoints(m["id"])
        assert len(cps) == 1
        fetched = registry.get_checkpoint(cp["id"])
        assert fetched is not None
        registry.delete_checkpoint(cp["id"])
        assert registry.get_checkpoint(cp["id"]) is None

    def test_checkpoint_auto_version(self, registry):
        m = registry.register_model("ckpt-v", "user/m", "llava")
        cp1 = registry.add_checkpoint(m["id"], "/p1")
        cp2 = registry.add_checkpoint(m["id"], "/p2")
        assert cp1["version"] == 1
        assert cp2["version"] == 2

    def test_checkpoint_no_model(self, registry):
        assert registry.add_checkpoint("nonexist", "/p") is None

    def test_tags(self, registry):
        m = registry.register_model("tag-test", "user/m", "llava")
        assert registry.add_tag(m["id"], "production") is True
        assert registry.add_tag(m["id"], "production") is False
        assert registry.add_tag(m["id"], "staging") is True
        tags = registry.list_tags(m["id"])
        assert "production" in tags
        assert "staging" in tags
        tagged = registry.get_models_by_tag("production")
        assert len(tagged) == 1
        assert registry.remove_tag(m["id"], "production") is True
        assert registry.remove_tag(m["id"], "nonexist") is False

    def test_tag_no_model(self, registry):
        assert registry.add_tag("nonexist", "tag") is False

    def test_pagination(self, registry):
        for i in range(20):
            registry.register_model(f"m{i}", "u/m", "llava")
        page1 = registry.list_models(limit=5, offset=0)
        assert len(page1) == 5
        page2 = registry.list_models(limit=5, offset=5)
        assert len(page2) == 5
        assert page1[0]["id"] != page2[0]["id"]


class TestModelStore:
    def test_store_and_retrieve(self, store):
        data = b"hello model store"
        path = store.store("model1", "weights.bin", data)
        assert path.exists()
        retrieved = store.retrieve("model1", "weights.bin")
        assert retrieved is not None
        assert retrieved.read_bytes() == data

    def test_store_stream(self, store):
        import io
        stream = io.BytesIO(b"stream data")
        store.store("model2", "data.bin", stream)
        retrieved = store.retrieve("model2", "data.bin")
        assert retrieved.read_bytes() == b"stream data"

    def test_retrieve_not_found(self, store):
        assert store.retrieve("nonexist", "file") is None

    def test_delete(self, store):
        store.store("m1", "f.bin", b"data")
        assert store.delete("m1", "f.bin") is True
        assert store.retrieve("m1", "f.bin") is None
        assert store.delete("m1", "f.bin") is False

    def test_delete_model(self, store):
        store.store("m1", "f1.bin", b"data1")
        store.store("m1", "f2.bin", b"data2")
        assert store.delete_model("m1") is True
        assert store.list_files("m1") == []
        assert store.delete_model("m1") is False

    def test_list_files(self, store):
        store.store("m1", "a.bin", b"aa")
        store.store("m1", "b.bin", b"bb")
        files = store.list_files("m1")
        assert len(files) == 2
        assert "a.bin" in files
        assert "b.bin" in files

    def test_exists(self, store):
        store.store("m1", "f.bin", b"data")
        assert store.exists("m1", "f.bin") is True
        assert store.exists("m1", "missing") is False

    def test_checksum(self, store):
        store.store("m1", "f.bin", b"hello")
        cs = store.checksum("m1", "f.bin")
        assert cs is not None
        assert len(cs) == 64

    def test_read_bytes(self, store):
        store.store("m1", "f.bin", b"byte data")
        assert store.read_bytes("m1", "f.bin") == b"byte data"

    def test_copy_from(self, store):
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".bin")
        tmp.write(b"copy data")
        tmp.close()
        try:
            name = store.copy_from("m1", tmp.name)
            assert name is not None
            assert store.read_bytes("m1", name) == b"copy data"
        finally:
            os.unlink(tmp.name)

    def test_get_size(self, store):
        store.store("m1", "f.bin", b"12345")
        assert store.get_size("m1", "f.bin") == 5

    def test_get_total_size(self, store):
        store.store("m1", "a.bin", b"12345")
        store.store("m1", "b.bin", b"123")
        assert store.get_total_size("m1") == 8


class TestModelCache:
    def test_put_and_get(self, cache):
        cache.put("key1", b"value1")
        assert cache.get("key1") == b"value1"

    def test_get_missing(self, cache):
        assert cache.get("nonexistent") is None

    def test_remove(self, cache):
        cache.put("k", b"v")
        assert cache.remove("k") is True
        assert cache.get("k") is None
        assert cache.remove("k") is False

    def test_contains(self, cache):
        cache.put("k", b"v")
        assert cache.contains("k") is True
        assert cache.contains("missing") is False

    def test_clear(self, cache):
        cache.put("k1", b"v1")
        cache.put("k2", b"v2")
        cache.clear()
        assert cache.memory_count == 0
        assert cache.disk_count == 0

    def test_eviction(self, cache):
        for i in range(1000):
            cache.put(f"key{i}", b"x" * 4096)
        assert cache.memory_used_bytes < cache._max_memory_bytes * 2

    def test_stats(self, cache):
        cache.put("k", b"v")
        stats = cache.stats()
        assert "memory_used_mb" in stats
        assert "disk_max_mb" in stats
        assert "memory_count" in stats


class TestModelSerializer:
    def test_serialize_deserialize(self):
        model = {
            "id": "m1",
            "name": "test",
            "source": "user/test",
            "architecture": "llava",
            "quantization": "fp16",
            "status": "ready",
            "components": ["mad", "ara"],
            "checkpoints": [],
            "tags": [],
            "metadata": {"lr": 1e-5},
            "created_at": "2025-01-01T00:00:00",
            "updated_at": "2025-01-01T00:00:00",
        }
        serialized = ModelSerializer.serialize_json(model)
        deserialized = ModelSerializer.deserialize_json(serialized)
        assert deserialized["id"] == "m1"
        assert deserialized["components"] == ["mad", "ara"]
        assert deserialized["metadata"]["lr"] == 1e-5

    def test_compact_serialization(self):
        m = {"id": "x", "name": "y", "source": "z", "architecture": "a"}
        s = ModelSerializer.serialize_compact(m)
        assert "," in s
        assert ":" in s

    def test_to_dataclass(self):
        d = {
            "id": "m1", "name": "n", "source": "s", "architecture": "a",
            "quantization": "8-bit", "status": "ready",
            "checkpoints": [{"id": "c1", "model_id": "m1", "version": 1, "path": "/p"}],
        }
        sm = ModelSerializer.to_dataclass(d)
        assert isinstance(sm, SerializedModel)
        assert sm.id == "m1"
        assert len(sm.checkpoints) == 1

    def test_from_dataclass(self):
        sm = SerializedModel(
            id="m1",
            name="n",
            source="s",
            architecture="a",
            quantization="fp16",
            status="ready",
        )
        d = ModelSerializer.from_dataclass(sm)
        assert d["id"] == "m1"
        assert d["name"] == "n"

    def test_validate_model_dict(self):
        errors = ModelSerializer.validate_model_dict({"name": "test", "source": "s", "architecture": "a"})
        assert errors == []
        errors2 = ModelSerializer.validate_model_dict({"name": "", "source": "s"})
        assert len(errors2) > 0
        errors3 = ModelSerializer.validate_model_dict({"name": "t", "source": "s", "architecture": "a", "status": "bad"})
        assert any("status" in e for e in errors3)
        errors4 = ModelSerializer.validate_model_dict({"name": "t", "source": "s", "architecture": "a", "quantization": "bad"})
        assert any("quantization" in e for e in errors4)

    def test_merge_configs(self):
        base = {"name": "base", "metadata": {"lr": 1e-5}, "components": ["mad"]}
        override = {"name": "over", "metadata": {"batch": 8}, "components": ["ara"]}
        merged = ModelSerializer.merge_configs(base, override)
        assert merged["name"] == "over"
        assert merged["metadata"]["lr"] == 1e-5
        assert merged["metadata"]["batch"] == 8
        assert "mad" in merged["components"]
        assert "ara" in merged["components"]


class TestModelLoader:
    def test_detect_source_huggingface(self):
        loader = ModelLoader()
        assert loader.detect_source("llava-hf/llava-1.5-7b-hf") == LoadSource.HUGGINGFACE
        assert loader.detect_source("https://huggingface.co/llava-hf/llava-1.5-7b") == LoadSource.HUGGINGFACE

    def test_detect_source_local(self):
        loader = ModelLoader()
        with tempfile.NamedTemporaryFile() as f:
            assert loader.detect_source(f.name) == LoadSource.LOCAL_PATH

    def test_detect_source_url(self):
        loader = ModelLoader()
        assert loader.detect_source("https://example.com/model.bin") == LoadSource.URL

    def test_detect_source_s3(self):
        loader = ModelLoader()
        assert loader.detect_source("s3://bucket/key") == LoadSource.S3

    def test_resolve_source_path(self):
        loader = ModelLoader()
        assert loader.resolve_source_path("llava-hf/llava-1.5-7b") == "llava-hf/llava-1.5-7b"
        assert loader.resolve_source_path("https://huggingface.co/llava-hf/model") == "llava-hf/model"

    def test_download_local_file(self):
        loader = ModelLoader()
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            f.write(b"model data")
            f.flush()
            result = loader.download_model(f.name)
            assert result["source_type"] == "local"
            assert os.path.exists(result["path"])

    def test_download_local_dir(self):
        loader = ModelLoader()
        tmp = tempfile.mkdtemp()
        Path(tmp, "config.json").write_text('{"model": "test"}')
        result = loader.download_model(tmp)
        assert result["source_type"] == "local"

    def test_download_nonexistent_local(self):
        loader = ModelLoader()
        with pytest.raises(ModelLoadError):
            loader.download_model("/nonexistent/path/model.bin")

    def test_add_load_hook(self):
        loader = ModelLoader()
        hook = Mock()
        loader.add_load_hook(hook)
        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            f.write(b"data")
            f.flush()
            loader.download_model(f.name)
            assert hook.called

    def test_s3_client_init(self):
        config = ModelLoaderConfig(s3_endpoint="http://localhost:9000", s3_access_key="ak", s3_secret_key="sk", s3_bucket="test")
        loader = ModelLoader(config)
        assert loader._config.s3_bucket == "test"
