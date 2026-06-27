import json
import os
import tempfile
import time

import pytest

from tests.common.infra.storage.dataset_store import DatasetStore
from tests.common.infra.storage.file_store import FileStore, FileIntegrityError


class TestDatasetStore:
    @pytest.fixture
    def store(self):
        tmp_dir = tempfile.mkdtemp()
        ds = DatasetStore(db_path=":memory:", storage_path=tmp_dir)
        yield ds

    def test_create_dataset(self, store):
        ds = store.create_dataset("test-ds", description="test description", format="jsonl")
        assert ds["name"] == "test-ds"
        assert ds["description"] == "test description"
        assert ds["format"] == "jsonl"
        assert ds["record_count"] == 0
        assert "id" in ds

    def test_create_dataset_with_metadata(self, store):
        ds = store.create_dataset("meta-ds", metadata={"source": "hf", "split": "train"})
        assert ds["metadata"]["source"] == "hf"

    def test_get_dataset(self, store):
        ds = store.create_dataset("get-ds")
        fetched = store.get_dataset(ds["id"])
        assert fetched is not None
        assert fetched["name"] == "get-ds"

    def test_get_dataset_not_found(self, store):
        assert store.get_dataset("nonexistent") is None

    def test_get_dataset_by_name(self, store):
        store.create_dataset("by-name")
        fetched = store.get_dataset_by_name("by-name")
        assert fetched is not None

    def test_list_datasets(self, store):
        store.create_dataset("a")
        store.create_dataset("b")
        store.create_dataset("c")
        datasets = store.list_datasets()
        assert len(datasets) == 3

    def test_update_dataset(self, store):
        ds = store.create_dataset("upd")
        updated = store.update_dataset(ds["id"], name="updated-name", description="new desc")
        assert updated["name"] == "updated-name"
        assert updated["description"] == "new desc"

    def test_update_dataset_not_found(self, store):
        assert store.update_dataset("nonexist", name="x") is None

    def test_delete_dataset(self, store):
        ds = store.create_dataset("del")
        assert store.delete_dataset(ds["id"]) is True
        assert store.get_dataset(ds["id"]) is None

    def test_delete_dataset_not_found(self, store):
        assert store.delete_dataset("nonexist") is False

    def test_add_record(self, store):
        ds = store.create_dataset("records-ds")
        rec = store.add_record(ds["id"], {"text": "hello", "label": 1})
        assert rec is not None
        assert rec["data"]["text"] == "hello"
        assert rec["data"]["label"] == 1
        updated = store.get_dataset(ds["id"])
        assert updated["record_count"] == 1

    def test_add_record_no_dataset(self, store):
        assert store.add_record("nonexist", {"text": "x"}) is None

    def test_add_records_bulk(self, store):
        ds = store.create_dataset("bulk")
        records = [{"text": f"record {i}"} for i in range(10)]
        count = store.add_records(ds["id"], records)
        assert count == 10
        updated = store.get_dataset(ds["id"])
        assert updated["record_count"] == 10

    def test_list_records(self, store):
        ds = store.create_dataset("list-rec")
        store.add_record(ds["id"], {"idx": 0})
        store.add_record(ds["id"], {"idx": 1})
        store.add_record(ds["id"], {"idx": 2})
        records = store.list_records(ds["id"])
        assert len(records) == 3

    def test_list_records_pagination(self, store):
        ds = store.create_dataset("page-rec")
        for i in range(20):
            store.add_record(ds["id"], {"idx": i})
        page1 = store.list_records(ds["id"], limit=5, offset=0)
        page2 = store.list_records(ds["id"], limit=5, offset=5)
        assert len(page1) == 5
        assert len(page2) == 5
        assert page1[0]["index"] != page2[0]["index"]

    def test_get_record(self, store):
        ds = store.create_dataset("get-rec")
        rec = store.add_record(ds["id"], {"x": 1})
        fetched = store.get_record(rec["id"])
        assert fetched is not None
        assert fetched["data"]["x"] == 1

    def test_delete_record(self, store):
        ds = store.create_dataset("del-rec")
        rec = store.add_record(ds["id"], {"x": 1})
        assert store.delete_record(rec["id"]) is True
        assert store.get_record(rec["id"]) is None

    def test_search_records(self, store):
        ds = store.create_dataset("search-ds")
        store.add_record(ds["id"], {"text": "hello world"})
        store.add_record(ds["id"], {"text": "goodbye world"})
        results = store.search_records(ds["id"], "hello")
        assert len(results) == 1

    def test_import_export_jsonl(self, store):
        ds = store.create_dataset("jsonl-test")
        store.add_record(ds["id"], {"a": 1})
        store.add_record(ds["id"], {"b": 2})
        tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False, mode="w")
        tmp.close()
        try:
            count = store.export_jsonl(ds["id"], tmp.name)
            assert count == 2
            ds2 = store.create_dataset("imported")
            imported = store.import_jsonl(ds2["id"], tmp.name)
            assert imported == 2
        finally:
            os.unlink(tmp.name)


class TestFileStore:
    @pytest.fixture
    def store(self):
        tmp = tempfile.mkdtemp()
        fs = FileStore(tmp)
        yield fs

    def test_store_bytes(self, store):
        meta = store.store(b"hello file store", "test.txt", "text/plain")
        assert meta.filename == "test.txt"
        assert meta.size_bytes == 16
        assert meta.content_type == "text/plain"
        assert len(meta.checksum_sha256) == 64

    def test_store_stream(self, store):
        import io
        stream = io.BytesIO(b"stream data here")
        meta = store.store(stream, "stream.bin")
        assert meta.size_bytes == 16

    def test_retrieve(self, store):
        meta = store.store(b"data", "f.txt")
        data = store.retrieve(meta.file_id)
        assert data == b"data"

    def test_retrieve_not_found(self, store):
        assert store.retrieve("nonexistent") is None

    def test_retrieve_stream(self, store):
        meta = store.store(b"stream data", "f.bin")
        stream = store.retrieve_stream(meta.file_id)
        assert stream is not None
        assert stream.read() == b"stream data"
        stream.close()

    def test_get_metadata(self, store):
        meta = store.store(b"data", "f.txt")
        fetched = store.get_metadata(meta.file_id)
        assert fetched is not None
        assert fetched.file_id == meta.file_id

    def test_get_metadata_not_found(self, store):
        assert store.get_metadata("nope") is None

    def test_delete(self, store):
        meta = store.store(b"data", "f.txt")
        assert store.delete(meta.file_id) is True
        assert store.get_metadata(meta.file_id) is None

    def test_delete_not_found(self, store):
        assert store.delete("nope") is False

    def test_verify_checksum(self, store):
        meta = store.store(b"verify me", "f.txt")
        assert store.verify_checksum(meta.file_id) is True
        path = store.base_path / f"{meta.file_id}_f.txt"
        with open(path, "ab") as f:
            f.write(b"tamper")
        assert store.verify_checksum(meta.file_id) is False

    def test_list_files(self, store):
        store.store(b"a", "a.txt")
        store.store(b"b", "b.txt")
        files = store.list_files()
        assert len(files) == 2

    def test_get_size(self, store):
        meta = store.store(b"12345", "f.txt")
        assert store.get_size(meta.file_id) == 5

    def test_chunked_upload_single(self, store):
        file_id = "chunked_test"
        result = store.store_chunked(file_id, b"complete data", 0, 1)
        assert result is True
        meta = store.get_metadata(file_id)
        assert meta is not None
        assert meta.size_bytes == len(b"complete data")

    def test_chunked_upload_multi(self, store):
        file_id = "multi_chunk"
        data = b"x" * 100
        mid_result = store.store_chunked(file_id, data[:50], 0, 2)
        assert mid_result is False
        final_result = store.store_chunked(file_id, data[50:], 1, 2)
        assert final_result is True
        meta = store.get_metadata(file_id)
        assert meta is not None
        assert meta.size_bytes == 100
