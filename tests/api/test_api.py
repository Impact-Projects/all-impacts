from __future__ import annotations

import json
import pytest
from fastapi.testclient import TestClient
from datetime import datetime

from api.main import app
from api.deps import (
    AuthService,
    DatasetStore,
    InferenceMetricsTracker,
    ModelRegistry,
    get_auth_service,
    get_dataset_store,
    get_metrics_tracker,
    get_registry,
)
from api.background import BackgroundTaskManager, get_task_manager
from api.schemas.models import (
    ComponentEnum,
    ModelArchitectureEnum,
    ModelLoadRequest,
    QuantizationEnum,
)
from api.schemas.auth import LoginRequest, UserCreate
from api.schemas.inference import InferRequest
from api.schemas.training import TrainingConfig, TrainingStrategyEnum
from api.schemas.benchmarks import BenchmarkConfig, BenchmarkTypeEnum
from api.schemas.datasets import DatasetRegisterRequest, DatasetTypeEnum, DatasetSourceEnum
from api.schemas.plugins import PluginInstallRequest
from api.schemas.jobs import JobStatusEnum, JobTypeEnum

client = TestClient(app)


@pytest.fixture(autouse=True)
def reset_state():
    registry = get_registry()
    registry._models.clear()
    auth = get_auth_service()
    auth._api_keys.clear()
    auth._users.clear()
    auth._refresh_tokens.clear()
    metrics = get_metrics_tracker()
    metrics._requests.clear()
    metrics._tokens.clear()
    metrics._latencies.clear()
    metrics._errors = 0
    ds = get_dataset_store()
    ds._datasets.clear()
    from api.routes.training import _training_jobs, _training_logs
    _training_jobs.clear()
    _training_logs.clear()
    from api.routes.benchmarks import _benchmark_jobs
    _benchmark_jobs.clear()
    from api.routes.plugins import _installed_plugins, _builtin_plugins
    _installed_plugins.clear()
    for p in _builtin_plugins:
        _installed_plugins[p["name"]] = p
    yield


def _register_and_login() -> str:
    client.post("/api/v1/auth/register", json={
        "username": "testuser",
        "email": "test@example.com",
        "password": "testpass123",
        "role": "user",
    })
    resp = client.post("/api/v1/auth/login", json={
        "username": "testuser",
        "password": "testpass123",
    })
    data = resp.json()
    return data["access_token"]


def _get_auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


class TestHealth:
    def test_health_endpoint(self):
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["version"] == "1.0.0"

    def test_root_endpoint(self):
        resp = client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert "name" in data
        assert "docs" in data

    def test_openapi_schema(self):
        resp = client.get("/api/v1/openapi.json")
        assert resp.status_code == 200
        data = resp.json()
        assert data["info"]["title"] == "LMDD REST API"
        assert len(data["paths"]) > 0


class TestModels:
    def test_list_models_empty(self):
        resp = client.get("/api/v1/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0

    def test_load_model(self):
        token = _register_and_login()
        headers = _get_auth_header(token)
        resp = client.post("/api/v1/models", json={
            "model_id": "llava-hf/llava-1.5-7b-hf",
            "name": "my-model",
            "quantization": "int8",
            "architecture": "llava",
            "components": ["mad", "ara", "lime", "avcr"],
        }, headers=headers)
        assert resp.status_code == 201
        data = resp.json()
        assert data["name"] == "my-model"
        assert data["model_id"] == "llava-hf/llava-1.5-7b-hf"
        assert data["is_loaded"] is True

    def test_load_model_duplicate(self):
        token = _register_and_login()
        headers = _get_auth_header(token)
        client.post("/api/v1/models", json={
            "model_id": "llava-hf/llava-1.5-7b-hf",
            "name": "my-model",
        }, headers=headers)
        resp = client.post("/api/v1/models", json={
            "model_id": "llava-hf/llava-1.5-7b-hf",
            "name": "my-model",
        }, headers=headers)
        assert resp.status_code == 409

    def test_get_model(self):
        token = _register_and_login()
        headers = _get_auth_header(token)
        client.post("/api/v1/models", json={
            "model_id": "llava-hf/llava-1.5-7b-hf",
            "name": "my-model",
        }, headers=headers)
        resp = client.get("/api/v1/models/my-model")
        assert resp.status_code == 200
        assert resp.json()["name"] == "my-model"

    def test_get_model_not_found(self):
        resp = client.get("/api/v1/models/nonexistent")
        assert resp.status_code == 404

    def test_unload_model(self):
        token = _register_and_login()
        admin_token = _get_admin_token()
        headers = _get_auth_header(admin_token)
        client.post("/api/v1/models", json={
            "model_id": "llava-hf/llava-1.5-7b-hf",
            "name": "my-model",
        }, headers=_get_auth_header(token))
        resp = client.delete("/api/v1/models/my-model", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["unloaded"] is True

    def test_unload_model_not_found(self):
        token = _get_admin_token()
        resp = client.delete("/api/v1/models/nonexistent", headers=_get_auth_header(token))
        assert resp.status_code == 404

    def test_update_model(self):
        token = _register_and_login()
        headers = _get_auth_header(token)
        client.post("/api/v1/models", json={
            "model_id": "llava-hf/llava-1.5-7b-hf",
            "name": "my-model",
        }, headers=headers)
        resp = client.patch("/api/v1/models/my-model", json={
            "components": ["mad", "ara", "lime"],
        }, headers=headers)
        assert resp.status_code == 200
        assert "mad" in [c["value"] for c in resp.json()["components"]]

    def test_get_model_status(self):
        token = _register_and_login()
        headers = _get_auth_header(token)
        client.post("/api/v1/models", json={
            "model_id": "llava-hf/llava-1.5-7b-hf",
            "name": "my-model",
        }, headers=headers)
        resp = client.get("/api/v1/models/my-model/status")
        assert resp.status_code == 200
        assert resp.json()["model_name"] == "my-model"

    def test_list_models_with_data(self):
        token = _register_and_login()
        headers = _get_auth_header(token)
        client.post("/api/v1/models", json={
            "model_id": "llava-hf/llava-1.5-7b-hf",
            "name": "model-a",
        }, headers=headers)
        client.post("/api/v1/models", json={
            "model_id": "llava-hf/llava-1.5-7b-hf",
            "name": "model-b",
        }, headers=headers)
        resp = client.get("/api/v1/models")
        assert resp.json()["total"] == 2


class TestInference:
    def _setup_model(self) -> str:
        token = _register_and_login()
        headers = _get_auth_header(token)
        client.post("/api/v1/models", json={
            "model_id": "llava-hf/llava-1.5-7b-hf",
            "name": "test-model",
        }, headers=headers)
        return token

    def test_infer_sync(self):
        self._setup_model()
        resp = client.post("/api/v1/infer", json={
            "model": "test-model",
            "prompt": "Describe this image",
            "max_tokens": 50,
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["model"] == "test-model"
        assert data["tokens_generated"] > 0
        assert data["generated_text"]
        assert data["mad_weights"] is not None

    def test_infer_model_not_loaded(self):
        resp = client.post("/api/v1/infer", json={
            "model": "no-such-model",
            "prompt": "Hello",
        })
        assert resp.status_code == 404

    def test_infer_stream(self):
        self._setup_model()
        with client.stream("POST", "/api/v1/infer/stream", json={
            "model": "test-model",
            "prompt": "Describe this image",
            "max_tokens": 20,
        }) as response:
            assert response.status_code == 200
            chunks = list(response.iter_lines())
            assert len(chunks) > 0
            last_chunk = None
            for line in chunks:
                if line.startswith("data: "):
                    last_chunk = json.loads(line[6:])
            assert last_chunk is not None
            assert last_chunk.get("is_final") is True

    def test_infer_batch(self):
        self._setup_model()
        resp = client.post("/api/v1/infer/batch", json={
            "model": "test-model",
            "items": [
                {"model": "test-model", "prompt": "Q1?", "max_tokens": 10},
                {"model": "test-model", "prompt": "Q2?", "max_tokens": 10},
            ],
            "max_concurrency": 2,
        }, headers=_get_auth_header(self._setup_model()))
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["results"]) == 2
        assert data["total_time_ms"] > 0

    def test_inference_metrics(self):
        self._setup_model()
        client.post("/api/v1/infer", json={
            "model": "test-model",
            "prompt": "Hello",
        })
        resp = client.get("/api/v1/infer/metrics", headers=_get_auth_header(self._setup_model()))
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_requests"] > 0


class TestTraining:
    def _setup_model(self) -> str:
        token = _register_and_login()
        headers = _get_auth_header(token)
        client.post("/api/v1/models", json={
            "model_id": "llava-hf/llava-1.5-7b-hf",
            "name": "train-model",
        }, headers=headers)
        return token

    def test_start_training(self):
        token = self._setup_model()
        resp = client.post("/api/v1/training", json={
            "model_name": "train-model",
            "dataset": "rlhf-v",
            "strategy": "sft_dpo",
            "num_epochs": 1,
            "batch_size": 2,
        }, headers=_get_auth_header(token))
        assert resp.status_code == 201
        data = resp.json()
        assert data["job_id"].startswith("train_")
        assert data["status"] == "created"

    def test_list_training_jobs(self):
        resp = client.get("/api/v1/training")
        assert resp.status_code == 200

    def test_get_training_job(self):
        token = self._setup_model()
        create = client.post("/api/v1/training", json={
            "model_name": "train-model",
            "dataset": "rlhf-v",
            "strategy": "sft",
            "num_epochs": 1,
        }, headers=_get_auth_header(token))
        job_id = create.json()["job_id"]
        resp = client.get(f"/api/v1/training/{job_id}")
        assert resp.status_code == 200
        assert resp.json()["job_id"] == job_id

    def test_get_training_job_not_found(self):
        resp = client.get("/api/v1/training/no-such-job")
        assert resp.status_code == 404

    def test_cancel_training(self):
        token = self._setup_model()
        admin_token = _get_admin_token()
        create = client.post("/api/v1/training", json={
            "model_name": "train-model",
            "dataset": "rlhf-v",
            "strategy": "sft",
            "num_epochs": 1,
        }, headers=_get_auth_header(token))
        job_id = create.json()["job_id"]
        resp = client.post(f"/api/v1/training/{job_id}/cancel", headers=_get_auth_header(admin_token))
        assert resp.status_code == 200

    def test_training_logs(self):
        token = self._setup_model()
        create = client.post("/api/v1/training", json={
            "model_name": "train-model",
            "dataset": "rlhf-v",
            "strategy": "sft",
            "num_epochs": 1,
        }, headers=_get_auth_header(token))
        job_id = create.json()["job_id"]
        import asyncio
        resp = client.get(f"/api/v1/training/{job_id}/logs")
        assert resp.status_code == 200


class TestBenchmarks:
    def _setup_model(self) -> str:
        token = _register_and_login()
        client.post("/api/v1/models", json={
            "model_id": "llava-hf/llava-1.5-7b-hf",
            "name": "bench-model",
        }, headers=_get_auth_header(token))
        return token

    def test_run_benchmark(self):
        token = self._setup_model()
        resp = client.post("/api/v1/benchmarks", json={
            "model": "bench-model",
            "benchmarks": ["pope", "chair"],
        }, headers=_get_auth_header(token))
        assert resp.status_code == 201
        data = resp.json()
        assert data["job_id"].startswith("bench_")

    def test_list_benchmarks(self):
        resp = client.get("/api/v1/benchmarks")
        assert resp.status_code == 200

    def test_get_benchmark(self):
        token = self._setup_model()
        create = client.post("/api/v1/benchmarks", json={
            "model": "bench-model",
            "benchmarks": ["pope"],
        }, headers=_get_auth_header(token))
        job_id = create.json()["job_id"]
        resp = client.get(f"/api/v1/benchmarks/{job_id}")
        assert resp.status_code == 200

    def test_get_benchmark_not_found(self):
        resp = client.get("/api/v1/benchmarks/no-such-job")
        assert resp.status_code == 404

    def test_compare_benchmarks(self):
        resp = client.post("/api/v1/benchmarks/compare", json={
            "job_ids": ["a", "b"],
            "metrics": ["accuracy", "f1"],
        })
        assert resp.status_code == 200
        assert "comparisons" in resp.json()

    def test_export_benchmark(self):
        token = self._setup_model()
        create = client.post("/api/v1/benchmarks", json={
            "model": "bench-model",
            "benchmarks": ["pope"],
        }, headers=_get_auth_header(token))
        job_id = create.json()["job_id"]
        resp = client.post("/api/v1/benchmarks/export", json={
            "job_id": job_id,
            "format": "json",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert data["format"] == "json"

    def test_export_csv(self):
        token = self._setup_model()
        create = client.post("/api/v1/benchmarks", json={
            "model": "bench-model",
            "benchmarks": ["pope"],
        }, headers=_get_auth_header(token))
        job_id = create.json()["job_id"]
        resp = client.post("/api/v1/benchmarks/export", json={
            "job_id": job_id,
            "format": "csv",
        })
        assert resp.status_code == 200
        assert resp.json()["content_type"] == "text/csv"


class TestDatasets:
    def test_register_dataset(self):
        token = _register_and_login()
        resp = client.post("/api/v1/datasets", json={
            "name": "my-dataset",
            "dataset_type": "vqa",
            "source": "huggingface",
            "source_path": "HalfMoon/RLHF-V-Dataset",
        }, headers=_get_auth_header(token))
        assert resp.status_code == 201
        assert resp.json()["name"] == "my-dataset"

    def test_register_duplicate(self):
        token = _register_and_login()
        headers = _get_auth_header(token)
        client.post("/api/v1/datasets", json={
            "name": "my-dataset",
            "dataset_type": "vqa",
            "source": "huggingface",
            "source_path": "HalfMoon/RLHF-V-Dataset",
        }, headers=headers)
        resp = client.post("/api/v1/datasets", json={
            "name": "my-dataset",
            "dataset_type": "vqa",
            "source": "huggingface",
            "source_path": "HalfMoon/RLHF-V-Dataset",
        }, headers=headers)
        assert resp.status_code == 409

    def test_list_datasets(self):
        resp = client.get("/api/v1/datasets")
        assert resp.status_code == 200

    def test_get_dataset(self):
        token = _register_and_login()
        client.post("/api/v1/datasets", json={
            "name": "my-dataset",
            "dataset_type": "vqa",
            "source": "huggingface",
            "source_path": "HalfMoon/RLHF-V-Dataset",
        }, headers=_get_auth_header(token))
        resp = client.get("/api/v1/datasets/my-dataset")
        assert resp.status_code == 200
        assert resp.json()["name"] == "my-dataset"

    def test_get_dataset_not_found(self):
        resp = client.get("/api/v1/datasets/no-such-dataset")
        assert resp.status_code == 404

    def test_remove_dataset(self):
        token = _register_and_login()
        admin_token = _get_admin_token()
        client.post("/api/v1/datasets", json={
            "name": "my-dataset",
            "dataset_type": "vqa",
            "source": "huggingface",
            "source_path": "HalfMoon/RLHF-V-Dataset",
        }, headers=_get_auth_header(token))
        resp = client.delete("/api/v1/datasets/my-dataset", headers=_get_auth_header(admin_token))
        assert resp.status_code == 200
        assert resp.json()["removed"] is True


class TestJobs:
    def test_list_jobs(self):
        resp = client.get("/api/v1/jobs")
        assert resp.status_code == 200

    def test_get_job_not_found(self):
        resp = client.get("/api/v1/jobs/no-such-job")
        assert resp.status_code == 404

    def test_cancel_job_not_found(self):
        admin_token = _get_admin_token()
        resp = client.post("/api/v1/jobs/no-such-job/cancel", headers=_get_auth_header(admin_token))
        assert resp.status_code == 404

    def test_job_logs_not_found(self):
        resp = client.get("/api/v1/jobs/no-such-job/logs")
        assert resp.status_code == 404

    def test_create_and_list_job(self):
        tm = get_task_manager()
        task = tm.create_task(
            job_type=JobTypeEnum.system,
            name="test-job",
        )
        resp = client.get("/api/v1/jobs")
        data = resp.json()
        assert data["total"] >= 1

    def test_job_logs(self):
        tm = get_task_manager()
        task = tm.create_task(
            job_type=JobTypeEnum.system,
            name="log-test",
        )
        task.log("Test log entry")
        resp = client.get(f"/api/v1/jobs/{task.job_id}/logs")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["logs"]) == 1

    def test_job_logs_stream(self):
        tm = get_task_manager()
        task = tm.create_task(
            job_type=JobTypeEnum.system,
            name="stream-test",
        )
        task.log("Stream test")
        with client.stream("GET", f"/api/v1/jobs/{task.job_id}/logs/stream") as response:
            assert response.status_code == 200


class TestPlugins:
    def test_list_plugins(self):
        resp = client.get("/api/v1/plugins")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] >= 5
        names = [p["name"] for p in data["plugins"]]
        assert "mad" in names
        assert "ara" in names

    def test_get_plugin(self):
        resp = client.get("/api/v1/plugins/mad")
        assert resp.status_code == 200
        assert resp.json()["name"] == "mad"

    def test_get_plugin_not_found(self):
        resp = client.get("/api/v1/plugins/no-such-plugin")
        assert resp.status_code == 404

    def test_install_plugin(self):
        token = _get_admin_token()
        resp = client.post("/api/v1/plugins", json={
            "source": "/path/to/custom_plugin.py",
            "name": "custom-plugin",
        }, headers=_get_auth_header(token))
        assert resp.status_code == 201
        assert resp.json()["installed"] is True

    def test_install_duplicate(self):
        token = _get_admin_token()
        headers = _get_auth_header(token)
        client.post("/api/v1/plugins", json={
            "source": "/path/to/p1.py",
            "name": "dup-plugin",
        }, headers=headers)
        resp = client.post("/api/v1/plugins", json={
            "source": "/path/to/p2.py",
            "name": "dup-plugin",
        }, headers=headers)
        assert resp.status_code == 409

    def test_remove_plugin(self):
        token = _get_admin_token()
        headers = _get_auth_header(token)
        client.post("/api/v1/plugins", json={
            "source": "/path/to/removable.py",
            "name": "remove-me",
        }, headers=headers)
        resp = client.delete("/api/v1/plugins/remove-me", headers=headers)
        assert resp.status_code == 200
        assert resp.json()["removed"] is True

    def test_remove_builtin_plugin(self):
        token = _get_admin_token()
        resp = client.delete("/api/v1/plugins/mad", headers=_get_auth_header(token))
        assert resp.status_code == 200
        assert resp.json()["removed"] is False

    def test_update_plugin_config(self):
        token = _get_admin_token()
        resp = client.patch("/api/v1/plugins/mad/config", json={
            "config": {"gamma": 3.0},
        }, headers=_get_auth_header(token))
        assert resp.status_code == 200
        assert resp.json()["config"]["gamma"] == 3.0

    def test_toggle_plugin(self):
        token = _get_admin_token()
        resp = client.post("/api/v1/plugins/mad/toggle?enable=false", headers=_get_auth_header(token))
        assert resp.status_code == 200
        assert resp.json()["enabled"] is False


class TestAuth:
    def test_login_success(self):
        client.post("/api/v1/auth/register", json={
            "username": "logintest",
            "email": "login@test.com",
            "password": "pass1234",
            "role": "user",
        })
        resp = client.post("/api/v1/auth/login", json={
            "username": "logintest",
            "password": "pass1234",
        })
        assert resp.status_code == 200
        data = resp.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"

    def test_login_failure(self):
        resp = client.post("/api/v1/auth/login", json={
            "username": "nobody",
            "password": "wrong",
        })
        assert resp.status_code == 401

    def test_register(self):
        resp = client.post("/api/v1/auth/register", json={
            "username": "newuser",
            "email": "new@test.com",
            "password": "newpass1234",
            "role": "user",
        })
        assert resp.status_code == 201
        assert resp.json()["username"] == "newuser"

    def test_register_duplicate(self):
        client.post("/api/v1/auth/register", json={
            "username": "dupuser",
            "email": "dup@test.com",
            "password": "pass1234",
            "role": "user",
        })
        resp = client.post("/api/v1/auth/register", json={
            "username": "dupuser",
            "email": "dup2@test.com",
            "password": "pass1234",
            "role": "user",
        })
        assert resp.status_code == 409

    def test_get_me(self):
        token = _register_and_login()
        resp = client.get("/api/v1/auth/me", headers=_get_auth_header(token))
        assert resp.status_code == 200
        assert resp.json()["username"] == "testuser"

    def test_update_me(self):
        token = _register_and_login()
        resp = client.patch("/api/v1/auth/me", json={
            "email": "updated@test.com",
        }, headers=_get_auth_header(token))
        assert resp.status_code == 200
        assert resp.json()["email"] == "updated@test.com"

    def test_refresh_token(self):
        token = _register_and_login()
        login_resp = client.post("/api/v1/auth/login", json={
            "username": "testuser",
            "password": "testpass123",
        })
        refresh_token = login_resp.json()["refresh_token"]
        resp = client.post("/api/v1/auth/refresh", json={
            "refresh_token": refresh_token,
        })
        assert resp.status_code == 200
        assert "access_token" in resp.json()

    def test_refresh_invalid(self):
        resp = client.post("/api/v1/auth/refresh", json={
            "refresh_token": "invalid-token",
        })
        assert resp.status_code == 401

    def test_list_users_admin(self):
        token = _get_admin_token()
        resp = client.get("/api/v1/auth/users", headers=_get_auth_header(token))
        assert resp.status_code == 200

    def test_list_users_forbidden(self):
        token = _register_and_login()
        resp = client.get("/api/v1/auth/users", headers=_get_auth_header(token))
        assert resp.status_code == 403

    def test_get_user_admin(self):
        token = _get_admin_token()
        _register_and_login()
        resp = client.get("/api/v1/auth/users/testuser", headers=_get_auth_header(token))
        assert resp.status_code == 200

    def test_update_user_admin(self):
        admin_token = _get_admin_token()
        _register_and_login()
        resp = client.patch("/api/v1/auth/users/testuser", json={
            "role": "admin",
        }, headers=_get_auth_header(admin_token))
        assert resp.status_code == 200
        assert resp.json()["role"] == "admin"

    def test_create_api_key(self):
        token = _register_and_login()
        resp = client.post("/api/v1/auth/api-keys", json={
            "name": "my-key",
        }, headers=_get_auth_header(token))
        assert resp.status_code == 201
        data = resp.json()
        assert data["full_key"].startswith("lmdd_")
        assert data["name"] == "my-key"

    def test_list_api_keys(self):
        token = _register_and_login()
        client.post("/api/v1/auth/api-keys", json={
            "name": "key1",
        }, headers=_get_auth_header(token))
        resp = client.get("/api/v1/auth/api-keys", headers=_get_auth_header(token))
        assert resp.status_code == 200
        assert len(resp.json()) >= 1

    def test_revoke_api_key(self):
        token = _register_and_login()
        create = client.post("/api/v1/auth/api-keys", json={
            "name": "revoke-me",
        }, headers=_get_auth_header(token))
        key_id = create.json()["id"]
        resp = client.delete(f"/api/v1/auth/api-keys/{key_id}", headers=_get_auth_header(token))
        assert resp.status_code == 200
        assert resp.json()["revoked"] is True


class TestBackground:
    def test_create_task(self):
        tm = get_task_manager()
        task = tm.create_task(JobTypeEnum.system, name="bg-test")
        assert task.job_id is not None
        assert task.status == JobStatusEnum.pending

    def test_run_and_complete(self):
        import asyncio
        tm = get_task_manager()
        task = tm.create_task(JobTypeEnum.system, name="run-test")

        async def dummy_work(t):
            await asyncio.sleep(0.01)
            return {"done": True}

        asyncio.run(tm.run_task(task, dummy_work))
        assert task.status in (JobStatusEnum.completed, JobStatusEnum.running, JobStatusEnum.queued)

    def test_cancel_task(self):
        tm = get_task_manager()
        task = tm.create_task(JobTypeEnum.system, name="cancel-test")
        prev = tm.cancel_task(task.job_id)
        assert prev is not None

    def test_cancel_nonexistent(self):
        tm = get_task_manager()
        prev = tm.cancel_task("no-such-job")
        assert prev is None

    def test_list_tasks_filter(self):
        tm = get_task_manager()
        tm.create_task(JobTypeEnum.system, name="s1")
        tm.create_task(JobTypeEnum.training, name="t1")
        system_jobs, total = tm.list_tasks(job_type=JobTypeEnum.system)
        assert total >= 1

    def test_cleanup_old_tasks(self):
        tm = get_task_manager()
        task = tm.create_task(JobTypeEnum.system, name="old")
        task.status = JobStatusEnum.completed
        import datetime
        task.completed_at = datetime.datetime(2020, 1, 1)
        count = tm.cleanup_old_tasks(max_age_hours=1)
        assert count >= 1

    def test_task_logs(self):
        tm = get_task_manager()
        task = tm.create_task(JobTypeEnum.system, name="loggy")
        task.log("First log")
        task.log("Second log")
        logs, next_ofs, has_more = task.get_logs(offset=0, limit=1)
        assert len(logs) == 1
        assert next_ofs == 1
        assert has_more is True

    def test_task_to_info(self):
        tm = get_task_manager()
        task = tm.create_task(JobTypeEnum.training, name="info-test", metadata={"key": "val"})
        info = task.to_info()
        assert info.job_type == JobTypeEnum.training
        assert info.metadata == {"key": "val"}


class TestMiddleware:
    def test_rate_limit_headers(self):
        for _ in range(3):
            resp = client.get("/api/v1/health")
            assert "X-RateLimit-Limit" in resp.headers

    def test_404_response(self):
        resp = client.get("/api/v1/nonexistent")
        assert resp.status_code == 404

    def test_cors_headers(self):
        resp = client.options("/api/v1/health", headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        })
        assert "access-control-allow-origin" in resp.headers


class TestSchemas:
    def test_model_load_request_defaults(self):
        req = ModelLoadRequest(model_id="test/model")
        assert req.quantization == QuantizationEnum.int8
        assert req.architecture == ModelArchitectureEnum.llava
        assert ComponentEnum.mad in req.components

    def test_infer_request_validation(self):
        with pytest.raises(Exception):
            InferRequest(model="", prompt="")

    def test_dataset_register_request(self):
        req = DatasetRegisterRequest(
            name="test",
            dataset_type=DatasetTypeEnum.vqa,
            source=DatasetSourceEnum.huggingface,
            source_path="path/to/data",
        )
        assert req.split == "train"

    def test_training_config_defaults(self):
        cfg = TrainingConfig(model_name="m", dataset="d")
        assert cfg.strategy == TrainingStrategyEnum.sft_dpo
        assert cfg.lora_r == 16

    def test_benchmark_config(self):
        cfg = BenchmarkConfig(
            model="test",
            benchmarks=[BenchmarkTypeEnum.pope, BenchmarkTypeEnum.chair],
        )
        assert len(cfg.benchmarks) == 2

    def test_login_request_validation(self):
        with pytest.raises(Exception):
            LoginRequest(username="", password="")


def _get_admin_token() -> str:
    auth = get_auth_service()
    auth.create_user("admin", "admin@test.com", "adminpass", role="admin")
    resp = client.post("/api/v1/auth/login", json={
        "username": "admin",
        "password": "adminpass",
    })
    return resp.json()["access_token"]
