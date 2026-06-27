from __future__ import annotations
import copy
import json
import logging
import math
import os
import random
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch

from .config import HPOConfig, TrainingConfig

logger = logging.getLogger(__name__)


@dataclass
class TrialResult:
    trial_id: int
    params: Dict[str, Any]
    metrics: Dict[str, float]
    objective_value: float
    elapsed_seconds: float
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    status: str = "completed"


class HPOSearcher:
    def __init__(self, config: HPOConfig) -> None:
        self.config = config
        self.results: List[TrialResult] = []
        self._best_result: Optional[TrialResult] = None
        self._rng = random.Random(config.random_seed)

    def sample_params(self, trial_id: int) -> Dict[str, Any]:
        if self.config.method == "grid":
            return self._sample_grid(trial_id)
        elif self.config.method == "random":
            return self._sample_random()
        elif self.config.method == "bayesian":
            return self._sample_bayesian(trial_id)
        else:
            raise ValueError(f"Unknown HPO method: {self.config.method}")

    def _sample_grid(self, trial_id: int) -> Dict[str, Any]:
        space = self.config.search_space
        grid_values: Dict[str, List[Any]] = {}
        for param_name, spec in space.items():
            low = spec["low"]
            high = spec["high"]
            spec_type = spec.get("type", "float")
            n_grid = spec.get("n_grid", 5)
            if spec_type == "float":
                grid_values[param_name] = [low + (high - low) * i / (n_grid - 1) for i in range(n_grid)]
            elif spec_type == "int":
                step = max(1, int((high - low) / (n_grid - 1)))
                grid_values[param_name] = list(range(int(low), int(high) + 1, step))
            elif spec_type == "log":
                log_low = math.log(low) if low > 0 else -10
                log_high = math.log(high) if high > 0 else 10
                grid_values[param_name] = [math.exp(log_low + (log_high - log_low) * i / (n_grid - 1)) for i in range(n_grid)]

        total_combinations = 1
        for v in grid_values.values():
            total_combinations *= len(v)

        idx = trial_id % total_combinations
        params: Dict[str, Any] = {}
        for param_name, values in grid_values.items():
            grid_size = len(values)
            param_idx = idx % grid_size
            idx = idx // grid_size
            params[param_name] = values[param_idx]
        return params

    def _sample_random(self) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        for param_name, spec in self.config.search_space.items():
            low = spec["low"]
            high = spec["high"]
            spec_type = spec.get("type", "float")
            if spec_type == "int":
                params[param_name] = self._rng.randint(int(low), int(high))
            elif spec_type == "log":
                log_low = math.log(low) if low > 0 else -10
                log_high = math.log(high) if high > 0 else 10
                params[param_name] = math.exp(self._rng.uniform(log_low, log_high))
            else:
                params[param_name] = self._rng.uniform(low, high)
        return params

    def _sample_bayesian(self, trial_id: int) -> Dict[str, Any]:
        if len(self.results) < 3:
            return self._sample_random()

        best_params = self._best_result.params if self._best_result else {}
        params: Dict[str, Any] = {}
        for param_name, spec in self.config.search_space.items():
            low = spec["low"]
            high = spec["high"]
            spec_type = spec.get("type", "float")

            if param_name in best_params:
                center = best_params[param_name]
                radius = (high - low) * 0.2
                search_low = max(low, center - radius)
                search_high = min(high, center + radius)
                if spec_type == "int":
                    params[param_name] = self._rng.randint(int(search_low), int(search_high))
                else:
                    params[param_name] = self._rng.uniform(search_low, search_high)
            else:
                if spec_type == "int":
                    params[param_name] = self._rng.randint(int(low), int(high))
                else:
                    params[param_name] = self._rng.uniform(low, high)

        return params

    def _gp_predict(self, params: Dict[str, Any]) -> float:
        if len(self.results) < 2:
            return 0.0
        X: List[Tuple[float, ...]] = []
        y: List[float] = []
        for r in self.results:
            vec = self._params_to_vector(r.params)
            X.append(vec)
            y.append(r.objective_value)

        query_vec = self._params_to_vector(params)
        n = len(X)
        kernel_matrix = [[self._rbf_kernel(X[i], X[j]) for j in range(n)] for i in range(n)]
        k_star = [self._rbf_kernel(query_vec, X[i]) for i in range(n)]
        noise = 1e-6

        K = torch.tensor(kernel_matrix) + noise * torch.eye(n)
        k_s = torch.tensor(k_star).unsqueeze(0)

        try:
            K_inv = torch.linalg.inv(K)
            mu = (k_s @ K_inv @ torch.tensor(y).float()).item()
            return mu
        except (torch.linalg.LinAlgError, RuntimeError):
            return float(sum(y)) / len(y)

    def _params_to_vector(self, params: Dict[str, Any]) -> Tuple[float, ...]:
        vec: List[float] = []
        for param_name, spec in self.config.search_space.items():
            if param_name in params:
                val = params[param_name]
                low = spec["low"]
                high = spec["high"]
                normalized = (val - low) / (high - low) if high > low else 0.0
                vec.append(normalized)
        return tuple(vec)

    def _rbf_kernel(self, x1: Tuple[float, ...], x2: Tuple[float, ...], length_scale: float = 1.0) -> float:
        squared_dist = sum((a - b) ** 2 for a, b in zip(x1, x2))
        return math.exp(-0.5 * squared_dist / (length_scale ** 2))

    def record_result(self, result: TrialResult) -> None:
        self.results.append(result)
        if self._best_result is None:
            self._best_result = result
        else:
            best_val = self._best_result.objective_value
            is_better = (
                result.objective_value < best_val
                if self.config.optimize_mode == "min"
                else result.objective_value > best_val
            )
            if is_better:
                self._best_result = result
        self._save_results()

    @property
    def best_params(self) -> Dict[str, Any]:
        if self._best_result is None:
            return {}
        return self._best_result.params

    @property
    def best_objective(self) -> Optional[float]:
        if self._best_result is None:
            return None
        return self._best_result.objective_value

    def get_top_n(self, n: int = 5) -> List[TrialResult]:
        sorted_results = sorted(
            self.results,
            key=lambda r: r.objective_value,
            reverse=(self.config.optimize_mode == "max"),
        )
        return sorted_results[:n]

    def should_stop_early(self) -> bool:
        if len(self.results) < self.config.early_stopping_rounds:
            return False
        recent = self.results[-self.config.early_stopping_rounds:]
        values = [r.objective_value for r in recent]
        if len(values) < 2:
            return False
        improvement = abs(values[-1] - values[0]) / max(abs(values[0]), 1e-8)
        return improvement < 0.001

    def _save_results(self) -> None:
        output_dir = Path(self.config.hp_base_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        results_path = output_dir / "hpo_results.json"
        data = {
            "config": {
                "method": self.config.method,
                "n_trials": self.config.n_trials,
                "search_space": self.config.search_space,
                "optimize_metric": self.config.optimize_metric,
                "optimize_mode": self.config.optimize_mode,
            },
            "best_params": self.best_params,
            "best_objective": self.best_objective,
            "trials": [
                {
                    "trial_id": r.trial_id,
                    "params": r.params,
                    "metrics": r.metrics,
                    "objective_value": r.objective_value,
                    "elapsed_seconds": r.elapsed_seconds,
                    "timestamp": r.timestamp,
                    "status": r.status,
                }
                for r in self.results
            ],
        }
        with open(str(results_path), "w") as f:
            json.dump(data, f, indent=2, default=str)


def run_hpo_trial(
    params: Dict[str, Any],
    trial_id: int,
    train_fn: Callable[[Dict[str, Any]], Dict[str, float]],
    hpo_config: HPOConfig,
) -> TrialResult:
    import time
    start = time.time()
    try:
        metrics = train_fn(params)
        objective_value = metrics.get(hpo_config.optimize_metric, float("inf"))
        elapsed = time.time() - start
        return TrialResult(
            trial_id=trial_id,
            params=params,
            metrics=metrics,
            objective_value=objective_value,
            elapsed_seconds=elapsed,
            status="completed",
        )
    except Exception as exc:
        elapsed = time.time() - start
        logger.error("Trial %d failed: %s", trial_id, exc)
        return TrialResult(
            trial_id=trial_id,
            params=params,
            metrics={"error": str(exc)},
            objective_value=float("inf") if hpo_config.optimize_mode == "min" else float("-inf"),
            elapsed_seconds=elapsed,
            status="failed",
        )


def run_hpo(
    hpo_config: HPOConfig,
    train_fn: Callable[[Dict[str, Any]], Dict[str, float]],
    progress_callback: Optional[Callable[[int, int, TrialResult], None]] = None,
) -> HPOSearcher:
    searcher = HPOSearcher(hpo_config)

    for trial_id in range(hpo_config.n_trials):
        params = searcher.sample_params(trial_id)
        logger.info("HPO trial %d/%d | Params: %s", trial_id + 1, hpo_config.n_trials, params)
        result = run_hpo_trial(params, trial_id, train_fn, hpo_config)
        searcher.record_result(result)

        if progress_callback is not None:
            progress_callback(trial_id, hpo_config.n_trials, result)

        if searcher.should_stop_early():
            logger.info("HPO early stopping triggered after %d trials", trial_id + 1)
            break

    logger.info(
        "HPO complete | Best objective: %.6f | Best params: %s",
        searcher.best_objective,
        searcher.best_params,
    )

    return searcher
