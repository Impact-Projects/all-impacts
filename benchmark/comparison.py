import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from benchmark.config import BenchmarkResult, BenchmarkType
from benchmark.results import ResultsManager

logger = logging.getLogger(__name__)


@dataclass
class ComparisonResult:
    benchmark_type: BenchmarkType
    model_a: str
    model_b: str
    metrics: Dict[str, Any]
    significant: bool = False
    p_value: Optional[float] = None
    winner: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "benchmark_type": self.benchmark_type.value,
            "model_a": self.model_a,
            "model_b": self.model_b,
            "metrics": self.metrics,
            "significant": self.significant,
            "p_value": self.p_value,
            "winner": self.winner,
        }


class ComparisonEngine:
    def __init__(self, results_manager: Optional[ResultsManager] = None) -> None:
        self.results_manager = results_manager or ResultsManager()

    def compare(self, result_a: BenchmarkResult, result_b: BenchmarkResult) -> ComparisonResult:
        if result_a.benchmark_type != result_b.benchmark_type:
            raise ValueError("Cannot compare results of different benchmark types")
        btype = result_a.benchmark_type
        metrics: Dict[str, Any] = {}
        significant_results: List[bool] = []
        p_values: List[float] = []
        for key in sorted(set(result_a.metrics.keys()) | set(result_b.metrics.keys())):
            va = result_a.metrics.get(key)
            vb = result_b.metrics.get(key)
            if isinstance(va, dict) and isinstance(vb, dict):
                sub: Dict[str, Any] = {}
                for k in sorted(set(va.keys()) | set(vb.keys())):
                    av = va.get(k, 0)
                    bv = vb.get(k, 0)
                    if isinstance(av, (int, float)) and isinstance(bv, (int, float)):
                        delta = bv - av
                        sub[k] = {"a": av, "b": bv, "delta": round(delta, 4), "direction": "up" if delta > 0 else ("down" if delta < 0 else "same")}
                        if isinstance(av, (int, float)) and isinstance(bv, (int, float)) and k in ("f1", "accuracy", "precision", "recall", "CHAIR_I", "CHAIR_S", "score", "correct"):
                            sig, pv = self._bootstrap_test(av, bv, result_a.samples, result_b.samples)
                            significant_results.append(sig)
                            p_values.append(pv)
                            sub[k]["significant"] = sig
                            sub[k]["p_value"] = round(pv, 4)
                metrics[key] = sub
            elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                delta = vb - va
                metrics[key] = {"a": va, "b": vb, "delta": round(delta, 4), "direction": "up" if delta > 0 else ("down" if delta < 0 else "same")}
                if key in ("total_score",):
                    sig, pv = self._bootstrap_test(va, vb, result_a.samples, result_b.samples)
                    significant_results.append(sig)
                    p_values.append(pv)
                    metrics[key]["significant"] = sig
                    metrics[key]["p_value"] = round(pv, 4)
        p_value = sum(p_values) / len(p_values) if p_values else None
        significant = any(significant_results) if significant_results else False
        winner = self._determine_winner(metrics, btype)
        return ComparisonResult(
            benchmark_type=btype,
            model_a=result_a.model_id,
            model_b=result_b.model_id,
            metrics=metrics,
            significant=significant,
            p_value=p_value,
            winner=winner,
        )

    def compare_by_id(self, run_id_a: str, run_id_b: str) -> ComparisonResult:
        ra = self.results_manager.get_by_id(run_id_a)
        rb = self.results_manager.get_by_id(run_id_b)
        if not ra or not rb:
            missing = "a" if not ra else "b"
            raise ValueError(f"Run {missing} not found")
        return self.compare(ra, rb)

    def compare_models(self, model_a: str, model_b: str,
                       benchmark_type: BenchmarkType) -> Optional[ComparisonResult]:
        runs_a = self.results_manager.get_by_model(model_a)
        runs_b = self.results_manager.get_by_model(model_b)
        runs_a = [r for r in runs_a if r.benchmark_type == benchmark_type]
        runs_b = [r for r in runs_b if r.benchmark_type == benchmark_type]
        if not runs_a or not runs_b:
            return None
        best_a = max(runs_a, key=lambda r: self._score_result(r))
        best_b = max(runs_b, key=lambda r: self._score_result(r))
        return self.compare(best_a, best_b)

    def _score_result(self, result: BenchmarkResult) -> float:
        scores: List[float] = []
        for k, v in result.metrics.items():
            if isinstance(v, dict):
                for vk, vv in v.items():
                    if vk == "f1" and isinstance(vv, (int, float)):
                        scores.append(vv)
                    if vk == "accuracy" and isinstance(vv, (int, float)):
                        scores.append(vv)
                    if vk in ("CHAIR_I", "CHAIR_S") and isinstance(vv, (int, float)):
                        scores.append(-vv)
                    if vk == "score" and isinstance(vv, (int, float)):
                        scores.append(vv)
                    if vk == "correct" and isinstance(vv, (int, float)):
                        scores.append(vv)
            elif isinstance(v, (int, float)):
                if k == "total_score":
                    scores.append(v)
        return sum(scores) / len(scores) if scores else 0.0

    def _bootstrap_test(self, val_a: float, val_b: float,
                        n_a: int, n_b: int, n_bootstrap: int = 1000) -> Tuple[bool, float]:
        if n_a < 5 or n_b < 5:
            return False, 1.0
        p_a = val_a / 100.0 if val_a > 1 else val_a
        p_b = val_b / 100.0 if val_b > 1 else val_b
        if not (0 < p_a < 1) or not (0 < p_b < 1):
            p_a = max(0.01, min(0.99, p_a))
            p_b = max(0.01, min(0.99, p_b))
        import random
        count_extreme = 0
        observed_diff = abs(p_b - p_a)
        for _ in range(n_bootstrap):
            sim_a = sum(1 for _ in range(n_a) if random.random() < p_a) / n_a
            sim_b = sum(1 for _ in range(n_b) if random.random() < p_b) / n_b
            if abs(sim_b - sim_a) >= observed_diff:
                count_extreme += 1
        p_value = count_extreme / n_bootstrap
        return p_value < 0.05, p_value

    def _determine_winner(self, metrics: Dict[str, Any], btype: BenchmarkType) -> Optional[str]:
        a_score = 0.0
        b_score = 0.0
        for key, value in metrics.items():
            if isinstance(value, dict) and "a" in value and "b" in value:
                if isinstance(value["a"], (int, float)) and isinstance(value["b"], (int, float)):
                    if btype == BenchmarkType.CHAIR:
                        if value["a"] < value["b"]:
                            a_score += 1
                        elif value["b"] < value["a"]:
                            b_score += 1
                    else:
                        if value["a"] > value["b"]:
                            a_score += 1
                        elif value["b"] > value["a"]:
                            b_score += 1
            elif isinstance(value, dict):
                for k, v in value.items():
                    if isinstance(v, dict) and "a" in v and "b" in v:
                        if isinstance(v["a"], (int, float)) and isinstance(v["b"], (int, float)):
                            if btype == BenchmarkType.CHAIR and k in ("CHAIR_I", "CHAIR_S"):
                                if v["a"] < v["b"]:
                                    a_score += 1
                                elif v["b"] < v["a"]:
                                    b_score += 1
                            else:
                                if v["a"] > v["b"]:
                                    a_score += 1
                                elif v["b"] > v["a"]:
                                    b_score += 1
        if a_score > b_score:
            return "a"
        if b_score > a_score:
            return "b"
        return None
