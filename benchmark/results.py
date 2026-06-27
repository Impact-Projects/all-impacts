import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from benchmark.config import BenchmarkResult, BenchmarkType

logger = logging.getLogger(__name__)


class ResultsManager:
    def __init__(self, storage_path: Optional[str] = None) -> None:
        self.storage_path = storage_path or os.path.join(
            os.path.dirname(__file__), "results", "results_db.json"
        )
        self._results: List[BenchmarkResult] = []
        self._load()

    def _load(self) -> None:
        path = Path(self.storage_path)
        if path.exists():
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                self._results = [BenchmarkResult.from_dict(r) for r in data]
                logger.info("Loaded %d results from %s", len(self._results), self.storage_path)
            except Exception as e:
                logger.warning("Failed to load results: %s", e)
                self._results = []

    def _save(self) -> None:
        path = Path(self.storage_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump([r.to_dict() for r in self._results], f, indent=2, default=str)

    def add_result(self, result: BenchmarkResult) -> None:
        self._results.append(result)
        self._save()
        logger.info("Saved result %s (%s)", result.run_id, result.benchmark_type.value)

    def get_all(self) -> List[BenchmarkResult]:
        return list(self._results)

    def get_by_id(self, run_id: str) -> Optional[BenchmarkResult]:
        for r in self._results:
            if r.run_id == run_id:
                return r
        return None

    def get_by_type(self, benchmark_type: BenchmarkType) -> List[BenchmarkResult]:
        return [r for r in self._results if r.benchmark_type == benchmark_type]

    def get_by_model(self, model_id: str) -> List[BenchmarkResult]:
        return [r for r in self._results if r.model_id == model_id]

    def get_latest(self, benchmark_type: Optional[BenchmarkType] = None,
                   model_id: Optional[str] = None) -> Optional[BenchmarkResult]:
        filtered = self._results
        if benchmark_type:
            filtered = [r for r in filtered if r.benchmark_type == benchmark_type]
        if model_id:
            filtered = [r for r in filtered if r.model_id == model_id]
        if not filtered:
            return None
        return max(filtered, key=lambda r: r.created_at)

    def query(self, benchmark_type: Optional[BenchmarkType] = None,
              model_id: Optional[str] = None,
              limit: int = 10) -> List[BenchmarkResult]:
        filtered = list(self._results)
        if benchmark_type:
            filtered = [r for r in filtered if r.benchmark_type == benchmark_type]
        if model_id:
            filtered = [r for r in filtered if r.model_id == model_id]
        filtered.sort(key=lambda r: r.created_at, reverse=True)
        return filtered[:limit]

    def delete(self, run_id: str) -> bool:
        before = len(self._results)
        self._results = [r for r in self._results if r.run_id != run_id]
        if len(self._results) < before:
            self._save()
            return True
        return False

    def clear(self) -> None:
        self._results.clear()
        self._save()

    def get_summary(self) -> Dict[str, Any]:
        summary: Dict[str, Any] = {
            "total_runs": len(self._results),
            "by_type": {},
            "by_model": {},
            "latest_run": None,
        }
        for r in self._results:
            bt = r.benchmark_type.value
            summary["by_type"][bt] = summary["by_type"].get(bt, 0) + 1
            mid = r.model_id
            summary["by_model"][mid] = summary["by_model"].get(mid, 0) + 1
        if self._results:
            latest = max(self._results, key=lambda r: r.created_at)
            summary["latest_run"] = {"run_id": latest.run_id, "type": latest.benchmark_type.value,
                                     "model": latest.model_id, "created_at": latest.created_at}
        return summary

    def compare(self, run_id_a: str, run_id_b: str) -> Dict[str, Any]:
        ra = self.get_by_id(run_id_a)
        rb = self.get_by_id(run_id_b)
        if not ra or not rb:
            missing = "a" if not ra else "b"
            raise ValueError(f"Run {missing} ({run_id_a if not ra else run_id_b}) not found")
        if ra.benchmark_type != rb.benchmark_type:
            raise ValueError("Cannot compare results of different benchmark types")
        comparison: Dict[str, Any] = {
            "benchmark_type": ra.benchmark_type.value,
            "run_a": {"run_id": ra.run_id, "model_id": ra.model_id, "created_at": ra.created_at},
            "run_b": {"run_id": rb.run_id, "model_id": rb.model_id, "created_at": rb.created_at},
            "metrics": {},
        }
        all_keys = set(ra.metrics.keys()) | set(rb.metrics.keys())
        for key in sorted(all_keys):
            va = ra.metrics.get(key)
            vb = rb.metrics.get(key)
            if isinstance(va, dict) and isinstance(vb, dict):
                diff = {}
                for k in set(va.keys()) | set(vb.keys()):
                    av = va.get(k, 0)
                    bv = vb.get(k, 0)
                    if isinstance(av, (int, float)) and isinstance(bv, (int, float)):
                        diff[k] = {"a": av, "b": bv, "delta": round(bv - av, 4)}
                comparison["metrics"][key] = diff
            elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                comparison["metrics"][key] = {"a": va, "b": vb, "delta": round(vb - va, 4)}
            else:
                comparison["metrics"][key] = {"a": va, "b": vb}
        return comparison
