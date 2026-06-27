from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Union

from sdk.client import LMDDClient
from sdk.exceptions import LMDDBenchmarkError
from sdk.types import (
    BenchmarkComparison,
    BenchmarkConfig,
    BenchmarkResult,
    BenchmarkType,
    JobStatus,
    PaginatedResponse,
)
from sdk.utils import to_json_dict

logger = logging.getLogger(__name__)


class BenchmarksAPI:
    def __init__(self, client: LMDDClient) -> None:
        self._client = client

    def run(
        self,
        model: str,
        benchmark_type: Union[BenchmarkType, str] = BenchmarkType.POPE,
        dataset: str = "",
        max_samples: Optional[int] = None,
        batch_size: int = 1,
        max_new_tokens: int = 128,
        pope_splits: Optional[Sequence[str]] = None,
        chair_sample_size: int = 500,
        mme_subsets: Optional[Sequence[str]] = None,
        custom_questions_path: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> BenchmarkResult:
        config = BenchmarkConfig(
            type=BenchmarkType(benchmark_type) if isinstance(benchmark_type, str) else benchmark_type,
            model=model,
            dataset=dataset,
            max_samples=max_samples,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
            pope_splits=list(pope_splits) if pope_splits else ["random", "popular", "adversarial"],
            chair_sample_size=chair_sample_size,
            mme_subsets=list(mme_subsets) if mme_subsets else ["existence", "count", "position", "color"],
            custom_questions_path=custom_questions_path,
            metadata=metadata or {},
        )
        logger.info("Starting benchmark: model=%s type=%s dataset=%s max_samples=%s",
                     model, config.type.value, dataset or "(default)", max_samples or "(all)")
        response = self._client._post("/benchmarks", json_data=_config_to_dict(config))
        data = response.data
        if not isinstance(data, dict):
            raise LMDDBenchmarkError("Invalid benchmark start response", benchmark_type=config.type.value)
        return _dict_to_benchmark_result(data)

    def list(
        self,
        model: Optional[str] = None,
        benchmark_type: Optional[Union[BenchmarkType, str]] = None,
        status: Optional[Union[JobStatus, str]] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> PaginatedResponse[BenchmarkResult]:
        params: Dict[str, Any] = {"page": page, "page_size": page_size}
        if model is not None:
            params["model"] = model
        if benchmark_type is not None:
            params["type"] = benchmark_type.value if isinstance(benchmark_type, BenchmarkType) else benchmark_type
        if status is not None:
            params["status"] = status.value if isinstance(status, JobStatus) else status
        response = self._client._get("/benchmarks", params=params)
        data = response.data
        if not isinstance(data, dict):
            return PaginatedResponse(items=[], total=0, page=page, page_size=page_size, pages=0)
        items = [_dict_to_benchmark_result(r) for r in (data.get("items") or data.get("results") or []) if isinstance(r, dict)]
        total = int(data.get("total", len(items)))
        pages = max(1, (total + page_size - 1) // page_size)
        return PaginatedResponse(items=items, total=total, page=page, page_size=page_size, pages=pages)

    def get(self, benchmark_id: str) -> BenchmarkResult:
        response = self._client._get(f"/benchmarks/{benchmark_id}")
        data = response.data
        if not isinstance(data, dict):
            raise LMDDBenchmarkError("Invalid benchmark result response")
        return _dict_to_benchmark_result(data)

    def compare(
        self,
        baseline_id: str,
        comparison_id: str,
    ) -> BenchmarkComparison:
        response = self._client._get("/benchmarks/compare", params={
            "baseline_id": baseline_id,
            "comparison_id": comparison_id,
        })
        data = response.data
        if not isinstance(data, dict):
            raise LMDDBenchmarkError("Invalid comparison response")
        baseline_data = data.get("baseline") or {}
        comparison_data = data.get("comparison") or {}
        metrics_before = dict(baseline_data.get("metrics") or {})
        metrics_after = dict(comparison_data.get("metrics") or {})
        deltas: Dict[str, float] = {}
        improved: List[str] = []
        regressed: List[str] = []
        all_keys = set(metrics_before.keys()) | set(metrics_after.keys())
        for key in sorted(all_keys):
            if key in metrics_before and key in metrics_after:
                before_val = _safe_float(metrics_before[key])
                after_val = _safe_float(metrics_after[key])
                if before_val is not None and after_val is not None:
                    delta = after_val - before_val
                    deltas[key] = round(delta, 6)
                    if delta > 0:
                        improved.append(key)
                    elif delta < 0:
                        regressed.append(key)
        return BenchmarkComparison(
            baseline_id=baseline_id,
            comparison_id=comparison_id,
            baseline_model=str(baseline_data.get("model", "")),
            comparison_model=str(comparison_data.get("model", "")),
            metrics_before=metrics_before,
            metrics_after=metrics_after,
            deltas=deltas,
            improved=improved,
            regressed=regressed,
        )

    def export(
        self,
        benchmark_id: str,
        format: str = "json",
    ) -> str:
        response = self._client._get(f"/benchmarks/{benchmark_id}/export", params={"format": format})
        return response.text

    def cancel(self, benchmark_id: str) -> bool:
        response = self._client._post(f"/benchmarks/{benchmark_id}/cancel")
        return response.status_code == 200

    def results_by_model(self, model: str, limit: int = 10) -> List[BenchmarkResult]:
        response = self._client._get("/benchmarks", params={"model": model, "page_size": limit})
        data = response.data
        if not isinstance(data, dict):
            return []
        items = data.get("items") or data.get("results") or []
        if isinstance(items, list):
            return [_dict_to_benchmark_result(r) for r in items if isinstance(r, dict)]
        return []

    def latest_for_model(self, model: str) -> Optional[BenchmarkResult]:
        results = self.results_by_model(model, limit=1)
        return results[0] if results else None

    def export_comparison_report(
        self,
        baseline_id: str,
        comparison_id: str,
        format: str = "markdown",
    ) -> str:
        comparison = self.compare(baseline_id, comparison_id)
        if format == "json":
            return json.dumps({
                "baseline_id": comparison.baseline_id,
                "comparison_id": comparison.comparison_id,
                "baseline_model": comparison.baseline_model,
                "comparison_model": comparison.comparison_model,
                "metrics_before": comparison.metrics_before,
                "metrics_after": comparison.metrics_after,
                "deltas": comparison.deltas,
                "improved": comparison.improved,
                "regressed": comparison.regressed,
            }, indent=2, default=str)
        if format == "csv":
            lines = ["metric,before,after,delta"]
            all_metrics = set(comparison.metrics_before.keys()) | set(comparison.metrics_after.keys())
            for metric in sorted(all_metrics):
                before = comparison.metrics_before.get(metric, "")
                after = comparison.metrics_after.get(metric, "")
                delta = comparison.deltas.get(metric, "")
                lines.append(f"{metric},{before},{after},{delta}")
            return "\n".join(lines)
        lines: List[str] = []
        lines.append(f"# Benchmark Comparison: {comparison.baseline_model} vs {comparison.comparison_model}")
        lines.append("")
        lines.append(f"- Baseline ID: `{comparison.baseline_id}`")
        lines.append(f"- Comparison ID: `{comparison.comparison_id}`")
        lines.append("")
        lines.append("## Metrics Comparison")
        lines.append("")
        lines.append("| Metric | Before | After | Delta |")
        lines.append("|--------|--------|-------|-------|")
        all_metrics = set(comparison.metrics_before.keys()) | set(comparison.metrics_after.keys())
        for metric in sorted(all_metrics):
            before = comparison.metrics_before.get(metric, "-")
            after = comparison.metrics_after.get(metric, "-")
            delta = comparison.deltas.get(metric, "-")
            if isinstance(delta, float):
                delta_str = f"{delta:+.4f}"
            else:
                delta_str = str(delta)
            lines.append(f"| {metric} | {before} | {after} | {delta_str} |")
        lines.append("")
        if comparison.improved:
            lines.append(f"**Improved metrics ({len(comparison.improved)})**: {', '.join(comparison.improved)}")
        if comparison.regressed:
            lines.append(f"**Regressed metrics ({len(comparison.regressed)})**: {', '.join(comparison.regressed)}")
        if not comparison.improved and not comparison.regressed:
            lines.append("*No significant metric changes detected*")
        return "\n".join(lines)


def _config_to_dict(config: BenchmarkConfig) -> Dict[str, Any]:
    return {
        "type": config.type.value,
        "model": config.model,
        "dataset": config.dataset,
        "max_samples": config.max_samples,
        "batch_size": config.batch_size,
        "max_new_tokens": config.max_new_tokens,
        "pope_splits": list(config.pope_splits),
        "chair_sample_size": config.chair_sample_size,
        "mme_subsets": list(config.mme_subsets),
        "custom_questions_path": config.custom_questions_path,
        "metadata": config.metadata,
    }


def _dict_to_benchmark_result(data: Dict[str, Any]) -> BenchmarkResult:
    completed_at = data.get("completed_at")
    if isinstance(completed_at, str):
        try:
            completed_at = datetime.fromisoformat(completed_at.replace("Z", "+00:00"))
        except ValueError:
            completed_at = None
    return BenchmarkResult(
        id=str(data.get("id", "")),
        model=str(data.get("model", "")),
        type=BenchmarkType(data.get("type", "pope")),
        status=JobStatus(data.get("status", "pending")),
        created_at=_parse_iso(data.get("created_at")),
        completed_at=completed_at,
        metrics=dict(data.get("metrics") or {}),
        raw_data_path=data.get("raw_data_path"),
        error_message=data.get("error_message"),
        metadata=dict(data.get("metadata") or {}),
    )


def _parse_iso(value: Any) -> datetime:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            pass
    return datetime.utcnow()


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (ValueError, TypeError):
        return None
