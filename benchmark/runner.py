import json
import logging
import os
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from benchmark.config import (
    POPEConfig, CHAIRConfig, MMEConfig, CustomBenchmarkConfig,
    BenchmarkConfig, BenchmarkResult, BenchmarkType,
)
from benchmark.pope import POPERunner
from benchmark.chair import CHAIRRunner
from benchmark.mme import MMERunner
from benchmark.custom import CustomBenchmarkRunner
from benchmark.results import ResultsManager

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkRun:
    config: BenchmarkConfig
    status: str = "pending"
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    result: Optional[BenchmarkResult] = None
    error: Optional[str] = None
    progress: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.config.run_id,
            "benchmark_type": self.config.benchmark_type.value,
            "model_id": self.config.model_id,
            "status": self.status,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "progress": self.progress,
            "error": self.error,
            "result": self.result.to_dict() if self.result else None,
        }


class BenchmarkRunner:
    def __init__(self, results_manager: Optional[ResultsManager] = None) -> None:
        self.results_manager = results_manager or ResultsManager()
        self.runs: Dict[str, BenchmarkRun] = {}
        self._pope_runner = POPERunner()
        self._chair_runner = CHAIRRunner()
        self._mme_runner = MMERunner()
        self._custom_runner = CustomBenchmarkRunner()

    def list_benchmarks(self) -> Dict[str, str]:
        return {
            BenchmarkType.POPE.value: "Object probing benchmark (random/popular/adversarial)",
            BenchmarkType.CHAIR.value: "Caption hallucination benchmark (CHAIR-I/S)",
            BenchmarkType.MME.value: "Multimodal perception benchmark (existence/count/position/color)",
            BenchmarkType.CUSTOM.value: "Custom benchmark from user-uploaded dataset",
        }

    def run(self, pipeline: Any, config: BenchmarkConfig) -> BenchmarkRun:
        btype = config.benchmark_type if isinstance(config.benchmark_type, BenchmarkType) else BenchmarkType(config.benchmark_type)
        run = BenchmarkRun(config=config)
        run.status = "running"
        run.started_at = datetime.now(timezone.utc).isoformat()
        self.runs[config.run_id] = run
        try:
            if btype == BenchmarkType.POPE:
                pope_cfg = config if isinstance(config, POPEConfig) else POPEConfig(**{k: v for k, v in config.__dict__.items() if k in POPEConfig.__dataclass_fields__})
                run.result = self._pope_runner.run(pipeline, pope_cfg)
            elif btype == BenchmarkType.CHAIR:
                chair_cfg = config if isinstance(config, CHAIRConfig) else CHAIRConfig(**{k: v for k, v in config.__dict__.items() if k in CHAIRConfig.__dataclass_fields__})
                run.result = self._chair_runner.run(pipeline, chair_cfg)
            elif btype == BenchmarkType.MME:
                mme_cfg = config if isinstance(config, MMEConfig) else MMEConfig(**{k: v for k, v in config.__dict__.items() if k in MMEConfig.__dataclass_fields__})
                run.result = self._mme_runner.run(pipeline, mme_cfg)
            elif btype == BenchmarkType.CUSTOM:
                custom_cfg = config if isinstance(config, CustomBenchmarkConfig) else CustomBenchmarkConfig(**{k: v for k, v in config.__dict__.items() if k in CustomBenchmarkConfig.__dataclass_fields__})
                run.result = self._custom_runner.run(pipeline, custom_cfg)
            else:
                raise ValueError(f"Unknown benchmark type: {btype}")
            run.status = "completed"
            run.progress = 1.0
            if run.result:
                self.results_manager.add_result(run.result)
        except Exception as e:
            run.status = "failed"
            run.error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            logger.error("Benchmark %s failed: %s", config.run_id, e, exc_info=True)
        run.completed_at = datetime.now(timezone.utc).isoformat()
        return run

    def run_multiple(self, pipeline: Any, configs: List[BenchmarkConfig],
                     sequential: bool = True) -> List[BenchmarkRun]:
        results: List[BenchmarkRun] = []
        for cfg in configs:
            run = self.run(pipeline, cfg)
            results.append(run)
        return results

    def get_run(self, run_id: str) -> Optional[BenchmarkRun]:
        return self.runs.get(run_id)

    def get_all_runs(self) -> List[BenchmarkRun]:
        return list(self.runs.values())

    def get_runs_by_status(self, status: str) -> List[BenchmarkRun]:
        return [r for r in self.runs.values() if r.status == status]

    def run_pope(self, pipeline: Any, config: POPEConfig) -> BenchmarkRun:
        return self.run(pipeline, config)

    def run_chair(self, pipeline: Any, config: CHAIRConfig) -> BenchmarkRun:
        return self.run(pipeline, config)

    def run_mme(self, pipeline: Any, config: MMEConfig) -> BenchmarkRun:
        return self.run(pipeline, config)

    def run_custom(self, pipeline: Any, config: CustomBenchmarkConfig) -> BenchmarkRun:
        return self.run(pipeline, config)

    def run_all_standard(self, pipeline: Any,
                         pope_config: Optional[POPEConfig] = None,
                         chair_config: Optional[CHAIRConfig] = None,
                         mme_config: Optional[MMEConfig] = None) -> Dict[str, BenchmarkRun]:
        results: Dict[str, BenchmarkRun] = {}
        configs = []
        if pope_config:
            configs.append(("pope", pope_config))
        if chair_config:
            configs.append(("chair", chair_config))
        if mme_config:
            configs.append(("mme", mme_config))
        for name, cfg in configs:
            logger.info("Starting %s benchmark...", name)
            run = self.run(pipeline, cfg)
            results[name] = run
            logger.info("Completed %s benchmark: %s", name, run.status)
        return results

    def run_sequentially(self, pipeline: Any, configs: List[BenchmarkConfig]) -> Dict[str, BenchmarkRun]:
        results: Dict[str, BenchmarkRun] = {}
        for cfg in configs:
            run = self.run(pipeline, cfg)
            results[cfg.benchmark_type.value] = run
        return results

    def summary(self) -> Dict[str, Any]:
        summary: Dict[str, Any] = {"total_runs": len(self.runs), "by_status": {}, "by_type": {}}
        for run in self.runs.values():
            summary["by_status"][run.status] = summary["by_status"].get(run.status, 0) + 1
            btype = run.config.benchmark_type.value
            summary["by_type"][btype] = summary["by_type"].get(btype, 0) + 1
        return summary
