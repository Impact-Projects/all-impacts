import csv
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from PIL import Image

from benchmark.config import CustomBenchmarkConfig, BenchmarkResult, BenchmarkType

logger = logging.getLogger(__name__)


@dataclass
class CustomBenchmarkResult:
    total: int
    correct: int
    accuracy: float
    per_question: Dict[str, bool]
    errors: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total": self.total,
            "correct": self.correct,
            "accuracy": round(self.accuracy * 100, 2),
            "errors": self.errors,
        }


class CustomBenchmarkRunner:
    def __init__(self, config: Optional[CustomBenchmarkConfig] = None) -> None:
        self.config = config or CustomBenchmarkConfig()

    def run(self, pipeline: Any, config: Optional[CustomBenchmarkConfig] = None) -> BenchmarkResult:
        cfg = config or self.config
        if not cfg.dataset_path:
            raise ValueError("Custom benchmark requires dataset_path in config")
        logger.info("Running custom benchmark: %s", cfg.dataset_path)
        entries = self._load_dataset(cfg.dataset_path, cfg)
        result = self._run_entries(pipeline, entries, cfg)
        return BenchmarkResult(
            run_id=cfg.run_id,
            benchmark_type=BenchmarkType.CUSTOM,
            model_id=cfg.model_id,
            metrics=result.to_dict(),
            config=cfg,
            samples=result.total,
            errors=result.errors,
            metadata={"dataset_path": cfg.dataset_path, "format": cfg.dataset_format},
        )

    def _load_dataset(self, path: str, cfg: CustomBenchmarkConfig) -> List[Dict[str, Any]]:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".json" or cfg.dataset_format == "json":
            return self._load_json(path, cfg)
        elif ext == ".csv" or cfg.dataset_format == "csv":
            return self._load_csv(path, cfg)
        else:
            raise ValueError(f"Unsupported dataset format: {ext}")

    def _load_json(self, path: str, cfg: CustomBenchmarkConfig) -> List[Dict[str, Any]]:
        with open(path, "r") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            key = cfg.metadata.get("data_key", "data")
            if key in data:
                return data[key]
            for v in data.values():
                if isinstance(v, list):
                    return v
            return [data]
        raise ValueError(f"Unexpected JSON structure in {path}")

    def _load_csv(self, path: str, cfg: CustomBenchmarkConfig) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        with open(path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                entries.append(dict(row))
        return entries

    def _run_entries(self, pipeline: Any, entries: List[Dict[str, Any]],
                     cfg: CustomBenchmarkConfig) -> CustomBenchmarkResult:
        question_col = cfg.question_col
        answer_col = cfg.answer_col
        image_col = cfg.image_col
        id_col = cfg.id_col
        correct = 0
        total = 0
        errors = 0
        per_question: Dict[str, bool] = {}
        for entry in entries:
            question = entry.get(question_col, "")
            if not question:
                errors += 1
                continue
            answer = str(entry.get(answer_col, "")).strip().lower()
            qid = str(entry.get(id_col, "")) if id_col else str(total)
            image = None
            if image_col and image_col in entry and entry[image_col]:
                img_path = entry[image_col]
                if os.path.exists(img_path):
                    image = Image.open(img_path).convert("RGB")
            try:
                if image is not None:
                    output = pipeline.generate(image, question, max_new_tokens=cfg.max_new_tokens)
                else:
                    output = pipeline.generate(None, question, max_new_tokens=cfg.max_new_tokens)
            except Exception as e:
                logger.warning("Error processing entry %s: %s", qid, e)
                errors += 1
                per_question[qid] = False
                continue
            pred = output.strip().lower()
            is_correct = self._check_answer(pred, answer, cfg.metric)
            per_question[qid] = is_correct
            total += 1
            if is_correct:
                correct += 1
        accuracy = correct / total if total > 0 else 0.0
        logger.info("Custom benchmark — %d/%d correct (%.2f%%), %d errors",
                    correct, total, accuracy * 100, errors)
        return CustomBenchmarkResult(total=total, correct=correct, accuracy=accuracy,
                                     per_question=per_question, errors=errors)

    def _check_answer(self, prediction: str, answer: str, metric: str) -> bool:
        if metric == "exact":
            return prediction == answer
        if metric == "contains":
            return answer in prediction
        if metric == "yes_no":
            pred_yn = prediction.strip().lower()
            if pred_yn.startswith("yes"):
                return answer.startswith("yes")
            if pred_yn.startswith("no"):
                return answer.startswith("no")
            return prediction == answer
        return prediction == answer

    @staticmethod
    def validate_dataset(path: str) -> Dict[str, Any]:
        ext = os.path.splitext(path)[1].lower()
        if ext == ".json":
            with open(path, "r") as f:
                data = json.load(f)
            if isinstance(data, list):
                return {"valid": True, "entries": len(data), "format": "json"}
            if isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(v, list):
                        return {"valid": True, "entries": len(v), "format": "json", "key": k}
            return {"valid": False, "error": "Unexpected JSON structure"}
        elif ext == ".csv":
            with open(path, "r") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            return {"valid": True, "entries": len(rows), "format": "csv", "columns": list(reader.fieldnames or [])}
        return {"valid": False, "error": f"Unsupported format: {ext}"}
