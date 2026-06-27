import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from PIL import Image

from benchmark.config import MMEConfig, MMESubset, BenchmarkResult, BenchmarkType

logger = logging.getLogger(__name__)


@dataclass
class MMESubsetResult:
    subset: MMESubset
    correct: int
    total: int
    accuracy: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "subset": self.subset.value,
            "correct": self.correct,
            "total": self.total,
            "accuracy": round(self.accuracy * 100, 2),
            "score": self.correct,
        }


def _extract_yes_no(text: str) -> Optional[str]:
    text = text.strip().lower()
    if text.startswith("yes"):
        return "yes"
    if text.startswith("no"):
        return "no"
    return None


class MMERunner:
    def __init__(self, config: Optional[MMEConfig] = None) -> None:
        self.config = config or MMEConfig()

    def run(self, pipeline: Any, config: Optional[MMEConfig] = None) -> BenchmarkResult:
        cfg = config or self.config
        mme_dir = cfg.mme_dir
        if not mme_dir:
            raise ValueError("MME requires mme_dir in config")
        logger.info("Running MME benchmark (subsets: %s)...", [s.value for s in cfg.subsets])
        subset_results: Dict[str, MMESubsetResult] = {}
        total_samples = 0
        total_errors = 0
        for subset in cfg.subsets:
            subset_dir = os.path.join(mme_dir, subset.value)
            ann_file = os.path.join(subset_dir, f"{subset.value}.txt")
            if not os.path.exists(ann_file):
                logger.warning("MME annotation not found: %s", ann_file)
                continue
            correct = 0
            total = 0
            with open(ann_file, "r") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) < 3:
                        continue
                    img_name, question, answer = parts[0], parts[1], parts[2]
                    img_path = os.path.join(subset_dir, img_name)
                    if not os.path.exists(img_path):
                        total_errors += 1
                        continue
                    image = Image.open(img_path).convert("RGB")
                    output = pipeline.generate(image, question, max_new_tokens=cfg.max_new_tokens)
                    pred = _extract_yes_no(output)
                    if pred is None:
                        total_errors += 1
                        continue
                    total += 1
                    if pred == answer.strip().lower():
                        correct += 1
            accuracy = correct / total if total > 0 else 0.0
            subset_result = MMESubsetResult(
                subset=subset, correct=correct, total=total, accuracy=accuracy
            )
            subset_results[subset.value] = subset_result
            total_samples += total
            logger.info("MME %s — %d/%d (%.2f%%)", subset.value, correct, total, accuracy * 100)
        metrics: Dict[str, Any] = {}
        total_score = 0
        for s, r in subset_results.items():
            metrics[s] = r.to_dict()
            total_score += r.correct
        metrics["total_score"] = total_score
        metrics["total_samples"] = total_samples
        return BenchmarkResult(
            run_id=cfg.run_id,
            benchmark_type=BenchmarkType.MME,
            model_id=cfg.model_id,
            metrics=metrics,
            config=cfg,
            samples=total_samples,
            errors=total_errors,
        )

    def run_subset(self, pipeline: Any, subset: MMESubset, mme_dir: str,
                   max_new_tokens: int = 5) -> MMESubsetResult:
        subset_dir = os.path.join(mme_dir, subset.value)
        ann_file = os.path.join(subset_dir, f"{subset.value}.txt")
        if not os.path.exists(ann_file):
            raise FileNotFoundError(f"MME annotations not found: {ann_file}")
        correct = 0
        total = 0
        with open(ann_file, "r") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                img_name, question, answer = parts[0], parts[1], parts[2]
                img_path = os.path.join(subset_dir, img_name)
                if not os.path.exists(img_path):
                    continue
                image = Image.open(img_path).convert("RGB")
                output = pipeline.generate(image, question, max_new_tokens=max_new_tokens)
                pred = _extract_yes_no(output)
                if pred is None:
                    continue
                total += 1
                if pred == answer.strip().lower():
                    correct += 1
        accuracy = correct / total if total > 0 else 0.0
        return MMESubsetResult(subset=subset, correct=correct, total=total, accuracy=accuracy)
