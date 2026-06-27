import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from PIL import Image

from benchmark.config import POPEConfig, POPESplit, BenchmarkResult, BenchmarkType

logger = logging.getLogger(__name__)


@dataclass
class POPEResult:
    split: POPESplit
    accuracy: float
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    tn: int
    fn: int
    samples: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "split": self.split.value,
            "accuracy": round(self.accuracy * 100, 2),
            "precision": round(self.precision * 100, 2),
            "recall": round(self.recall * 100, 2),
            "f1": round(self.f1 * 100, 2),
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "samples": self.samples,
        }


def _extract_yes_no(text: str) -> Optional[str]:
    text = text.strip().lower()
    if text.startswith("yes"):
        return "yes"
    if text.startswith("no"):
        return "no"
    return None


class POPERunner:
    def __init__(self, config: Optional[POPEConfig] = None) -> None:
        self.config = config or POPEConfig()

    def run(self, pipeline: Any, config: Optional[POPEConfig] = None) -> BenchmarkResult:
        cfg = config or self.config
        coco_img_dir = cfg.coco_img_dir
        pope_ann_dir = cfg.pope_annotation_dir
        if not coco_img_dir or not pope_ann_dir:
            raise ValueError("POPE requires coco_img_dir and pope_annotation_dir in config")
        logger.info("Running POPE benchmark (splits: %s)...", [s.value for s in cfg.splits])
        split_results: Dict[str, Any] = {}
        total_samples = 0
        total_errors = 0
        for split in cfg.splits:
            ann_file = os.path.join(pope_ann_dir, f"coco_pope_{split.value}.json")
            if not os.path.exists(ann_file):
                logger.warning("POPE annotation file not found: %s", ann_file)
                continue
            with open(ann_file, "r") as f:
                entries = json.load(f)
            tp = fp = tn = fn = 0
            for entry in entries:
                img_path = os.path.join(coco_img_dir, entry["image"])
                if not os.path.exists(img_path):
                    total_errors += 1
                    continue
                image = Image.open(img_path).convert("RGB")
                question = entry["text"]
                label = entry["label"].strip().lower()
                output = pipeline.generate(image, question, max_new_tokens=cfg.max_new_tokens)
                pred = _extract_yes_no(output)
                if pred is None:
                    total_errors += 1
                    continue
                if label == "yes":
                    if pred == "yes":
                        tp += 1
                    else:
                        fn += 1
                else:
                    if pred == "no":
                        tn += 1
                    else:
                        fp += 1
            total = tp + tn + fp + fn
            total_samples += total
            accuracy = (tp + tn) / total if total > 0 else 0.0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            result = POPEResult(
                split=split,
                accuracy=accuracy,
                precision=precision,
                recall=recall,
                f1=f1,
                tp=tp,
                fp=fp,
                tn=tn,
                fn=fn,
                samples=total,
            )
            split_results[split.value] = result
            logger.info("POPE %s — F1: %.2f, Acc: %.2f (tp=%d fp=%d tn=%d fn=%d)",
                        split.value, f1 * 100, accuracy * 100, tp, fp, tn, fn)
        metrics: Dict[str, Any] = {}
        for s, r in split_results.items():
            metrics[s] = r.to_dict()
        metrics["total_samples"] = total_samples
        return BenchmarkResult(
            run_id=cfg.run_id,
            benchmark_type=BenchmarkType.POPE,
            model_id=cfg.model_id,
            metrics=metrics,
            config=cfg,
            samples=total_samples,
            errors=total_errors,
        )

    def run_split(self, pipeline: Any, split: POPESplit, coco_img_dir: str,
                  pope_ann_dir: str, max_new_tokens: int = 5) -> POPEResult:
        ann_file = os.path.join(pope_ann_dir, f"coco_pope_{split.value}.json")
        if not os.path.exists(ann_file):
            raise FileNotFoundError(f"POPE annotations not found: {ann_file}")
        with open(ann_file, "r") as f:
            entries = json.load(f)
        tp = fp = tn = fn = 0
        for entry in entries:
            img_path = os.path.join(coco_img_dir, entry["image"])
            if not os.path.exists(img_path):
                continue
            image = Image.open(img_path).convert("RGB")
            question = entry["text"]
            label = entry["label"].strip().lower()
            output = pipeline.generate(image, question, max_new_tokens=max_new_tokens)
            pred = _extract_yes_no(output)
            if pred is None:
                continue
            if label == "yes":
                if pred == "yes":
                    tp += 1
                else:
                    fn += 1
            else:
                if pred == "no":
                    tn += 1
                else:
                    fp += 1
        total = tp + tn + fp + fn
        accuracy = (tp + tn) / total if total > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        return POPEResult(split=split, accuracy=accuracy, precision=precision,
                          recall=recall, f1=f1, tp=tp, fp=fp, tn=tn, fn=fn, samples=total)
