from __future__ import annotations
import json
import logging
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
from torch.optim.optimizer import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from transformers import PreTrainedModel

from .config import CheckpointConfig, TrainingConfig
from .metrics import MetricsTracker

logger = logging.getLogger(__name__)

CHECKPOINT_PATTERN = re.compile(r"^step_(\d+)(?:_(sft|dpo|sft_final|dpo_final))?(?:_best)?$")
METADATA_FILENAME = "metadata.json"
MODEL_DIRNAME = "model"
OPTIMIZER_FILENAME = "optimizer.pt"
SCHEDULER_FILENAME = "scheduler.pt"
METRICS_FILENAME = "metrics.pt"
CONFIG_FILENAME = "config.json"


class CheckpointManager:
    def __init__(self, config: CheckpointConfig) -> None:
        self.config = config
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _checkpoint_path(self, step: int, stage: str, is_best: bool = False) -> Path:
        suffix = f"step_{step}_{stage}"
        if is_best:
            suffix += "_best"
        return self.checkpoint_dir / suffix

    def save(
        self,
        model: PreTrainedModel,
        optimizer: Optional[Optimizer] = None,
        scheduler: Optional[Any] = None,
        step: int = 0,
        metrics: Optional[MetricsTracker] = None,
        stage: str = "sft",
        config: Optional[TrainingConfig] = None,
        is_best: bool = False,
    ) -> Path:
        ckpt_path = self._checkpoint_path(step, stage, is_best)
        ckpt_path.mkdir(parents=True, exist_ok=True)

        model_path = ckpt_path / MODEL_DIRNAME
        model.save_pretrained(str(model_path))

        if optimizer is not None and self.config.save_optimizer:
            torch.save(optimizer.state_dict(), str(ckpt_path / OPTIMIZER_FILENAME))

        if scheduler is not None and self.config.save_scheduler:
            torch.save(scheduler.state_dict(), str(ckpt_path / SCHEDULER_FILENAME))

        if metrics is not None:
            torch.save(metrics.to_dict(), str(ckpt_path / METRICS_FILENAME))

        metadata: Dict[str, Any] = {
            "step": step,
            "stage": stage,
            "timestamp": datetime.utcnow().isoformat(),
            "is_best": is_best,
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total_params": sum(p.numel() for p in model.parameters()),
        }
        if config is not None:
            metadata["config"] = config.model_dump() if hasattr(config, "model_dump") else str(config)

        metadata_path = ckpt_path / METADATA_FILENAME
        with open(str(metadata_path), "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        logger.info("Checkpoint saved at step %d (stage: %s) to %s", step, stage, ckpt_path)

        if self.config.save_total_limit > 0:
            self._enforce_limit(stage)

        if self.config.keep_checkpoint_every_n_steps is not None:
            self._preserve_periodic(step)

        return ckpt_path

    def load(
        self,
        model: PreTrainedModel,
        optimizer: Optional[Optimizer] = None,
        scheduler: Optional[Any] = None,
        checkpoint_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        load_path: Path
        if checkpoint_path is not None:
            load_path = Path(checkpoint_path)
        else:
            load_path = self._find_latest_checkpoint()
            if load_path is None:
                raise FileNotFoundError(f"No checkpoints found in {self.checkpoint_dir}")

        model_path = load_path / MODEL_DIRNAME
        if model_path.exists():
            from peft import PeftModel
            if isinstance(model, PeftModel):
                model.load_adapter(str(model_path), adapter_name="default")
            else:
                state_dict = torch.load(str(model_path / "pytorch_model.bin"), map_location="cpu")
                model.load_state_dict(state_dict, strict=False)

        opt_path = load_path / OPTIMIZER_FILENAME
        if optimizer is not None and opt_path.exists() and self.config.save_optimizer:
            optimizer.load_state_dict(torch.load(str(opt_path), map_location="cpu"))

        sched_path = load_path / SCHEDULER_FILENAME
        if scheduler is not None and sched_path.exists() and self.config.save_scheduler:
            scheduler.load_state_dict(torch.load(str(sched_path), map_location="cpu"))

        metadata_path = load_path / METADATA_FILENAME
        metadata: Dict[str, Any] = {}
        if metadata_path.exists():
            with open(str(metadata_path), "r") as f:
                metadata = json.load(f)

        logger.info("Checkpoint loaded from %s (step %s)", load_path, metadata.get("step", "?"))
        return metadata

    def _find_latest_checkpoint(self) -> Optional[Path]:
        checkpoints = self.list_checkpoints()
        if not checkpoints:
            return None
        return Path(checkpoints[-1]["path"])

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        checkpoints: List[Dict[str, Any]] = []
        if not self.checkpoint_dir.exists():
            return checkpoints

        for entry in self.checkpoint_dir.iterdir():
            if not entry.is_dir():
                continue
            match = CHECKPOINT_PATTERN.match(entry.name)
            if not match:
                continue
            step = int(match.group(1))
            stage = match.group(2) or "unknown"
            metadata_path = entry / METADATA_FILENAME
            metadata: Dict[str, Any] = {}
            if metadata_path.exists():
                with open(str(metadata_path), "r") as f:
                    metadata = json.load(f)
            is_best = entry.name.endswith("_best")
            checkpoints.append({
                "path": str(entry),
                "name": entry.name,
                "step": step,
                "stage": stage,
                "is_best": is_best,
                "created": metadata.get("timestamp", ""),
                "metadata": metadata,
            })

        checkpoints.sort(key=lambda c: c["step"])
        return checkpoints

    def get_best_checkpoint(self, metric: str = "eval_loss") -> Optional[Dict[str, Any]]:
        checkpoints = self.list_checkpoints()
        best: Optional[Dict[str, Any]] = None
        best_val: Optional[float] = None

        for ckpt in checkpoints:
            meta = ckpt.get("metadata", {})
            metrics_data = meta.get("best_eval_metrics", {})
            val = metrics_data.get(metric)
            if val is None:
                continue
            if best_val is None or val < best_val:
                best_val = val
                best = ckpt

        if best is None:
            for ckpt in checkpoints:
                if ckpt.get("is_best"):
                    return ckpt

        return best

    def _enforce_limit(self, stage: str) -> None:
        all_ckpts = self.list_checkpoints()
        stage_ckpts = [c for c in all_ckpts if c["stage"] == stage and not c["is_best"]]
        stage_ckpts.sort(key=lambda c: c["step"])

        while len(stage_ckpts) > self.config.save_total_limit:
            oldest = stage_ckpts.pop(0)
            self._delete_checkpoint(oldest["path"])
            logger.info("Deleted old checkpoint: %s", oldest["path"])

    def _preserve_periodic(self, current_step: int) -> None:
        keep_every = self.config.keep_checkpoint_every_n_steps
        if keep_every is None:
            return
        if current_step % keep_every != 0:
            all_ckpts = self.list_checkpoints()
            for ckpt in all_ckpts:
                if ckpt["step"] == current_step and not ckpt["name"].endswith("_preserved"):
                    src = Path(ckpt["path"])
                    dst_name = ckpt["name"] + "_preserved"
                    dst = src.parent / dst_name
                    if not dst.exists():
                        shutil.copytree(str(src), str(dst))
                        logger.info("Preserved periodic checkpoint at step %d", current_step)

    def _delete_checkpoint(self, path_str: str) -> None:
        path = Path(path_str)
        if path.exists() and path.is_dir():
            shutil.rmtree(str(path))

    def cleanup(self, keep_last_n: int = 3) -> int:
        all_ckpts = self.list_checkpoints()
        if not all_ckpts:
            return 0
        deleted = 0
        best_paths = {c["path"] for c in all_ckpts if c["is_best"]}
        non_best = [c for c in all_ckpts if not c["is_best"]]
        non_best.sort(key=lambda c: c["step"], reverse=True)
        to_delete = non_best[keep_last_n:]
        for ckpt in to_delete:
            self._delete_checkpoint(ckpt["path"])
            deleted += 1
        if deleted > 0:
            logger.info("Cleaned up %d old checkpoints", deleted)
        return deleted

    def get_checkpoint_path(self, step: int, stage: str) -> Optional[str]:
        for ckpt in self.list_checkpoints():
            if ckpt["step"] == step and ckpt["stage"] == stage:
                return ckpt["path"]
        return None

    @staticmethod
    def load_metadata_from_path(path: str) -> Dict[str, Any]:
        p = Path(path) / METADATA_FILENAME
        if p.exists():
            with open(str(p), "r") as f:
                return json.load(f)
        return {}
