from __future__ import annotations
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch


@dataclass
class LossEntry:
    step: int
    loss: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class EvalResult:
    step: int
    metrics: Dict[str, float]
    timestamp: float = field(default_factory=time.time)


class MetricsTracker:
    def __init__(self, window_size: int = 100) -> None:
        self.window_size = window_size
        self.loss_history: List[LossEntry] = []
        self.eval_history: List[EvalResult] = []
        self._loss_buffer: deque = deque(maxlen=window_size)
        self._step_buffer: deque = deque(maxlen=window_size)
        self._start_time: float = time.time()
        self._step_count: int = 0

    def record_loss(self, step: int, loss: float) -> None:
        entry = LossEntry(step=step, loss=loss)
        self.loss_history.append(entry)
        self._loss_buffer.append(loss)
        self._step_buffer.append(step)
        self._step_count = step

    def record_eval(self, step: int, metrics: Dict[str, float]) -> None:
        self.eval_history.append(EvalResult(step=step, metrics=metrics))

    @property
    def current_loss(self) -> Optional[float]:
        if not self.loss_history:
            return None
        return self.loss_history[-1].loss

    @property
    def moving_average_loss(self) -> Optional[float]:
        if not self._loss_buffer:
            return None
        return sum(self._loss_buffer) / len(self._loss_buffer)

    @property
    def steps_per_second(self) -> float:
        elapsed = time.time() - self._start_time
        if elapsed < 1e-6 or self._step_count < 1:
            return 0.0
        return self._step_count / elapsed

    @property
    def eta_seconds(self, remaining_steps: int) -> float:
        sps = self.steps_per_second
        if sps < 1e-6:
            return 0.0
        return remaining_steps / sps

    @property
    def best_eval_metric(self, metric: str = "eval_loss", mode: str = "min") -> float:
        values = [r.metrics.get(metric, float("inf")) for r in self.eval_history if metric in r.metrics]
        if not values:
            return float("inf")
        return min(values) if mode == "min" else max(values)

    @property
    def best_eval_step(self, metric: str = "eval_loss", mode: str = "min") -> Optional[int]:
        best: Optional[int] = None
        best_val: Optional[float] = None
        for r in self.eval_history:
            val = r.metrics.get(metric)
            if val is None:
                continue
            if best_val is None or (mode == "min" and val < best_val) or (mode == "max" and val > best_val):
                best_val = val
                best = r.step
        return best

    def get_loss_at_step(self, step: int) -> Optional[float]:
        for entry in reversed(self.loss_history):
            if entry.step == step:
                return entry.loss
        return None

    def get_eval_at_step(self, step: int) -> Optional[Dict[str, float]]:
        for result in self.eval_history:
            if result.step == step:
                return result.metrics
        return None

    def latest_eval_metrics(self) -> Dict[str, float]:
        if not self.eval_history:
            return {}
        return self.eval_history[-1].metrics

    def loss_summary(self) -> Dict[str, float]:
        if not self.loss_history:
            return {"loss": 0.0, "moving_avg": 0.0, "steps": 0}
        recent = self.loss_history[-min(10, len(self.loss_history)):]
        avg = sum(e.loss for e in recent) / len(recent)
        return {
            "loss": self.loss_history[-1].loss,
            "moving_avg": self.moving_average_loss or 0.0,
            "avg_recent_10": avg,
            "steps": self._step_count,
        }

    def eval_summary(self) -> Dict[str, float]:
        if not self.eval_history:
            return {}
        latest = self.eval_history[-1].metrics
        summary = dict(latest)
        summary["eval_count"] = len(self.eval_history)
        return summary

    def get_all_losses(self) -> List[Tuple[int, float]]:
        return [(e.step, e.loss) for e in self.loss_history]

    def get_all_eval_metrics(self, metric: str = "eval_loss") -> List[Tuple[int, float]]:
        result: List[Tuple[int, float]] = []
        for e in self.eval_history:
            if metric in e.metrics:
                result.append((e.step, e.metrics[metric]))
        return result

    def reset(self) -> None:
        self.loss_history.clear()
        self.eval_history.clear()
        self._loss_buffer.clear()
        self._step_buffer.clear()
        self._start_time = time.time()
        self._step_count = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "losses": [(e.step, e.loss) for e in self.loss_history],
            "evals": [(e.step, e.metrics) for e in self.eval_history],
            "steps_per_second": self.steps_per_second,
        }

    @staticmethod
    def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> float:
        preds = logits.argmax(dim=-1)
        mask = labels != ignore_index
        if mask.sum() == 0:
            return 0.0
        correct = (preds == labels).float() * mask.float()
        return (correct.sum() / mask.sum()).item()

    @staticmethod
    def compute_perplexity(loss: float) -> float:
        if loss < 0:
            return float("inf")
        return math.exp(loss)

    @staticmethod
    def compute_reward_accuracy(
        chosen_logps: torch.Tensor, rejected_logps: torch.Tensor
    ) -> float:
        if chosen_logps.numel() == 0:
            return 0.0
        correct = (chosen_logps > rejected_logps).float()
        return (correct.sum() / correct.numel()).item()

    @staticmethod
    def compute_reward_margin(chosen_logps: torch.Tensor, rejected_logps: torch.Tensor) -> float:
        if chosen_logps.numel() == 0:
            return 0.0
        return (chosen_logps - rejected_logps).mean().item()
