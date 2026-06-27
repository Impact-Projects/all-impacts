from __future__ import annotations
import math
from typing import Callable, Optional, Union

import torch
from torch.optim.lr_scheduler import LRScheduler, LambdaLR, CosineAnnealingLR, LinearLR, ConstantLR
from torch.optim.optimizer import Optimizer


def _cosine_warmup_schedule(
    current_step: int,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.0,
) -> float:
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay


def _linear_warmup_schedule(
    current_step: int,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.0,
) -> float:
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    return 1.0 - (1.0 - min_lr_ratio) * progress


def _constant_warmup_schedule(
    current_step: int,
    num_warmup_steps: int,
    num_training_steps: int,
    **_kwargs: object,
) -> float:
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    return 1.0


def _cosine_with_restarts_schedule(
    current_step: int,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: int = 2,
    min_lr_ratio: float = 0.0,
) -> float:
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * (num_cycles * progress) % 1.0))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay


SCHEDULER_MAP = {
    "cosine": _cosine_warmup_schedule,
    "linear": _linear_warmup_schedule,
    "constant": _constant_warmup_schedule,
    "cosine_with_restarts": _cosine_with_restarts_schedule,
}


def get_scheduler(
    optimizer: Optimizer,
    scheduler_type: str = "cosine",
    num_warmup_steps: int = 0,
    num_training_steps: int = 1000,
    min_lr_ratio: float = 0.0,
    num_cycles: int = 2,
) -> LRScheduler:
    schedule_fn = SCHEDULER_MAP.get(scheduler_type)
    if schedule_fn is None:
        raise ValueError(
            f"Unknown scheduler type '{scheduler_type}'. "
            f"Available: {list(SCHEDULER_MAP.keys())}"
        )

    def lr_lambda(current_step: int) -> float:
        return schedule_fn(
            current_step=current_step,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            min_lr_ratio=min_lr_ratio,
            num_cycles=num_cycles,
        )

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def get_num_warmup_steps(
    num_training_steps: int,
    warmup_ratio: float = 0.03,
    warmup_steps: Optional[int] = None,
) -> int:
    if warmup_steps is not None:
        return warmup_steps
    return max(1, int(num_training_steps * warmup_ratio))


def get_linear_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    last_epoch: int = -1,
) -> LambdaLR:
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 1.0 - progress)

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def get_cosine_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    last_epoch: int = -1,
) -> LambdaLR:
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * float(num_cycles) * 2.0 * progress)))

    return LambdaLR(optimizer, lr_lambda, last_epoch)


def get_polynomial_decay_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    power: float = 1.0,
    last_epoch: int = -1,
) -> LambdaLR:
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return (1.0 - progress) ** power

    return LambdaLR(optimizer, lr_lambda, last_epoch)


class WarmupCosineSchedule(LRScheduler):
    def __init__(
        self,
        optimizer: Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.0,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        return [
            base_lr * _cosine_warmup_schedule(
                self.last_epoch, self.warmup_steps, self.total_steps, self.min_lr_ratio
            )
            for base_lr in self.base_lrs
        ]
