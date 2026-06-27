from __future__ import annotations
import logging
import os
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoProcessor, PreTrainedModel

from .checkpoint import CheckpointManager
from .config import SFTConfig, TrainingConfig, DatasetConfig, CheckpointConfig, EvalConfig
from .data import collate_sft_batch, create_dataloaders, load_rlhf_v_dataset
from .eval import Evaluator
from .lora import LoRAManager
from .metrics import MetricsTracker
from .schedulers import get_scheduler, get_num_warmup_steps

logger = logging.getLogger(__name__)


class SFTTrainer:
    def __init__(
        self,
        model: PreTrainedModel,
        processor: AutoProcessor,
        config: TrainingConfig,
        sft_config: Optional[SFTConfig] = None,
    ) -> None:
        self.model = model
        self.processor = processor
        self.config = config
        self.sft_config = sft_config or config.sft
        self.device = torch.device("cuda" if torch.cuda.is_available() and config.device != "cpu" else "cpu")
        self.metrics = MetricsTracker(window_size=100)
        self.checkpoint_manager = CheckpointManager(config.checkpoint)
        self.evaluator = Evaluator(model, processor, config.eval)
        self.global_step: int = 0
        self.epoch: int = 0

    def _setup_optimizer(self) -> AdamW:
        return AdamW(
            self.model.parameters(),
            lr=self.sft_config.learning_rate,
            weight_decay=self.sft_config.weight_decay,
        )

    def _compute_loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        loss = F.cross_entropy(
            logits.view(-1, logits.shape[-1]),
            labels.view(-1),
            ignore_index=-100,
            label_smoothing=self.sft_config.label_smoothing,
        )
        return loss

    def train_epoch(
        self,
        train_loader: DataLoader,
        optimizer: AdamW,
        scheduler: Any,
        val_loader: Optional[DataLoader] = None,
        num_epochs: int = 1,
    ) -> MetricsTracker:
        self.model.train()
        grad_accum_steps = self.sft_config.gradient_accumulation_steps
        max_grad_norm = self.sft_config.max_grad_norm
        log_every = self.config.log_every_n_steps
        save_steps = self.config.checkpoint.save_steps

        for epoch in range(num_epochs):
            self.epoch = epoch
            epoch_loss: float = 0.0
            batch_count: int = 0

            for batch_idx, batch in enumerate(train_loader):
                input_ids = batch["input_ids"].to(self.device)
                pixel_values = batch["pixel_values"].to(self.device)
                labels = batch["labels"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                outputs = self.model(
                    input_ids,
                    pixel_values=pixel_values,
                    attention_mask=attention_mask,
                )
                logits = outputs.logits

                loss = self._compute_loss(logits, labels)
                loss = loss / grad_accum_steps
                loss.backward()

                epoch_loss += loss.item() * grad_accum_steps
                batch_count += 1

                if (batch_idx + 1) % grad_accum_steps == 0:
                    if max_grad_norm > 0:
                        clip_grad_norm_(self.model.parameters(), max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    self.global_step += 1

                    current_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else self.sft_config.learning_rate
                    self.metrics.record_loss(self.global_step, loss.item() * grad_accum_steps)

                    if self.global_step % log_every == 0:
                        summary = self.metrics.loss_summary()
                        logger.info(
                            "SFT | Epoch %d/%d | Step %d | Loss %.4f | Avg %.4f | LR %.2e | SPS %.1f",
                            epoch + 1, num_epochs, self.global_step,
                            summary["loss"], summary["moving_avg"],
                            current_lr, self.metrics.steps_per_second,
                        )

                    if self.global_step % save_steps == 0:
                        self.checkpoint_manager.save(
                            model=self.model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            step=self.global_step,
                            metrics=self.metrics,
                            stage="sft",
                            config=self.config,
                        )

                    if val_loader is not None and self.global_step % self.config.eval.eval_frequency == 0:
                        eval_metrics = self.evaluator.evaluate(
                            val_loader, self.global_step, stage="sft"
                        )
                        self.metrics.record_eval(self.global_step, eval_metrics)
                        self.model.train()

            avg_epoch_loss = epoch_loss / max(1, batch_count)
            logger.info(
                "SFT | Epoch %d/%d complete | Avg Loss %.4f",
                epoch + 1, num_epochs, avg_epoch_loss,
            )

        return self.metrics

    def train(
        self,
        samples: list[Dict[str, Any]],
        val_samples: Optional[list[Dict[str, Any]]] = None,
    ) -> MetricsTracker:
        train_loader, val_loader = create_dataloaders(
            samples, self.processor, self.config.dataset,
            for_sft=True, batch_size=self.sft_config.batch_size,
        )

        if val_samples is not None:
            _, val_loader = create_dataloaders(
                val_samples, self.processor, self.config.dataset,
                for_sft=True, batch_size=self.sft_config.batch_size,
            )

        optimizer = self._setup_optimizer()
        total_steps = len(train_loader) * self.sft_config.num_epochs // self.sft_config.gradient_accumulation_steps
        num_warmup = get_num_warmup_steps(total_steps, self.sft_config.warmup_ratio)
        scheduler = get_scheduler(
            optimizer,
            scheduler_type=self.sft_config.lr_scheduler_type,
            num_warmup_steps=num_warmup,
            num_training_steps=total_steps,
        )

        self.metrics = self.train_epoch(
            train_loader, optimizer, scheduler,
            val_loader=val_loader,
            num_epochs=self.sft_config.num_epochs,
        )

        self.checkpoint_manager.save(
            model=self.model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=self.global_step,
            metrics=self.metrics,
            stage="sft_final",
            config=self.config,
        )

        return self.metrics
