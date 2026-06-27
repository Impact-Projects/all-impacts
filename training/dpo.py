from __future__ import annotations
import copy
import gc
import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoProcessor, PreTrainedModel

from .checkpoint import CheckpointManager
from .config import DPOConfig, TrainingConfig
from .data import collate_dpo_batch, create_dataloaders
from .eval import Evaluator
from .lora import LoRAManager
from .metrics import MetricsTracker
from .preference import compute_rvg, add_gaussian_noise
from .schedulers import get_scheduler, get_num_warmup_steps

logger = logging.getLogger(__name__)


def dpo_loss(chosen_logps: torch.Tensor, rejected_logps: torch.Tensor, beta: float = 0.1) -> torch.Tensor:
    return -torch.log(torch.sigmoid(beta * (chosen_logps - rejected_logps)))


def cvp_loss(chosen_logps: torch.Tensor, rejected_logps: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    return torch.relu(margin - (chosen_logps - rejected_logps))


def total_loss(
    chosen_logps: torch.Tensor,
    rejected_logps: torch.Tensor,
    beta: float = 0.1,
    lambda_cvp: float = 0.1,
    margin: float = 0.5,
    kl_loss_weight: float = 0.0,
    kl_div: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    dpo = dpo_loss(chosen_logps, rejected_logps, beta)
    cvp = cvp_loss(chosen_logps, rejected_logps, margin)
    loss = dpo + lambda_cvp * cvp
    if kl_loss_weight > 0.0 and kl_div is not None:
        loss = loss + kl_loss_weight * kl_div
    return loss


def _get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    pixel_values: torch.Tensor,
    response_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    full_ids = torch.cat([input_ids, response_ids], dim=-1)
    prompt_len = input_ids.shape[-1]
    outputs = model(full_ids, pixel_values=pixel_values, attention_mask=attention_mask)
    logits = outputs.logits
    shift_logits = logits[:, prompt_len - 1:-1, :].contiguous()
    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_token = torch.gather(log_probs, -1, response_ids.unsqueeze(-1)).squeeze(-1)
    return per_token


def _get_sum_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    pixel_values: torch.Tensor,
    response_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return _get_response_log_probs(model, input_ids, pixel_values, response_ids, attention_mask).sum(dim=-1)


def _compute_kl_divergence(
    model_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    model_log_probs = F.log_softmax(model_logits, dim=-1)
    ref_probs = F.softmax(ref_logits, dim=-1)
    kl = (ref_probs * (model_log_probs - ref_probs.log())).sum(dim=-1)
    if mask is not None:
        kl = kl * mask.float()
        return kl.sum() / mask.sum().clamp(min=1)
    return kl.mean()


class DPOTrainer:
    def __init__(
        self,
        model: PreTrainedModel,
        ref_model: PreTrainedModel,
        processor: AutoProcessor,
        config: TrainingConfig,
        dpo_config: Optional[DPOConfig] = None,
    ) -> None:
        self.model = model
        self.ref_model = ref_model
        self.processor = processor
        self.config = config
        self.dpo_config = dpo_config or config.dpo
        self.device = torch.device("cuda" if torch.cuda.is_available() and config.device != "cpu" else "cpu")
        self.metrics = MetricsTracker(window_size=100)
        self.checkpoint_manager = CheckpointManager(config.checkpoint)
        self.evaluator = Evaluator(model, processor, config.eval)
        self.global_step: int = 0
        self.epoch: int = 0

    def _get_ref_log_probs(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        chosen_ids: torch.Tensor,
        rejected_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ref_chosen_logps_list: List[torch.Tensor] = []
        ref_rejected_logps_list: List[torch.Tensor] = []

        for i in range(input_ids.shape[0]):
            inp_i = input_ids[i:i + 1].to(self.ref_model.device)
            pv_i = pixel_values[i:i + 1].to(self.ref_model.device)
            ch_i = chosen_ids[i:i + 1].to(self.ref_model.device)
            rj_i = rejected_ids[i:i + 1].to(self.ref_model.device)

            with torch.no_grad():
                clp = _get_sum_log_probs(self.ref_model, inp_i, pv_i, ch_i)
                rlp = _get_sum_log_probs(self.ref_model, inp_i, pv_i, rj_i)
            ref_chosen_logps_list.append(clp.cpu())
            ref_rejected_logps_list.append(rlp.cpu())

        ref_chosen_logps = torch.cat(ref_chosen_logps_list).to(self.device)
        ref_rejected_logps = torch.cat(ref_rejected_logps_list).to(self.device)
        return ref_chosen_logps, ref_rejected_logps

    def _compute_batch_loss(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        input_ids = batch["input_ids"].to(self.device)
        pixel_values = batch["pixel_values"].to(self.device)
        chosen_ids = batch["chosen_ids"].to(self.device)
        rejected_ids = batch["rejected_ids"].to(self.device)

        chosen_logps_theta = _get_sum_log_probs(self.model, input_ids, pixel_values, chosen_ids)
        rejected_logps_theta = _get_sum_log_probs(self.model, input_ids, pixel_values, rejected_ids)

        ref_chosen_logps, ref_rejected_logps = self._get_ref_log_probs(
            input_ids, pixel_values, chosen_ids, rejected_ids
        )

        dpo_chosen = chosen_logps_theta - ref_chosen_logps
        dpo_rejected = rejected_logps_theta - ref_rejected_logps

        loss = total_loss(
            dpo_chosen.mean(),
            dpo_rejected.mean(),
            beta=self.dpo_config.beta,
            lambda_cvp=self.dpo_config.lambda_cvp,
            margin=self.dpo_config.margin,
            kl_loss_weight=self.config.kl_loss_weight,
        )

        with torch.no_grad():
            reward_accuracy = MetricsTracker.compute_reward_accuracy(dpo_chosen, dpo_rejected)
            reward_margin = MetricsTracker.compute_reward_margin(dpo_chosen, dpo_rejected)
            dpo_val = dpo_loss(dpo_chosen.mean(), dpo_rejected.mean(), self.dpo_config.beta).item()
            cvp_val = cvp_loss(dpo_chosen.mean(), dpo_rejected.mean(), self.dpo_config.margin).item()

        debug_info = {
            "dpo_loss": dpo_val,
            "cvp_loss": cvp_val,
            "reward_accuracy": reward_accuracy,
            "reward_margin": reward_margin,
            "chosen_logps": chosen_logps_theta.mean().item(),
            "rejected_logps": rejected_logps_theta.mean().item(),
            "ref_chosen_logps": ref_chosen_logps.mean().item(),
            "ref_rejected_logps": ref_rejected_logps.mean().item(),
        }

        return loss, debug_info

    def _compute_batch_loss_on_policy(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        input_ids = batch["input_ids"].to(self.device)
        pixel_values = batch["pixel_values"].to(self.device)
        chosen_ids = batch["chosen_ids"].to(self.device)
        rejected_ids = batch["rejected_ids"].to(self.device)
        noisy_pixel_values = batch.get("noisy_pixel_values", pixel_values)

        chosen_logps_theta = _get_sum_log_probs(self.model, input_ids, pixel_values, chosen_ids)
        chosen_logps_noisy = _get_sum_log_probs(self.model, input_ids, noisy_pixel_values.to(self.device), chosen_ids)
        rejected_logps_theta = _get_sum_log_probs(self.model, input_ids, pixel_values, rejected_ids)

        ref_chosen_logps, ref_rejected_logps = self._get_ref_log_probs(
            input_ids, pixel_values, chosen_ids, rejected_ids
        )

        dpo_chosen = chosen_logps_theta - ref_chosen_logps
        dpo_rejected = rejected_logps_theta - ref_rejected_logps

        loss = total_loss(
            dpo_chosen.mean(),
            dpo_rejected.mean(),
            beta=self.dpo_config.beta,
            lambda_cvp=self.dpo_config.lambda_cvp,
            margin=self.dpo_config.margin,
        )

        noise_regularization = F.mse_loss(chosen_logps_theta, chosen_logps_noisy)
        loss = loss + 0.01 * noise_regularization

        with torch.no_grad():
            reward_accuracy = MetricsTracker.compute_reward_accuracy(dpo_chosen, dpo_rejected)

        debug_info = {
            "dpo_loss": dpo_loss(dpo_chosen.mean(), dpo_rejected.mean(), self.dpo_config.beta).item(),
            "cvp_loss": cvp_loss(dpo_chosen.mean(), dpo_rejected.mean(), self.dpo_config.margin).item(),
            "reward_accuracy": reward_accuracy,
            "noise_reg": noise_regularization.item(),
        }

        return loss, debug_info

    def train_epoch(
        self,
        train_loader: DataLoader,
        optimizer: AdamW,
        scheduler: Any,
        val_loader: Optional[DataLoader] = None,
        num_epochs: int = 1,
        on_policy: bool = False,
    ) -> MetricsTracker:
        self.model.train()
        grad_accum_steps = self.dpo_config.gradient_accumulation_steps
        max_grad_norm = self.dpo_config.max_grad_norm
        log_every = self.config.log_every_n_steps
        save_steps = self.config.checkpoint.save_steps
        loss_fn = self._compute_batch_loss_on_policy if on_policy else self._compute_batch_loss

        for epoch in range(num_epochs):
            self.epoch = epoch
            epoch_loss: float = 0.0
            batch_count: int = 0

            for batch_idx, batch in enumerate(train_loader):
                loss, debug_info = loss_fn(batch)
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

                    self.metrics.record_loss(self.global_step, loss.item() * grad_accum_steps)

                    if self.global_step % log_every == 0:
                        summary = self.metrics.loss_summary()
                        logger.info(
                            "DPO | Epoch %d/%d | Step %d | Loss %.4f | Avg %.4f | "
                            "Acc %.2f%% | Margin %.4f | LR %.2e",
                            epoch + 1, num_epochs, self.global_step,
                            summary["loss"], summary["moving_avg"],
                            debug_info.get("reward_accuracy", 0.0) * 100,
                            debug_info.get("reward_margin", 0.0),
                            scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else self.dpo_config.learning_rate,
                        )

                    if self.global_step % save_steps == 0:
                        self.checkpoint_manager.save(
                            model=self.model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            step=self.global_step,
                            metrics=self.metrics,
                            stage="dpo",
                            config=self.config,
                        )

                    if val_loader is not None and self.global_step % self.config.eval.eval_frequency == 0:
                        eval_metrics = self.evaluator.evaluate(
                            val_loader, self.global_step, stage="dpo"
                        )
                        self.metrics.record_eval(self.global_step, eval_metrics)
                        self.model.train()

            avg_epoch_loss = epoch_loss / max(1, batch_count)
            logger.info(
                "DPO | Epoch %d/%d complete | Avg Loss %.4f",
                epoch + 1, num_epochs, avg_epoch_loss,
            )

        return self.metrics

    def train(
        self,
        pairs: List[Dict[str, Any]],
        val_pairs: Optional[List[Dict[str, Any]]] = None,
        num_epochs: Optional[int] = None,
    ) -> MetricsTracker:
        effective_epochs = num_epochs or self.dpo_config.num_epochs
        train_loader, val_loader = create_dataloaders(
            pairs, self.processor, self.config.dataset,
            for_sft=False, batch_size=self.dpo_config.batch_size,
        )

        if val_pairs is not None:
            _, val_loader = create_dataloaders(
                val_pairs, self.processor, self.config.dataset,
                for_sft=False, batch_size=self.dpo_config.batch_size,
            )

        optimizer = AdamW(
            self.model.parameters(),
            lr=self.dpo_config.learning_rate,
            weight_decay=self.dpo_config.weight_decay,
        )
        total_steps = len(train_loader) * effective_epochs // self.dpo_config.gradient_accumulation_steps
        num_warmup = get_num_warmup_steps(total_steps, self.dpo_config.warmup_ratio)
        scheduler = get_scheduler(
            optimizer,
            scheduler_type=self.dpo_config.lr_scheduler_type,
            num_warmup_steps=num_warmup,
            num_training_steps=total_steps,
        )

        self.metrics = self.train_epoch(
            train_loader, optimizer, scheduler,
            val_loader=val_loader,
            num_epochs=effective_epochs,
        )

        self.checkpoint_manager.save(
            model=self.model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=self.global_step,
            metrics=self.metrics,
            stage="dpo_final",
            config=self.config,
        )

        return self.metrics


def update_ref_model(
    model: PreTrainedModel,
    ref_model: PreTrainedModel,
    lora_manager: LoRAManager,
) -> PreTrainedModel:
    ref_model.load_state_dict(model.state_dict(), strict=False)
    ref_model = lora_manager.freeze_all(ref_model)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Reference model updated from current policy")
    return ref_model
