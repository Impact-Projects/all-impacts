from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoProcessor, PreTrainedModel

from .config import EvalConfig
from .metrics import MetricsTracker

logger = logging.getLogger(__name__)


class Evaluator:
    def __init__(
        self,
        model: PreTrainedModel,
        processor: AutoProcessor,
        config: EvalConfig,
    ) -> None:
        self.model = model
        self.processor = processor
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        step: int,
        stage: str = "sft",
    ) -> Dict[str, float]:
        self.model.eval()
        metrics: Dict[str, float] = {}
        total_loss: float = 0.0
        total_batches: int = 0
        total_tokens: int = 0
        correct_tokens: int = 0

        for batch in dataloader:
            input_ids = batch["input_ids"].to(self.device)
            pixel_values = batch["pixel_values"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)

            if stage == "sft":
                labels = batch.get("labels", input_ids.clone()).to(self.device)
                outputs = self.model(input_ids, pixel_values=pixel_values, attention_mask=attention_mask)
                logits = outputs.logits
                loss = F.cross_entropy(
                    logits.view(-1, logits.shape[-1]),
                    labels.view(-1),
                    ignore_index=-100,
                )
                total_loss += loss.item()

                preds = logits.argmax(dim=-1)
                mask = labels != -100
                if mask.sum() > 0:
                    correct_tokens += ((preds == labels) * mask).sum().item()
                    total_tokens += mask.sum().item()

            elif stage == "dpo":
                chosen_ids = batch.get("chosen_ids")
                rejected_ids = batch.get("rejected_ids")
                if chosen_ids is not None and rejected_ids is not None:
                    chosen_ids = chosen_ids.to(self.device)
                    rejected_ids = rejected_ids.to(self.device)

                    chosen_logps = self._compute_sum_log_probs(input_ids, pixel_values, chosen_ids)
                    rejected_logps = self._compute_sum_log_probs(input_ids, pixel_values, rejected_ids)

                    dpo_val = -torch.log(torch.sigmoid(0.1 * (chosen_logps - rejected_logps)))
                    cvp_val = torch.relu(0.5 - (chosen_logps - rejected_logps))
                    loss = dpo_val + 0.1 * cvp_val
                    total_loss += loss.mean().item()

                    acc = (chosen_logps > rejected_logps).float().mean().item()
                    metrics["reward_accuracy"] = metrics.get("reward_accuracy", 0.0) + acc

            total_batches += 1

        avg_loss = total_loss / max(1, total_batches)
        metrics["eval_loss"] = avg_loss
        metrics["perplexity"] = MetricsTracker.compute_perplexity(avg_loss)

        if stage == "sft" and total_tokens > 0:
            metrics["eval_accuracy"] = correct_tokens / total_tokens

        if "reward_accuracy" in metrics:
            metrics["reward_accuracy"] /= total_batches

        generation_metrics = self._generate_samples(step, stage)
        metrics.update(generation_metrics)

        self._log_eval_results(step, stage, metrics)
        return metrics

    def _compute_sum_log_probs(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor,
        response_ids: torch.Tensor,
    ) -> torch.Tensor:
        full_ids = torch.cat([input_ids, response_ids], dim=-1)
        prompt_len = input_ids.shape[-1]
        outputs = self.model(full_ids, pixel_values=pixel_values)
        logits = outputs.logits
        shift_logits = logits[:, prompt_len - 1:-1, :].contiguous()
        log_probs = F.log_softmax(shift_logits, dim=-1)
        per_token = torch.gather(log_probs, -1, response_ids.unsqueeze(-1)).squeeze(-1)
        return per_token.sum(dim=-1)

    def _generate_samples(
        self,
        step: int,
        stage: str,
    ) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        return metrics

    @torch.no_grad()
    def generate_for_eval(
        self,
        prompts: List[str],
        images: Optional[List[Any]] = None,
        max_new_tokens: int = 64,
    ) -> List[str]:
        self.model.eval()
        generations: List[str] = []

        for i, prompt in enumerate(prompts):
            image = images[i] if images else None
            try:
                inputs = self.processor(
                    images=image,
                    text=prompt,
                    return_tensors="pt",
                ).to(self.device)
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.processor.tokenizer.pad_token_id,
                )
                response = self.processor.decode(
                    generated[0, inputs["input_ids"].shape[-1]:],
                    skip_special_tokens=True,
                )
                generations.append(response)
            except Exception as exc:
                logger.debug("Generation failed for prompt %d: %s", i, exc)
                generations.append("")

        return generations

    def _log_eval_results(self, step: int, stage: str, metrics: Dict[str, float]) -> None:
        log_parts = [f"Eval | Step {step} | Stage {stage}"]
        for key, val in metrics.items():
            if isinstance(val, float):
                log_parts.append(f"{key}={val:.4f}")
            else:
                log_parts.append(f"{key}={val}")
        logger.info(" | ".join(log_parts))


def score_checkpoint(
    model: PreTrainedModel,
    processor: AutoProcessor,
    eval_dataloader: DataLoader,
    stage: str = "dpo",
) -> Dict[str, float]:
    evaluator = Evaluator(model, processor, EvalConfig())
    return evaluator.evaluate(eval_dataloader, step=0, stage=stage)
