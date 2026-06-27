from __future__ import annotations
import logging
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoProcessor, PreTrainedModel

from .config import DatasetConfig
from .metrics import MetricsTracker

logger = logging.getLogger(__name__)

IMAGE_TOKEN = "<image>"


def _format_prompt(question: str) -> str:
    return f"USER: {IMAGE_TOKEN}\n{question}\nASSISTANT:"


def compute_rvg(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    pixel_values: torch.Tensor,
    response_ids: torch.Tensor,
    image_token_id: int = 32000,
) -> float:
    full_ids = torch.cat([input_ids, response_ids], dim=-1)
    prompt_len = input_ids.shape[-1]
    is_image_token = full_ids == image_token_id

    with torch.inference_mode():
        outputs = model(
            full_ids,
            pixel_values=pixel_values,
            output_attentions=True,
        )

    logits = outputs.logits[0]
    attentions = outputs.attentions

    num_layers = len(attentions)
    device = logits.device

    visual_attn_mask = is_image_token.float().to(device)
    visual_attn_mask = visual_attn_mask / visual_attn_mask.sum(dim=-1, keepdim=True).clamp(min=1)

    weighted_log_probs: list[float] = []
    for i in range(response_ids.shape[-1]):
        pos = prompt_len + i - 1
        if pos < 0:
            continue
        logits_at_pos = logits[pos]
        log_probs = F.log_softmax(logits_at_pos, dim=-1)
        token_log_prob = log_probs[response_ids[0, i]].item()

        attn_to_visual = 0.0
        for layer_attn in attentions:
            layer_attn = layer_attn[0]
            attn_to_visual += (layer_attn[:, pos, :] * visual_attn_mask).sum(dim=-1).mean().item()
        avg_visual_attn = attn_to_visual / num_layers

        weighted_log_probs.append(token_log_prob * avg_visual_attn)

    if len(weighted_log_probs) == 0:
        return 0.0

    return sum(weighted_log_probs) / len(weighted_log_probs)


def add_gaussian_noise(pixel_values: torch.Tensor, noise_scale: float = 0.05) -> torch.Tensor:
    return pixel_values + torch.randn_like(pixel_values) * noise_scale


class PreferenceGenerator:
    def __init__(
        self,
        model: PreTrainedModel,
        ref_model: PreTrainedModel,
        processor: AutoProcessor,
        config: DatasetConfig,
        num_candidates: int = 5,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        noise_scale: float = 0.05,
    ) -> None:
        self.model = model
        self.ref_model = ref_model
        self.processor = processor
        self.config = config
        self.num_candidates = num_candidates
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.noise_scale = noise_scale
        self._image_token_id: Optional[int] = None

    @property
    def image_token_id(self) -> int:
        if self._image_token_id is not None:
            return self._image_token_id
        vocab = self.processor.tokenizer.get_vocab()
        self._image_token_id = vocab.get(IMAGE_TOKEN, 32000)
        return self._image_token_id

    def generate_pairs(
        self, samples: List[Dict[str, Any]], metrics: Optional[MetricsTracker] = None
    ) -> List[Dict[str, Any]]:
        pairs: List[Dict[str, Any]] = []
        device = next(self.model.parameters()).device

        for sample_idx, sample in enumerate(samples):
            image = sample.get("image")
            question = sample.get("question", "")
            prompt = _format_prompt(question)

            try:
                inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(device)
            except Exception as exc:
                logger.debug("Skipping sample %d: %s", sample_idx, exc)
                continue

            input_ids = inputs["input_ids"]
            pixel_values = inputs["pixel_values"]
            scored_responses: List[Tuple[float, torch.Tensor]] = []

            for k in range(self.num_candidates):
                try:
                    generated = self.model.generate(
                        input_ids,
                        pixel_values=pixel_values,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=True,
                        temperature=self.temperature,
                        pad_token_id=self.processor.tokenizer.pad_token_id,
                    )
                    response_ids = generated[0, input_ids.shape[-1]:]
                    if response_ids.shape[-1] == 0:
                        continue

                    rvg_score = compute_rvg(
                        self.model, input_ids, pixel_values,
                        response_ids.unsqueeze(0),
                        image_token_id=self.image_token_id,
                    )
                    scored_responses.append((rvg_score, response_ids))
                except Exception as exc:
                    logger.debug("Generation failed for sample %d candidate %d: %s", sample_idx, k, exc)
                    continue

            if len(scored_responses) < 2:
                logger.debug("Not enough responses for sample %d (%d generated)", sample_idx, len(scored_responses))
                continue

            scored_responses.sort(key=lambda x: x[0], reverse=True)
            y_w = scored_responses[0][1]
            y_l = scored_responses[-1][1]

            noisy_pv = add_gaussian_noise(pixel_values.clone(), self.noise_scale)

            pairs.append({
                "image": image,
                "question": question,
                "chosen": y_w,
                "rejected": y_l,
                "pixel_values": pixel_values.cpu(),
                "noisy_pixel_values": noisy_pv.cpu(),
                "input_ids": input_ids.cpu(),
                "chosen_rvg": scored_responses[0][0],
                "rejected_rvg": scored_responses[-1][0],
            })

            if len(pairs) % 10 == 0:
                logger.info("Generated %d preference pairs...", len(pairs))

        logger.info("Generated %d preference pairs from %d samples", len(pairs), len(samples))
        return pairs

    def on_policy_generate(
        self, samples: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        return self.generate_pairs(samples)

    def off_policy_generate(
        self, samples: List[Dict[str, Any]], ref_generations: List[torch.Tensor]
    ) -> List[Dict[str, Any]]:
        pairs: List[Dict[str, Any]] = []
        device = next(self.model.parameters()).device

        for idx, sample in enumerate(samples):
            if idx >= len(ref_generations):
                break
            try:
                inputs = self.processor(
                    images=sample["image"],
                    text=_format_prompt(sample.get("question", "")),
                    return_tensors="pt",
                ).to(device)
            except Exception as exc:
                logger.debug("Off-policy skip %d: %s", idx, exc)
                continue

            ref_resp = ref_generations[idx]
            if ref_resp.dim() == 1:
                ref_resp = ref_resp.unsqueeze(0)

            rvg_score = compute_rvg(
                self.model,
                inputs["input_ids"],
                inputs["pixel_values"],
                ref_resp,
                image_token_id=self.image_token_id,
            )

            pair = {
                "image": sample["image"],
                "question": sample.get("question", ""),
                "chosen": ref_resp[0],
                "rejected": ref_resp[0],
                "pixel_values": inputs["pixel_values"].cpu(),
                "noisy_pixel_values": add_gaussian_noise(inputs["pixel_values"].clone(), self.noise_scale).cpu(),
                "input_ids": inputs["input_ids"].cpu(),
                "chosen_rvg": rvg_score,
                "rejected_rvg": 0.0,
            }
            pairs.append(pair)

        return pairs
