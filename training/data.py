from __future__ import annotations
import copy
import logging
import random
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset, random_split
from transformers import AutoProcessor, PreTrainedTokenizerBase

from .config import DatasetConfig, TrainingConfig

logger = logging.getLogger(__name__)

IMAGE_TOKEN = "<image>"


def _format_prompt(question: str) -> str:
    return f"USER: {IMAGE_TOKEN}\n{question}\nASSISTANT:"


class TrainingDataset(Dataset[Dict[str, torch.Tensor]]):
    def __init__(
        self,
        samples: List[Dict[str, Any]],
        processor: AutoProcessor,
        config: DatasetConfig,
        for_sft: bool = False,
    ) -> None:
        self.samples = samples
        self.processor = processor
        self.config = config
        self.for_sft = for_sft
        self._data: List[Dict[str, torch.Tensor]] = []
        self._build()

    def _build(self) -> None:
        if self.for_sft:
            for s in self.samples:
                item = self._build_sft_item(s)
                if item is not None:
                    self._data.append(item)
        else:
            for s in self.samples:
                item = self._build_dpo_item(s)
                if item is not None:
                    self._data.append(item)

    def _build_sft_item(self, sample: Dict[str, Any]) -> Optional[Dict[str, torch.Tensor]]:
        try:
            prompt = _format_prompt(sample["question"])
            full_text = prompt + " " + sample["chosen"]
            inputs = self.processor(
                images=sample["image"],
                text=full_text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.max_seq_length,
            )
            prompt_inputs = self.processor(
                images=sample["image"],
                text=prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.config.max_seq_length,
            )
            prompt_len = prompt_inputs["input_ids"].shape[-1]
            input_ids = inputs["input_ids"][0]
            pixel_values = inputs["pixel_values"][0]
            labels = input_ids.clone()
            labels[:prompt_len] = -100
            return {
                "input_ids": input_ids,
                "pixel_values": pixel_values,
                "labels": labels,
                "attention_mask": torch.ones_like(input_ids),
            }
        except Exception as exc:
            logger.debug("Skipping SFT sample: %s", exc)
            return None

    def _build_dpo_item(self, sample: Dict[str, Any]) -> Optional[Dict[str, torch.Tensor]]:
        try:
            input_ids = sample.get("input_ids")
            if input_ids is None:
                inputs = self.processor(
                    images=sample["image"],
                    text=_format_prompt(sample["question"]),
                    return_tensors="pt",
                )
                input_ids = inputs["input_ids"][0]

            pixel_values = sample.get("pixel_values")
            if pixel_values is None and "image" in sample:
                inputs = self.processor(
                    images=sample["image"],
                    text=_format_prompt(sample["question"]),
                    return_tensors="pt",
                )
                pixel_values = inputs["pixel_values"][0]

            if pixel_values is None:
                return None

            if pixel_values.dim() == 4 and pixel_values.shape[0] == 1:
                pixel_values = pixel_values[0]

            noisy_pixel_values = sample.get("noisy_pixel_values", pixel_values.clone())
            if noisy_pixel_values.dim() == 4 and noisy_pixel_values.shape[0] == 1:
                noisy_pixel_values = noisy_pixel_values[0]

            chosen_ids = sample["chosen"]
            if isinstance(chosen_ids, torch.Tensor):
                if chosen_ids.dim() == 2 and chosen_ids.shape[0] == 1:
                    chosen_ids = chosen_ids[0]

            rejected_ids = sample["rejected"]
            if isinstance(rejected_ids, torch.Tensor):
                if rejected_ids.dim() == 2 and rejected_ids.shape[0] == 1:
                    rejected_ids = rejected_ids[0]

            return {
                "input_ids": input_ids,
                "pixel_values": pixel_values,
                "noisy_pixel_values": noisy_pixel_values,
                "chosen_ids": chosen_ids,
                "rejected_ids": rejected_ids,
                "attention_mask": torch.ones(input_ids.shape[-1], dtype=torch.long),
            }
        except Exception as exc:
            logger.debug("Skipping DPO sample: %s", exc)
            return None

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self._data[idx]


class StreamingDataset(Iterable[Dict[str, torch.Tensor]]):
    def __init__(
        self,
        source: Iterable[Dict[str, Any]],
        processor: AutoProcessor,
        config: DatasetConfig,
        for_sft: bool = False,
    ) -> None:
        self._source = iter(source)
        self.processor = processor
        self.config = config
        self.for_sft = for_sft

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        return self._stream()

    def _stream(self) -> Iterator[Dict[str, torch.Tensor]]:
        buffer: List[Dict[str, Any]] = []
        temp_ds: Optional[TrainingDataset] = None
        for sample in self._source:
            buffer.append(sample)
            if len(buffer) >= self.config.shuffle_buffer_size:
                random.shuffle(buffer)
                temp_ds = TrainingDataset(buffer, self.processor, self.config, self.for_sft)
                for item in temp_ds:
                    yield item
                buffer = []
        if buffer:
            temp_ds = TrainingDataset(buffer, self.processor, self.config, self.for_sft)
            for item in temp_ds:
                yield item


def collate_sft_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    result: Dict[str, torch.Tensor] = {}
    pixel_values = [b["pixel_values"] for b in batch if "pixel_values" in b]
    if pixel_values:
        result["pixel_values"] = torch.stack(pixel_values)

    sequence_keys = ["input_ids", "labels"]
    for key in sequence_keys:
        if key not in batch[0]:
            continue
        max_len = max(b[key].shape[-1] for b in batch)
        padded: List[torch.Tensor] = []
        for b in batch:
            ids = b[key]
            pad_len = max_len - ids.shape[-1]
            if pad_len > 0:
                pad_val = -100 if key == "labels" else 0
                ids = F.pad(ids, (0, pad_len), value=pad_val)
            padded.append(ids)
        result[key] = torch.stack(padded)

    attn_masks: List[torch.Tensor] = []
    for b in batch:
        mask = b.get("attention_mask", torch.ones(b["input_ids"].shape[-1], dtype=torch.long))
        target_len = result["input_ids"].shape[-1]
        pad_len = target_len - mask.shape[-1]
        if pad_len > 0:
            mask = F.pad(mask, (0, pad_len), value=0)
        attn_masks.append(mask)
    result["attention_mask"] = torch.stack(attn_masks)
    return result


def collate_dpo_batch(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    result: Dict[str, torch.Tensor] = {}
    pixel_keys = ["pixel_values", "noisy_pixel_values"]
    for k in pixel_keys:
        if k in batch[0]:
            result[k] = torch.stack([b[k] for b in batch])

    sequence_keys = ["input_ids", "chosen_ids", "rejected_ids"]
    for key in sequence_keys:
        if key not in batch[0]:
            continue
        max_len = max(b[key].shape[-1] for b in batch)
        padded: List[torch.Tensor] = []
        for b in batch:
            ids = b[key]
            pad_len = max_len - ids.shape[-1]
            if pad_len > 0:
                ids = F.pad(ids, (0, pad_len), value=0)
            padded.append(ids)
        result[key] = torch.stack(padded)

    attn_masks: List[torch.Tensor] = []
    for b in batch:
        mask = b.get("attention_mask", torch.ones(b["input_ids"].shape[-1], dtype=torch.long))
        target_len = result["input_ids"].shape[-1]
        pad_len = target_len - mask.shape[-1]
        if pad_len > 0:
            mask = F.pad(mask, (0, pad_len), value=0)
        attn_masks.append(mask)
    result["attention_mask"] = torch.stack(attn_masks)
    return result


def _get_image_token_id(processor: AutoProcessor, image_token: str = IMAGE_TOKEN) -> int:
    vocab = processor.tokenizer.get_vocab()
    if image_token in vocab:
        return vocab[image_token]
    return 32000


def load_rlhf_v_dataset(split: str = "train", max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    from datasets import load_dataset
    dataset = load_dataset("HalfMoon/RLHF-V-Dataset", split=split)
    samples: List[Dict[str, Any]] = []
    for i, item in enumerate(dataset):
        if max_samples is not None and i >= max_samples:
            break
        samples.append({
            "image": item["image"],
            "question": item["question"],
            "chosen": item["chosen"],
        })
    return samples


def load_image_text_dataset(
    data_path: str,
    image_key: str = "image",
    question_key: str = "question",
    answer_key: str = "answer",
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    import json
    with open(data_path, "r") as f:
        raw = json.load(f)
    samples: List[Dict[str, Any]] = []
    for i, item in enumerate(raw):
        if max_samples is not None and i >= max_samples:
            break
        samples.append({
            "image": item[image_key],
            "question": item[question_key],
            "chosen": item.get(answer_key, item.get("chosen", "")),
        })
    return samples


def split_dataset(
    samples: List[Dict[str, Any]],
    val_ratio: float = 0.1,
    shuffle: bool = True,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if shuffle:
        rng = random.Random(seed)
        indices = list(range(len(samples)))
        rng.shuffle(indices)
        samples = [samples[i] for i in indices]
    split_idx = max(1, int(len(samples) * (1 - val_ratio)))
    return samples[:split_idx], samples[split_idx:]


def create_dataloaders(
    samples: List[Dict[str, Any]],
    processor: AutoProcessor,
    config: DatasetConfig,
    for_sft: bool = False,
    batch_size: Optional[int] = None,
) -> Tuple[DataLoader, Optional[DataLoader]]:
    if config.val_split_ratio > 0.0:
        train_samples, val_samples = split_dataset(samples, config.val_split_ratio, seed=42)
    else:
        train_samples, val_samples = samples, []

    train_ds = TrainingDataset(train_samples, processor, config, for_sft=for_sft)
    effective_bs = batch_size or 4
    train_loader = DataLoader(
        train_ds,
        batch_size=effective_bs,
        shuffle=True,
        collate_fn=collate_sft_batch if for_sft else collate_dpo_batch,
        num_workers=config.num_workers,
        pin_memory=True,
        prefetch_factor=config.prefetch_factor,
    )

    val_loader: Optional[DataLoader] = None
    if val_samples:
        val_ds = TrainingDataset(val_samples, processor, config, for_sft=for_sft)
        val_loader = DataLoader(
            val_ds,
            batch_size=effective_bs,
            shuffle=False,
            collate_fn=collate_sft_batch if for_sft else collate_dpo_batch,
            num_workers=config.num_workers,
            pin_memory=True,
            prefetch_factor=config.prefetch_factor,
        )

    return train_loader, val_loader


class DataAugmenter:
    def __init__(self, noise_scale: float = 0.05, mixup_alpha: float = 0.2) -> None:
        self.noise_scale = noise_scale
        self.mixup_alpha = mixup_alpha

    def add_gaussian_noise(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return pixel_values + torch.randn_like(pixel_values) * self.noise_scale

    def apply_mixup(
        self, batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        if "pixel_values" not in batch:
            return batch
        lam = torch.distributions.Beta(self.mixup_alpha, self.mixup_alpha).sample()
        batch_size = batch["pixel_values"].shape[0]
        perm = torch.randperm(batch_size)
        batch["pixel_values"] = lam * batch["pixel_values"] + (1 - lam) * batch["pixel_values"][perm]
        if "noisy_pixel_values" in batch:
            batch["noisy_pixel_values"] = lam * batch["noisy_pixel_values"] + (1 - lam) * batch["noisy_pixel_values"][perm]
        if "labels" in batch:
            batch["labels"] = lam * batch["labels"].float() + (1 - lam) * batch["labels"][perm].float()
            batch["labels"] = batch["labels"].long()
        return batch
