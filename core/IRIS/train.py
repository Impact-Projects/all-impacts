import copy
import gc
import logging
import os

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    LlavaForConditionalGeneration,
    BitsAndBytesConfig,
    AutoProcessor,
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType

from .iris import dpo_loss, cvp_loss, total_loss, compute_rvg

logger = logging.getLogger(__name__)

LLAVA_MODEL_ID = "llava-hf/llava-1.5-7b-hf"
IMAGE_TOKEN = "<image>"
IRIS_SFT_DIR = "./iris_sft"
IRIS_FINAL_DIR = "./iris_final"


def _format_prompt(question):
    return f"USER: {IMAGE_TOKEN}\n{question}\nASSISTANT:"


def load_rlhf_v():
    dataset = load_dataset("HalfMoon/RLHF-V-Dataset", split="train")
    samples = []
    for item in dataset:
        samples.append({
            "image": item["image"],
            "question": item["question"],
            "chosen": item["chosen"],
        })
    return samples


def _get_response_log_probs(model, input_ids, pixel_values, response_ids, attention_mask=None):
    full_ids = torch.cat([input_ids, response_ids], dim=-1)
    prompt_len = input_ids.shape[-1]
    outputs = model(full_ids, pixel_values=pixel_values, attention_mask=attention_mask)
    logits = outputs.logits
    shift_logits = logits[:, prompt_len - 1:-1, :].contiguous()
    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_token = torch.gather(log_probs, -1, response_ids.unsqueeze(-1)).squeeze(-1)
    return per_token


def _get_sum_log_probs(model, input_ids, pixel_values, response_ids, attention_mask=None):
    return _get_response_log_probs(model, input_ids, pixel_values, response_ids, attention_mask).sum(dim=-1)


def _add_gaussian_noise(pixel_values, noise_scale=0.05):
    return pixel_values + torch.randn_like(pixel_values) * noise_scale


def generate_preference_pairs(model, ref_model, processor, samples, K=5, max_new_tokens=128):
    pairs = []
    device = next(model.parameters()).device

    for sample in samples:
        image = sample["image"]
        question = sample["question"]
        prompt = _format_prompt(question)

        inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
        input_ids = inputs["input_ids"]
        pixel_values = inputs["pixel_values"]

        scored_responses = []

        for _ in range(K):
            generated = model.generate(
                input_ids,
                pixel_values=pixel_values,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                pad_token_id=processor.tokenizer.pad_token_id,
            )
            response_ids = generated[0, input_ids.shape[-1]:]
            if response_ids.shape[-1] == 0:
                continue

            rvg_score = compute_rvg(
                model, input_ids, pixel_values,
                response_ids.unsqueeze(0),
                image_token_id=processor.tokenizer.encode(IMAGE_TOKEN, add_special_tokens=False)[0]
                if IMAGE_TOKEN in processor.tokenizer.get_vocab() else 32000,
            )
            scored_responses.append((rvg_score, response_ids))

        if len(scored_responses) < 2:
            continue

        scored_responses.sort(key=lambda x: x[0], reverse=True)
        y_w = scored_responses[0][1]
        y_l = scored_responses[-1][1]

        noisy_pv = _add_gaussian_noise(pixel_values.clone())

        pairs.append({
            "image": image,
            "question": question,
            "chosen": y_w,
            "rejected": y_l,
            "pixel_values": pixel_values.cpu(),
            "noisy_pixel_values": noisy_pv.cpu(),
            "input_ids": input_ids.cpu(),
        })

    return pairs


class IRISDataset(Dataset):
    def __init__(self, samples_or_pairs, processor, for_sft=False):
        self.processor = processor
        self.for_sft = for_sft
        if for_sft:
            self.samples = samples_or_pairs
            self.data = self._build_sft_data()
        else:
            self.pairs = samples_or_pairs

    def _build_sft_data(self):
        data = []
        for s in self.samples:
            prompt = _format_prompt(s["question"])
            full_text = prompt + " " + s["chosen"]
            inputs = self.processor(
                images=s["image"],
                text=full_text,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            prompt_inputs = self.processor(
                images=s["image"],
                text=prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            prompt_len = prompt_inputs["input_ids"].shape[-1]
            input_ids = inputs["input_ids"][0]
            pixel_values = inputs["pixel_values"][0]
            labels = input_ids.clone()
            labels[:prompt_len] = -100
            data.append({
                "input_ids": input_ids,
                "pixel_values": pixel_values,
                "labels": labels,
                "attention_mask": torch.ones_like(input_ids),
            })
        return data

    def __len__(self):
        if self.for_sft:
            return len(self.data)
        return len(self.pairs)

    def __getitem__(self, idx):
        if self.for_sft:
            return self.data[idx]

        pair = self.pairs[idx]
        input_ids = pair.get("input_ids")
        if input_ids is None:
            inputs = self.processor(
                images=pair["image"],
                text=_format_prompt(pair["question"]),
                return_tensors="pt",
            )
            input_ids = inputs["input_ids"][0]

        pixel_values = pair["pixel_values"]
        if pixel_values.dim() == 4 and pixel_values.shape[0] == 1:
            pixel_values = pixel_values[0]

        noisy_pixel_values = pair["noisy_pixel_values"]
        if noisy_pixel_values.dim() == 4 and noisy_pixel_values.shape[0] == 1:
            noisy_pixel_values = noisy_pixel_values[0]

        chosen_ids = pair["chosen"]
        if chosen_ids.dim() == 2 and chosen_ids.shape[0] == 1:
            chosen_ids = chosen_ids[0]

        rejected_ids = pair["rejected"]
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


def _collate_fn(batch):
    result = {}
    keys = batch[0].keys()

    pixel_keys = ["pixel_values", "noisy_pixel_values"]
    for k in pixel_keys:
        if k in batch[0]:
            result[k] = torch.stack([b[k] for b in batch])

    sequence_keys = ["input_ids", "chosen_ids", "rejected_ids", "labels"]
    for k in sequence_keys:
        if k not in batch[0]:
            continue
        max_len = max(b[k].shape[-1] for b in batch)
        padded = []
        for b in batch:
            ids = b[k]
            pad_len = max_len - ids.shape[-1]
            if pad_len > 0:
                ids = F.pad(ids, (0, pad_len), value=-100 if k == "labels" else 0)
            padded.append(ids)
        result[k] = torch.stack(padded)

    attn_masks = []
    for b in batch:
        mask = b.get("attention_mask", torch.ones(b["input_ids"].shape[-1], dtype=torch.long))
        max_len = result["input_ids"].shape[-1]
        pad_len = max_len - mask.shape[-1]
        if pad_len > 0:
            mask = F.pad(mask, (0, pad_len), value=0)
        attn_masks.append(mask)
    result["attention_mask"] = torch.stack(attn_masks)

    return result


def _load_llava():
    bnb_config = BitsAndBytesConfig(load_in_8bit=True)
    model = LlavaForConditionalGeneration.from_pretrained(
        LLAVA_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    processor = AutoProcessor.from_pretrained(LLAVA_MODEL_ID)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    return model, processor


def _apply_lora(model):
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    return model


def _freeze_all(model):
    for param in model.parameters():
        param.requires_grad = False
    return model


def train_iris():
    logger.info("Loading LLaVA-1.5-7B with 8-bit quantization...")
    model, processor = _load_llava()

    logger.info("Loading RLHF-V dataset...")
    samples = load_rlhf_v()

    model = _apply_lora(model)
    for name, param in model.named_parameters():
        if "vision_tower" in name:
            param.requires_grad = False

    sft_dataset = IRISDataset(samples, processor, for_sft=True)
    sft_loader = DataLoader(
        sft_dataset, batch_size=4, shuffle=True, collate_fn=_collate_fn
    )

    optimizer = AdamW(model.parameters(), lr=2e-5)
    grad_accum_steps = 4
    model.train()
    global_step = 0

    logger.info("Stage 1 — SFT warmup (1 epoch)...")
    for epoch in range(1):
        for batch_idx, batch in enumerate(sft_loader):
            input_ids = batch["input_ids"].to(model.device)
            pixel_values = batch["pixel_values"].to(model.device)
            labels = batch["labels"].to(model.device)
            attention_mask = batch["attention_mask"].to(model.device)

            outputs = model(
                input_ids,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
            )
            logits = outputs.logits

            loss = F.cross_entropy(
                logits.view(-1, logits.shape[-1]),
                labels.view(-1),
                ignore_index=-100,
            )
            loss = loss / grad_accum_steps
            loss.backward()

            if (batch_idx + 1) % grad_accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
                torch.cuda.empty_cache()

    os.makedirs(IRIS_SFT_DIR, exist_ok=True)
    model.save_pretrained(IRIS_SFT_DIR)
    processor.save_pretrained(IRIS_SFT_DIR)
    logger.info("SFT checkpoint saved to %s", IRIS_SFT_DIR)
    del sft_dataset, sft_loader
    gc.collect()
    torch.cuda.empty_cache()

    ref_model, _ = _load_llava()
    ref_model = _apply_lora(ref_model)
    ref_model.load_state_dict(model.state_dict(), strict=False)
    ref_model = _freeze_all(ref_model).cpu()
    torch.cuda.empty_cache()

    for round_idx in range(2):
        logger.info("Stage 2 — DPO round %d/2...", round_idx + 1)
        pairs = generate_preference_pairs(
            model, ref_model, processor, samples[:64], K=5
        )
        if len(pairs) == 0:
            logger.warning("No preference pairs generated in round %d, skipping", round_idx + 1)
            continue

        dpo_dataset = IRISDataset(pairs, processor, for_sft=False)
        dpo_loader = DataLoader(
            dpo_dataset, batch_size=4, shuffle=True, collate_fn=_collate_fn
        )

        optimizer = AdamW(model.parameters(), lr=5e-7)
        model.train()

        for epoch in range(2):
            for batch_idx, batch in enumerate(dpo_loader):
                input_ids = batch["input_ids"].to(model.device)
                pixel_values = batch["pixel_values"].to(model.device)
                chosen_ids = batch["chosen_ids"].to(model.device)
                rejected_ids = batch["rejected_ids"].to(model.device)

                chosen_logps_theta = _get_sum_log_probs(
                    model, input_ids, pixel_values, chosen_ids
                )
                rejected_logps_theta = _get_sum_log_probs(
                    model, input_ids, pixel_values, rejected_ids
                )

                ref_model = ref_model.to("cuda")
                ref_chosen_logps = []
                ref_rejected_logps = []

                for i in range(input_ids.shape[0]):
                    inp_i = input_ids[i:i+1]
                    pv_i = pixel_values[i:i+1]
                    ch_i = chosen_ids[i:i+1]
                    rj_i = rejected_ids[i:i+1]

                    with torch.no_grad():
                        clp = _get_sum_log_probs(ref_model, inp_i, pv_i, ch_i)
                        rlp = _get_sum_log_probs(ref_model, inp_i, pv_i, rj_i)
                    ref_chosen_logps.append(clp.cpu())
                    ref_rejected_logps.append(rlp.cpu())

                ref_model = ref_model.cpu()
                torch.cuda.empty_cache()

                ref_chosen_logps = torch.cat(ref_chosen_logps).to(model.device)
                ref_rejected_logps = torch.cat(ref_rejected_logps).to(model.device)

                dpo_chosen = chosen_logps_theta - ref_chosen_logps
                dpo_rejected = rejected_logps_theta - ref_rejected_logps

                loss = total_loss(
                    dpo_chosen.mean(), dpo_rejected.mean(), lambda_cvp=0.1
                )
                loss = loss / 4
                loss.backward()

                if (batch_idx + 1) % 4 == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    torch.cuda.empty_cache()

        if round_idx == 0:
            ref_model, _ = _load_llava()
            ref_model = _apply_lora(ref_model)
            ref_model.load_state_dict(model.state_dict(), strict=False)
            ref_model = _freeze_all(ref_model).cpu()
            torch.cuda.empty_cache()

    os.makedirs(IRIS_FINAL_DIR, exist_ok=True)
    model.save_pretrained(IRIS_FINAL_DIR)
    processor.save_pretrained(IRIS_FINAL_DIR)
    logger.info("IRIS final checkpoint saved to %s", IRIS_FINAL_DIR)
