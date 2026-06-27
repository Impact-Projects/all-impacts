import logging
import torch
from transformers import (
    LlavaForConditionalGeneration,
    LlavaProcessor,
    BitsAndBytesConfig,
)
from peft import PeftModel

logger = logging.getLogger(__name__)

LLAVA_MODEL_ID = "llava-hf/llava-1.5-7b-hf"
IMAGE_TOKEN_ID = 32000


def load_model(iris_checkpoint=None):
    logger.info("Loading LLaVA-1.5-7B with 8-bit quantization...")
    bnb_config = BitsAndBytesConfig(load_in_8bit=True)
    model = LlavaForConditionalGeneration.from_pretrained(
        LLAVA_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    processor = LlavaProcessor.from_pretrained(LLAVA_MODEL_ID)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

    model.eval()

    hook_handles = {"monitoring": [], "intervention": []}

    if iris_checkpoint is not None:
        logger.info("Loading IRIS fine-tuned weights from %s", iris_checkpoint)
        model = PeftModel.from_pretrained(model, iris_checkpoint)
        model.eval()

    logger.info("Model loaded. Parameters: %s", sum(p.numel() for p in model.parameters() if p.requires_grad))
    return model, processor, hook_handles


def _prepare_text_only_inputs(input_ids, image_token_id=IMAGE_TOKEN_ID):
    mask = input_ids != image_token_id
    return input_ids[mask].unsqueeze(0)


def custom_generate(model, processor, input_ids, pixel_values, max_new_tokens=256,
                    pipeline_ctx=None, lime=None, mad=None, avcr=None):
    if avcr is not None:
        inputs = {
            "input_ids": input_ids,
            "pixel_values": pixel_values,
            "attention_mask": torch.ones_like(input_ids),
        }
        output_ids = avcr.generate(
            model, inputs, max_new_tokens,
            lime=lime, mad=mad, pipeline_ctx=pipeline_ctx,
        )
        return output_ids

    device = input_ids.device
    tokenizer = processor.tokenizer

    text_only_ids = _prepare_text_only_inputs(input_ids)
    if text_only_ids.shape[-1] == 0:
        text_only_ids = input_ids

    generated = input_ids[0].tolist()
    full_past = None
    text_past = None
    mad_weights = (pipeline_ctx or {}).get("mad_weights", {})

    for step in range(max_new_tokens):
        if step == 0:
            step_ids = input_ids
            step_mask = torch.ones_like(input_ids)
            text_step_ids = text_only_ids
        else:
            step_ids = torch.tensor([[generated[-1]]], device=device)
            step_mask = None
            text_step_ids = step_ids

        with torch.inference_mode():
            out_full = model(
                input_ids=step_ids,
                attention_mask=step_mask,
                pixel_values=pixel_values,
                past_key_values=full_past,
                use_cache=True,
            )
            out_text = model(
                input_ids=text_step_ids,
                attention_mask=step_mask,
                pixel_values=None,
                past_key_values=text_past,
                use_cache=True,
            )

        logits_full = out_full.logits[:, -1, :]
        logits_text = out_text.logits[:, -1, :]

        if full_past is None:
            full_past = out_full.past_key_values
        if text_past is None:
            text_past = out_text.past_key_values

        if mad is not None:
            logits_full = mad.apply(logits_full, logits_text)

        if lime is not None and pipeline_ctx is not None and step > 0:
            lime_out = lime.run(model, step_ids, step_mask, full_past, pipeline_ctx)
            if lime_out is not None:
                full_past = lime_out

        next_token = torch.argmax(logits_full, dim=-1).item()
        generated.append(next_token)

        if next_token == tokenizer.eos_token_id:
            break

    return generated
