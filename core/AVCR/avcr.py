import logging
import torch

logger = logging.getLogger(__name__)


class AVCR:
    def __init__(self, model, processor):
        self.model = model
        self.processor = processor
        self.trigger_tokens = ["because", "therefore", "since", "however", "but", "?"]
        self.max_fold_interval = 200
        self.image_token_id = 32000

    def detect_reasoning_node(self, generated_tokens, tokenizer):
        last_tokens = generated_tokens[-5:] if len(generated_tokens) >= 5 else generated_tokens
        text = tokenizer.decode(last_tokens, skip_special_tokens=True).lower()
        return any(trigger in text for trigger in self.trigger_tokens)

    def check_phase(self, model, processor, image, context):
        sentences = context.replace("?", ".").split(".")
        sentences = [s.strip() for s in sentences if s.strip()]
        last_sentence = sentences[-1] if sentences else context
        if not last_sentence.strip():
            return True

        prompt = (
            f"USER: <image>\nLooking at the image again, is the following "
            f"statement correct: {last_sentence}? Answer yes or no.\nASSISTANT:"
        )

        if isinstance(image, torch.Tensor):
            text_tokens = processor.tokenizer.encode(prompt, add_special_tokens=True)
            input_ids = torch.tensor([text_tokens], device=image.device)
            pixel_values = image
        else:
            inputs = processor(images=image, text=prompt, return_tensors="pt")
            if hasattr(model, "device"):
                inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            input_ids = inputs["input_ids"]
            pixel_values = inputs.get("pixel_values")

        with torch.inference_mode():
            outputs = model(input_ids=input_ids, pixel_values=pixel_values, use_cache=True)

        past_key_values = outputs.past_key_values
        generated = []
        for _ in range(5):
            logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(logits, dim=-1).item()
            generated.append(next_token)
            if next_token == processor.tokenizer.eos_token_id:
                break
            outputs = model(
                input_ids=torch.tensor([[next_token]], device=input_ids.device),
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = outputs.past_key_values

        answer = processor.tokenizer.decode(generated, skip_special_tokens=True).strip().lower()
        return not answer.startswith("no")

    def reason_phase(self, model, processor, image, context):
        prompt = (
            "USER: <image>\nBased strictly on what you can see in the image, "
            "correct the previous statement.\nASSISTANT:"
        )

        if isinstance(image, torch.Tensor):
            text_tokens = processor.tokenizer.encode(prompt, add_special_tokens=True)
            input_ids = torch.tensor([text_tokens], device=image.device)
            pixel_values = image
        else:
            inputs = processor(images=image, text=prompt, return_tensors="pt")
            if hasattr(model, "device"):
                inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            input_ids = inputs["input_ids"]
            pixel_values = inputs.get("pixel_values")

        with torch.inference_mode():
            outputs = model(input_ids=input_ids, pixel_values=pixel_values, use_cache=True)

        past_key_values = outputs.past_key_values
        generated = input_ids[0].tolist()
        for _ in range(50):
            logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(logits, dim=-1).item()
            generated.append(next_token)
            if next_token == processor.tokenizer.eos_token_id:
                break
            outputs = model(
                input_ids=torch.tensor([[next_token]], device=input_ids.device),
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = outputs.past_key_values

        corrected = processor.tokenizer.decode(generated[len(input_ids[0]):], skip_special_tokens=True)
        return corrected.strip()

    def fold_phase(self, model, processor, context):
        prompt = (
            f"Summarize the confirmed facts from this reasoning so far, "
            f"removing any retracted statements: {context}"
        )
        tokenizer = processor.tokenizer
        input_ids = tokenizer.encode(prompt, return_tensors="pt")
        if hasattr(model, "device"):
            input_ids = input_ids.to(model.device)

        with torch.inference_mode():
            outputs = model.generate(
                input_ids=input_ids,
                max_new_tokens=100,
                do_sample=False,
                temperature=1.0,
            )

        summary = tokenizer.decode(outputs[0][len(input_ids[0]):], skip_special_tokens=True)
        return summary.strip()

    def _prepare_text_only_ids(self, input_ids):
        mask = input_ids != self.image_token_id
        return input_ids[mask].unsqueeze(0)

    def generate(self, model, inputs, max_new_tokens, lime=None, mad=None, pipeline_ctx=None):
        input_ids = inputs["input_ids"]
        pixel_values = inputs.get("pixel_values")
        attention_mask = inputs.get("attention_mask")
        tokenizer = self.processor.tokenizer
        device = getattr(input_ids, "device", None) or (model.device if hasattr(model, "device") else "cpu")

        text_only_ids = self._prepare_text_only_ids(input_ids)
        if text_only_ids.shape[-1] == 0:
            text_only_ids = input_ids

        generated = input_ids[0].tolist()
        full_past = None
        text_past = None
        context = ""
        tokens_since_last_fold = 0
        image = pixel_values
        if pipeline_ctx is not None and "image" in pipeline_ctx:
            image = pipeline_ctx["image"]

        mad_weights = (pipeline_ctx or {}).get("mad_weights", {})

        for step in range(max_new_tokens):
            if step == 0:
                step_input_ids = input_ids
                step_attn_mask = attention_mask
                text_step_ids = text_only_ids
            else:
                step_input_ids = torch.tensor([[generated[-1]]], device=device)
                step_attn_mask = None
                text_step_ids = step_input_ids

            with torch.inference_mode():
                out_full = model(
                    input_ids=step_input_ids,
                    attention_mask=step_attn_mask,
                    pixel_values=pixel_values,
                    past_key_values=full_past,
                    use_cache=True,
                )
                out_text = model(
                    input_ids=text_step_ids,
                    attention_mask=step_attn_mask,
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
                lime_out = lime.run(model, step_input_ids, step_attn_mask, full_past, pipeline_ctx)
                if lime_out is not None:
                    full_past = lime_out
                    logits_full = out_full.logits[:, -1, :]

            next_token = torch.argmax(logits_full, dim=-1).item()
            generated.append(next_token)

            decoded = tokenizer.decode([next_token], skip_special_tokens=True)
            context += decoded
            tokens_since_last_fold += 1

            skip_interruption = False
            if pipeline_ctx is not None:
                if mad_weights.get("vision", 0) > 0.7:
                    skip_interruption = True

            if not skip_interruption:
                if self.detect_reasoning_node(generated, tokenizer):
                    check_passed = self.check_phase(model, self.processor, image, context)
                    if not check_passed:
                        corrected = self.reason_phase(model, self.processor, image, context)
                        if corrected:
                            context = corrected
                    context = self.fold_phase(model, self.processor, context)
                    tokens_since_last_fold = 0

            if tokens_since_last_fold >= self.max_fold_interval:
                context = self.fold_phase(model, self.processor, context)
                tokens_since_last_fold = 0

            if next_token == tokenizer.eos_token_id:
                break

        return generated
