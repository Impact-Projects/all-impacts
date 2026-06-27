import torch
import torch.nn.functional as F


MODALITY_QUERY_TEMPLATE = (
    "To answer this question, which modality is needed (vision, text, or both): "
)


class MAD:
    def __init__(self, processor, tokenizer):
        self.processor = processor
        self.tokenizer = tokenizer
        self.gamma = 2.5
        self.weights = None

    def query_modality_weights(self, model, inputs):
        question = inputs.get("question", "")
        query_prompt = MODALITY_QUERY_TEMPLATE + question
        query_inputs = self.tokenizer(query_prompt, return_tensors="pt")
        device = inputs["input_ids"].device
        query_inputs = {k: v.to(device) for k, v in query_inputs.items()}

        with torch.inference_mode():
            outputs = model.model(**query_inputs)
            logits = outputs.logits

        vision_id = self.tokenizer.encode("vision", add_special_tokens=False)[0]
        text_id = self.tokenizer.encode("text", add_special_tokens=False)[0]
        both_id = self.tokenizer.encode("both", add_special_tokens=False)[0]

        last_logits = logits[0, -1, :]
        modality_logits = torch.stack(
            [last_logits[vision_id], last_logits[text_id], last_logits[both_id]]
        )
        probs = F.softmax(modality_logits.float(), dim=0)
        p_vision, p_text, p_both = probs.tolist()

        self.weights = {"vision": p_vision, "text": p_text, "both": p_both}
        return self.weights

    def apply(self, logits_full, logits_no_vision):
        if self.weights is None:
            raise RuntimeError(
                "Call query_modality_weights() before apply()"
            )
        alpha_v = self.gamma * self.weights.get("vision", 0.0)
        contrast = logits_full - logits_no_vision
        return logits_full + alpha_v * contrast
