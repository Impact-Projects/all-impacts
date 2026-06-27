import torch


class LIME:
    def __init__(self):
        self.balance_threshold = 0.3
        self.scale = 2.0
        self.image_positions = list(range(1, 257))

    def lrp_backward(self, model, input_ids, attention_mask, target_token_idx):
        seq_len = input_ids.shape[1]
        device = input_ids.device

        attn_weights = {}
        handles = []

        def make_hook(l_idx):
            def hook(module, hook_input, output):
                if len(output) > 1 and output[1] is not None:
                    attn_weights[l_idx] = output[1].detach()
            return hook

        focus_start = 8
        focus_end = min(25, len(model.model.layers))

        for l in range(focus_start, focus_end):
            handles.append(
                model.model.layers[l].self_attn.register_forward_hook(make_hook(l))
            )

        old_attn = getattr(model.config, 'output_attentions', False)
        model.config.output_attentions = True

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        model.config.output_attentions = old_attn
        for h in handles:
            h.remove()

        R = torch.zeros(seq_len, device=device)
        R[target_token_idx] = 1.0

        max_layer = min(24, len(model.model.layers) - 1)
        for l in range(max_layer, 7, -1):
            if l not in attn_weights:
                continue

            A = attn_weights[l]
            if A.dim() == 4:
                A = A[0]
            num_heads = A.shape[0]

            R_attn = torch.zeros(seq_len, device=device)
            for h in range(num_heads):
                R_attn += A[h].T @ R
            R_attn /= num_heads

            R = R_attn + R

        img_pos = [p for p in self.image_positions if p < seq_len]
        text_pos = [p for p in range(seq_len) if p not in img_pos and p != target_token_idx]

        R_v = R[img_pos].sum().item()
        R_t = R[text_pos].sum().item()
        visual_ratio = R_v / (R_v + R_t + 1e-9)

        return {"visual_ratio": visual_ratio, "R_v": R_v, "R_t": R_t}

    def check_imbalance(self, visual_ratio, pipeline_ctx):
        if pipeline_ctx.get("ara_amplified", False) and visual_ratio > 0.25:
            return False
        return visual_ratio < self.balance_threshold

    def apply_boost(self, past_key_values, visual_ratio):
        boost_factor = 1.0 + (self.balance_threshold - visual_ratio) * self.scale
        num_layers = len(past_key_values)

        for l in range(num_layers):
            keys, values = past_key_values[l]
            img_pos = [p for p in self.image_positions if p < keys.shape[2]]
            if img_pos:
                keys[:, :, img_pos, :] *= boost_factor
                values[:, :, img_pos, :] *= boost_factor

        return past_key_values

    def run(self, model, input_ids, attention_mask, past_key_values, pipeline_ctx):
        target_token_idx = input_ids.shape[1] - 1
        relevance = self.lrp_backward(model, input_ids, attention_mask, target_token_idx)
        visual_ratio = relevance["visual_ratio"]

        if self.check_imbalance(visual_ratio, pipeline_ctx):
            past_key_values = self.apply_boost(past_key_values, visual_ratio)

        return past_key_values
