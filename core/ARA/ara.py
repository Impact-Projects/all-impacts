import torch
from typing import Dict, List, Optional


class ARA:
    def __init__(self, model):
        self.image_heads: Dict[int, List[int]] = {}
        self.threshold = 0.3
        self.peak_threshold = 0.1
        self.entropy_threshold = 2.0
        self.amplification_factor = 2.0

        self._hook_handles: List[torch.utils.hooks.RemovableHandle] = []
        self._intervention_handles: List[torch.utils.hooks.RemovableHandle] = []
        self._monitored_data: Dict[int, torch.Tensor] = {}
        self._current_ctx: Optional[dict] = None
        self._image_positions = list(range(1, 258))

        for i in range(8):
            module = model.model.layers[i].self_attn
            handle = module.register_forward_hook(self._make_monitoring_hook(i))
            self._hook_handles.append(handle)

    def _make_monitoring_hook(self, layer_idx: int):
        def hook(module, input, output):
            if isinstance(output, (tuple, list)) and len(output) >= 2:
                attn_weights = output[1]
            else:
                return

            if attn_weights is None:
                return

            attn_weights = attn_weights.detach()
            self._monitored_data[layer_idx] = attn_weights.cpu()

            if self._current_ctx is not None and layer_idx in self.image_heads:
                image_heads = self.image_heads[layer_idx]
                ctx_list = self._current_ctx.setdefault("ara_ctx", [])

                for h in image_heads:
                    attn_to_img = attn_weights[:, h, :, self._image_positions]
                    peak = attn_to_img.max(dim=-1).values.mean().item()
                    p = attn_to_img / (attn_to_img.sum(dim=-1, keepdim=True) + 1e-9)
                    entropy = -(p * (p + 1e-9).log()).sum(dim=-1).mean().item()
                    ctx_list.append((layer_idx, h, peak, entropy))

        return hook

    def identify_image_heads(self, model, calibration_inputs):
        self._monitored_data.clear()

        model(**calibration_inputs)

        layer_groups: Dict[int, List[torch.Tensor]] = {}
        for layer_idx, attn_weights in self._monitored_data.items():
            layer_groups.setdefault(layer_idx, []).append(attn_weights)

        for layer_idx, attn_list in layer_groups.items():
            stacked = torch.stack(attn_list, dim=0)
            attn_to_img = stacked[:, :, :, :, self._image_positions]
            per_query_img_attn = attn_to_img.sum(dim=-1)
            mean_attn_to_img = per_query_img_attn.mean(dim=(0, 1, 3))
            image_heads = torch.where(mean_attn_to_img > self.threshold)[0].tolist()
            if image_heads:
                self.image_heads[layer_idx] = image_heads

    def register_intervention_hooks(self, model, pipeline_ctx):
        self._current_ctx = pipeline_ctx
        self._intervention_handles.clear()

        for i in range(25, 32):
            module = model.model.layers[i].self_attn
            handle = module.register_forward_hook(self._make_intervention_hook(i))
            self._intervention_handles.append(handle)

        pipeline_ctx["ara_amplified"] = True

    def _make_intervention_hook(self, layer_idx: int):
        def hook(module, input, output):
            if isinstance(output, (tuple, list)) and len(output) >= 2:
                attn_weights = output[1]
            else:
                return output

            if attn_weights is None:
                return output

            image_heads = self.image_heads.get(layer_idx, [])
            if not image_heads:
                return output

            modified_weights = attn_weights.clone()
            for h in image_heads:
                modified_weights[:, h, :, self._image_positions] *= self.amplification_factor

            row_sums = modified_weights.sum(dim=-1, keepdim=True)
            modified_weights = modified_weights / (row_sums + 1e-9)

            if isinstance(output, tuple):
                return (output[0], modified_weights, *output[2:]) if len(output) > 2 else (output[0], modified_weights)
            return modified_weights

        return hook

    def remove_intervention_hooks(self):
        for handle in self._intervention_handles:
            handle.remove()
        self._intervention_handles.clear()
        self._current_ctx = None

    def select_informative_layers(self, pipeline_ctx) -> Optional[torch.Tensor]:
        ara_ctx = pipeline_ctx.get("ara_ctx")
        if not ara_ctx:
            return None

        layer_peaks: Dict[int, List[float]] = {}
        layer_entropies: Dict[int, List[float]] = {}
        for layer_idx, head, peak, entropy in ara_ctx:
            layer_peaks.setdefault(layer_idx, []).append(peak)
            layer_entropies.setdefault(layer_idx, []).append(entropy)

        informative_layers = set()
        for layer_idx in layer_peaks:
            mean_peak = sum(layer_peaks[layer_idx]) / len(layer_peaks[layer_idx])
            mean_entropy = sum(layer_entropies[layer_idx]) / len(layer_entropies[layer_idx])
            if mean_peak > self.peak_threshold and mean_entropy < self.entropy_threshold:
                informative_layers.add(layer_idx)

        if not informative_layers:
            return None

        aggregated = None
        count = 0
        for layer_idx, attn_weights in self._monitored_data.items():
            if layer_idx in informative_layers:
                if aggregated is None:
                    aggregated = attn_weights.clone()
                else:
                    aggregated = aggregated + attn_weights
                count += 1

        if aggregated is not None and count > 0:
            return aggregated / count
        return None
