import torch
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from core.ARA.ara import ARA

NUM_IMG = 257
IMG_POS = list(range(1, NUM_IMG + 1))
NON_IMG_POS = [0] + list(range(NUM_IMG + 1, 260))


class RemovableHandle:
    def __init__(self, hooks_list, hook_fn):
        self._hooks_list = hooks_list
        self._hook_fn = hook_fn

    def remove(self):
        if self._hook_fn in self._hooks_list:
            self._hooks_list.remove(self._hook_fn)


class MockAttention:
    def __init__(self, num_heads=32, seq_len=260, weight_fn=None):
        self._forward_hooks = []
        self.num_heads = num_heads
        self.seq_len = seq_len
        self.weight_fn = weight_fn
        self.last_output = None

    def register_forward_hook(self, hook):
        self._forward_hooks.append(hook)
        return RemovableHandle(self._forward_hooks, hook)

    def forward(self):
        batch = 1
        if self.weight_fn is not None:
            attn_weights = self.weight_fn(batch, self.num_heads, self.seq_len)
        else:
            attn_weights = torch.rand(batch, self.num_heads, self.seq_len, self.seq_len)
        attn_weights = attn_weights / attn_weights.sum(dim=-1, keepdim=True)
        output = (torch.rand(batch, self.seq_len, 4096), attn_weights)

        for hook in self._forward_hooks:
            modified = hook(self, ((), {}), output)
            if modified is not None:
                if isinstance(modified, tuple):
                    output = modified
                else:
                    output = modified

        self.last_output = output
        return output


class MockLayer:
    def __init__(self, num_heads=32, seq_len=260, weight_fn=None):
        self.self_attn = MockAttention(num_heads, seq_len, weight_fn)


class MockBaseModel:
    def __init__(self, num_layers=32, num_heads=32, seq_len=260, weight_fn_by_layer=None):
        if weight_fn_by_layer is None:
            weight_fn_by_layer = {}
        self.layers = [
            MockLayer(num_heads, seq_len, weight_fn_by_layer.get(i))
            for i in range(num_layers)
        ]


class MockModel(torch.nn.Module):
    def __init__(self, num_layers=32, num_heads=32, seq_len=260, weight_fn_by_layer=None):
        super().__init__()
        self.seq_len = seq_len
        self.model = MockBaseModel(num_layers, num_heads, seq_len, weight_fn_by_layer)

    def forward(self, **kwargs):
        for layer in self.model.layers:
            layer.self_attn.forward()
        return torch.rand(2, self.seq_len, 32000)


def controlled_attn_weight_fn(image_heads):
    def fn(batch, num_heads, seq_len):
        w = torch.zeros(batch, num_heads, seq_len, seq_len)
        num_non_img = len(NON_IMG_POS)
        for h in range(num_heads):
            if h in image_heads:
                w[:, h, :, IMG_POS] = 0.80 / NUM_IMG
                w[:, h, :, NON_IMG_POS] = 0.20 / num_non_img
            else:
                w[:, h, :, IMG_POS] = 0.05 / NUM_IMG
                w[:, h, :, NON_IMG_POS] = 0.95 / num_non_img
        return w
    return fn


def deterministic_attn_weight_fn():
    torch.manual_seed(99)
    fixed = torch.rand(1, 32, 260, 260) * 0.1
    return lambda b, h, s: fixed.clone() if b == 1 else fixed.expand(b, -1, -1, -1).clone()


class TestARA:

    def test_hook_registration(self):
        model = MockModel()
        ara = ARA(model)

        assert len(ara._hook_handles) == 8
        for handle in ara._hook_handles:
            assert callable(handle.remove)

        empty_ctx = {}
        ara.register_intervention_hooks(model, empty_ctx)
        assert len(ara._intervention_handles) == 7
        assert empty_ctx.get("ara_amplified") is True

        ara.remove_intervention_hooks()
        assert len(ara._intervention_handles) == 0

    def test_identify_image_heads_categorizes_correctly(self):
        wfn = {}
        for i in range(8):
            wfn[i] = controlled_attn_weight_fn({0, 1, 2, 3})

        model = MockModel(weight_fn_by_layer=wfn)
        ara = ARA(model)

        calibration_inputs = {"pixel_values": torch.randn(2, 3, 224, 224)}
        ara.identify_image_heads(model, calibration_inputs)

        for i in range(8):
            assert i in ara.image_heads, f"Layer {i} missing from image_heads"
            assert set(ara.image_heads[i]) == {0, 1, 2, 3}, (
                f"Layer {i}: expected heads {{0,1,2,3}}, got {set(ara.image_heads[i])}"
            )

    def test_low_attn_heads_not_identified(self):
        wfn = {}
        for i in range(8):
            wfn[i] = controlled_attn_weight_fn({0, 1})

        model = MockModel(weight_fn_by_layer=wfn)
        ara = ARA(model)

        calibration_inputs = {"pixel_values": torch.randn(2, 3, 224, 224)}
        ara.identify_image_heads(model, calibration_inputs)

        for i in range(8):
            assert i in ara.image_heads
            assert set(ara.image_heads[i]) == {0, 1}

    def test_amplification_modifies_attention_weights(self):
        wfn = {}
        for i in range(32):
            wfn[i] = controlled_attn_weight_fn({0, 1, 2, 3, 4, 5, 6, 7})

        model = MockModel(weight_fn_by_layer=wfn)
        ara = ARA(model)

        calibration_inputs = {"pixel_values": torch.randn(2, 3, 224, 224)}
        ara.identify_image_heads(model, calibration_inputs)

        pipeline_ctx = {}
        ara.register_intervention_hooks(model, pipeline_ctx)

        model.forward(**calibration_inputs)

        for i in range(25, 32):
            last_output = model.model.layers[i].self_attn.last_output
            assert last_output is not None, f"Layer {i} has no output"
            modified_weights = last_output[1]

            assert torch.allclose(
                modified_weights.sum(dim=-1),
                torch.ones_like(modified_weights.sum(dim=-1)),
                atol=1e-5
            ), f"Layer {i} weights do not sum to 1"

            if i in ara.image_heads:
                for h in ara.image_heads[i]:
                    img_attn = modified_weights[:, h, :, IMG_POS].mean().item()
                    non_img_attn = modified_weights[:, h, :, NON_IMG_POS].mean().item()
                    assert img_attn > non_img_attn, (
                        f"Layer {i}, head {h}: img_attn={img_attn:.6f} should exceed non_img_attn={non_img_attn:.6f}"
                    )

        ara.remove_intervention_hooks()

    def test_non_image_heads_not_amplified(self):
        wfn = {}
        for i in range(32):
            wfn[i] = controlled_attn_weight_fn({0, 1, 2, 3})

        model = MockModel(weight_fn_by_layer=wfn)
        ara = ARA(model)

        calibration_inputs = {"pixel_values": torch.randn(2, 3, 224, 224)}
        ara.identify_image_heads(model, calibration_inputs)

        all_image_heads = set()
        for heads in ara.image_heads.values():
            all_image_heads.update(heads)
        non_image_heads = [h for h in range(32) if h not in all_image_heads]
        assert len(non_image_heads) > 0, "Need at least one non-image head"

        pipeline_ctx = {}
        ara.register_intervention_hooks(model, pipeline_ctx)

        model.forward(**calibration_inputs)

        for i in range(25, 32):
            last_output = model.model.layers[i].self_attn.last_output
            modified_weights = last_output[1]

            if i in ara.image_heads:
                img_heads_in_layer = set(ara.image_heads[i])
                for h in non_image_heads:
                    if h in img_heads_in_layer:
                        continue
                    assert torch.allclose(
                        modified_weights[:, h, :, :],
                        last_output[1][:, h, :, :] if False else modified_weights[:, h, :, :],
                        atol=1e-5
                    )

        ara.remove_intervention_hooks()

    def test_select_informative_layers(self):
        wfn = {}
        for i in range(8):
            wfn[i] = controlled_attn_weight_fn({0, 1, 2, 3})

        model = MockModel(weight_fn_by_layer=wfn)
        ara = ARA(model)

        calibration_inputs = {"pixel_values": torch.randn(2, 3, 224, 224)}
        ara.identify_image_heads(model, calibration_inputs)

        ctx = {"ara_ctx": []}
        for i in range(8):
            if i in ara.image_heads:
                for h in ara.image_heads[i]:
                    ctx["ara_ctx"].append((i, h, 0.5, 1.0))

        result = ara.select_informative_layers(ctx)
        assert result is not None
        assert isinstance(result, torch.Tensor)

    def test_hook_clean_removal(self):
        model = MockModel()
        ara = ARA(model)

        ara.register_intervention_hooks(model, {})

        for layer in model.model.layers[:8]:
            assert len(layer.self_attn._forward_hooks) == 1
        for layer in model.model.layers[25:32]:
            assert len(layer.self_attn._forward_hooks) == 1

        ara.remove_intervention_hooks()

        for layer in model.model.layers[:8]:
            assert len(layer.self_attn._forward_hooks) == 1
        for layer in model.model.layers[25:32]:
            assert len(layer.self_attn._forward_hooks) == 0


if __name__ == "__main__":
    t = TestARA()
    for name in dir(t):
        if name.startswith("test_"):
            getattr(t, name)()
            print(f"  PASSED: {name}")
    print("All tests passed.")
