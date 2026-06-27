import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from core.LIME.lime import LIME


class MockAttention(nn.Module):
    def __init__(self, num_heads, hidden_dim):
        super().__init__()
        self.num_heads = num_heads

    def forward(self, hidden_states, *args, **kwargs):
        batch, seq, hidden = hidden_states.shape
        device = hidden_states.device
        attn_weights = torch.softmax(
            torch.randn(batch, self.num_heads, seq, seq, device=device),
            dim=-1
        )
        return (hidden_states, attn_weights, None)


class MockLayer(nn.Module):
    def __init__(self, num_heads, hidden_dim):
        super().__init__()
        self.self_attn = MockAttention(num_heads, hidden_dim)
        self.input_layernorm = nn.Identity()

    def forward(self, hidden_states, *args, **kwargs):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_output = self.self_attn(hidden_states)[0]
        hidden_states = residual + attn_output
        return (hidden_states,)


class MockModel(nn.Module):
    def __init__(self, num_layers=10, num_heads=4, hidden_dim=64, vocab_size=32000):
        super().__init__()
        self.config = type('obj', (object,), {'output_attentions': False})()
        self.model = type('obj', (object,), {
            'layers': nn.ModuleList([
                MockLayer(num_heads, hidden_dim) for _ in range(num_layers)
            ])
        })()
        self.lm_head = nn.Linear(hidden_dim, vocab_size)
        self.embed_tokens = nn.Embedding(vocab_size, hidden_dim)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        hidden = self.embed_tokens(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden)[0]
        logits = self.lm_head(hidden)
        return type('obj', (object,), {'logits': logits})


def make_mock_kv_cache(num_layers, batch=1, num_heads=4, seq_len=260, head_dim=64):
    cache = []
    for _ in range(num_layers):
        k = torch.randn(batch, num_heads, seq_len, head_dim)
        v = torch.randn(batch, num_heads, seq_len, head_dim)
        cache.append((k, v))
    return tuple(cache)


class TestLIME:
    def test_lrp_backward_returns_correct_structure(self):
        model = MockModel(num_layers=10)
        lime = LIME()
        seq_len = 260
        input_ids = torch.randint(0, 1000, (1, seq_len))
        attention_mask = torch.ones(1, seq_len)
        target_token_idx = seq_len - 1

        result = lime.lrp_backward(model, input_ids, attention_mask, target_token_idx)

        assert "visual_ratio" in result
        assert "R_v" in result
        assert "R_t" in result
        assert 0.0 <= result["visual_ratio"] <= 1.0
        assert isinstance(result["R_v"], float)
        assert isinstance(result["R_t"], float)

    def test_lrp_backward_layers_8_24(self):
        model = MockModel(num_layers=25)
        lime = LIME()
        seq_len = 260
        input_ids = torch.randint(0, 1000, (1, seq_len))
        attention_mask = torch.ones(1, seq_len)
        target_token_idx = seq_len - 1

        result = lime.lrp_backward(model, input_ids, attention_mask, target_token_idx)
        assert 0.0 <= result["visual_ratio"] <= 1.0

    def test_check_imbalance_below_threshold(self):
        lime = LIME()
        assert lime.check_imbalance(0.1, {}) is True

    def test_check_imbalance_above_threshold(self):
        lime = LIME()
        assert lime.check_imbalance(0.5, {}) is False

    def test_check_imbalance_at_threshold(self):
        lime = LIME()
        assert lime.check_imbalance(0.3, {}) is False

    def test_check_imbalance_skip_when_ara_amplified_and_ratio_above_25(self):
        lime = LIME()
        pipeline_ctx = {"ara_amplified": True}
        assert lime.check_imbalance(0.3, pipeline_ctx) is False

    def test_check_imbalance_does_not_skip_when_ara_amplified_but_ratio_below_25(self):
        lime = LIME()
        pipeline_ctx = {"ara_amplified": True}
        assert lime.check_imbalance(0.2, pipeline_ctx) is True

    def test_check_imbalance_does_not_skip_when_not_ara_amplified(self):
        lime = LIME()
        assert lime.check_imbalance(0.2, {}) is True

    def test_apply_boost_modifies_kv_cache(self):
        lime = LIME()
        kv = make_mock_kv_cache(num_layers=10, seq_len=260)
        original_k0 = kv[0][0].clone()
        original_v0 = kv[0][1].clone()

        result = lime.apply_boost(kv, visual_ratio=0.1)

        boost_factor = 1.0 + (0.3 - 0.1) * 2.0
        assert torch.allclose(result[0][0][:, :, 1:257, :], original_k0[:, :, 1:257, :] * boost_factor)
        assert torch.allclose(result[0][1][:, :, 1:257, :], original_v0[:, :, 1:257, :] * boost_factor)

    def test_apply_boost_does_not_modify_text_positions(self):
        lime = LIME()
        kv = make_mock_kv_cache(num_layers=10, seq_len=260)
        original_all = [(k.clone(), v.clone()) for k, v in kv]

        result = lime.apply_boost(kv, visual_ratio=0.1)

        for l in range(len(kv)):
            assert torch.allclose(result[l][0][:, :, 257:, :], original_all[l][0][:, :, 257:, :])
            assert torch.allclose(result[l][1][:, :, 257:, :], original_all[l][1][:, :, 257:, :])

    def test_apply_boost_uses_correct_boost_factor(self):
        lime = LIME()

        kv = make_mock_kv_cache(num_layers=1, seq_len=260)
        original = kv[0][0].clone()

        result = lime.apply_boost(kv, visual_ratio=0.0)
        boost_factor = 1.0 + (0.3 - 0.0) * 2.0
        assert abs(result[0][0][0, 0, 1, 0].item() - original[0, 0, 1, 0].item() * boost_factor) < 1e-6

        kv2 = make_mock_kv_cache(num_layers=1, seq_len=260)
        original2 = kv2[0][0].clone()
        result2 = lime.apply_boost(kv2, visual_ratio=0.2)
        boost_factor2 = 1.0 + (0.3 - 0.2) * 2.0
        assert abs(result2[0][0][0, 0, 1, 0].item() - original2[0, 0, 1, 0].item() * boost_factor2) < 1e-6

    def test_apply_boost_all_layers(self):
        lime = LIME()
        num_layers = 32
        kv = make_mock_kv_cache(num_layers=num_layers, seq_len=260)
        originals = [(k.clone(), v.clone()) for k, v in kv]

        result = lime.apply_boost(kv, visual_ratio=0.1)

        for l in range(num_layers):
            assert not torch.allclose(result[l][0], originals[l][0]), f"Layer {l} keys not modified"
            assert not torch.allclose(result[l][1], originals[l][1]), f"Layer {l} values not modified"

    def test_run_with_imbalance_returns_boosted_kv(self):
        torch.manual_seed(42)
        model = MockModel(num_layers=10)
        lime = LIME()
        seq_len = 260
        input_ids = torch.randint(0, 1000, (1, seq_len))
        attention_mask = torch.ones(1, seq_len)
        kv = make_mock_kv_cache(num_layers=10, seq_len=seq_len)
        original = kv[0][0].clone()
        pipeline_ctx = {}

        result = lime.run(model, input_ids, attention_mask, kv, pipeline_ctx)

        relevance = lime.lrp_backward(model, input_ids, attention_mask, seq_len - 1)
        visual_ratio = relevance["visual_ratio"]
        assert result is kv
        if visual_ratio < 0.3:
            assert not torch.allclose(result[0][0], original)
        else:
            assert torch.allclose(result[0][0], original)

    def test_run_with_high_visual_ratio_does_not_boost(self):
        model = MockModel(num_layers=10)
        lime = LIME()
        seq_len = 260
        input_ids = torch.randint(0, 1000, (1, seq_len))
        attention_mask = torch.ones(1, seq_len)
        kv = make_mock_kv_cache(num_layers=10, seq_len=seq_len)
        original = kv[0][0].clone()
        pipeline_ctx = {}

        result = lime.run(model, input_ids, attention_mask, kv, pipeline_ctx)

        if lime.lrp_backward(model, input_ids, attention_mask, seq_len - 1)["visual_ratio"] >= 0.3:
            assert torch.allclose(result[0][0], original)

    def test_run_skip_when_ara_amplified_and_sufficient(self):
        model = MockModel(num_layers=10)
        lime = LIME()

        class ModelWithHighVisual(MockModel):
            pass

        high_vis_model = MockModel(num_layers=10)
        seq_len = 260
        input_ids = torch.randint(0, 1000, (1, seq_len))
        attention_mask = torch.ones(1, seq_len)
        kv = make_mock_kv_cache(num_layers=10, seq_len=seq_len)
        original = kv[0][0].clone()
        pipeline_ctx = {"ara_amplified": True}

        relevance = lime.lrp_backward(high_vis_model, input_ids, attention_mask, seq_len - 1)

        if relevance["visual_ratio"] > 0.25:
            result = lime.run(high_vis_model, input_ids, attention_mask, kv, pipeline_ctx)
            assert torch.allclose(result[0][0], original)

    def test_lrp_edge_case_zero_R_v(self):
        model = MockModel(num_layers=10)
        lime = LIME()
        seq_len = 260
        input_ids = torch.randint(0, 1000, (1, seq_len))
        attention_mask = torch.ones(1, seq_len)
        target_token_idx = 0

        result = lime.lrp_backward(model, input_ids, attention_mask, target_token_idx)

        assert "visual_ratio" in result
        assert 0.0 <= result["visual_ratio"] <= 1.0

    def test_methods_present(self):
        lime = LIME()
        assert hasattr(lime, 'lrp_backward')
        assert hasattr(lime, 'check_imbalance')
        assert hasattr(lime, 'apply_boost')
        assert hasattr(lime, 'run')
        assert callable(lime.lrp_backward)
        assert callable(lime.check_imbalance)
        assert callable(lime.apply_boost)
        assert callable(lime.run)
