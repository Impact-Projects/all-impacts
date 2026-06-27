import torch
from unittest.mock import Mock

from core.MAD.mad import MAD


class TestMAD:
    def test_query_modality_weights_returns_dict_with_expected_keys(self):
        vocab_size = 32000

        tokenizer = Mock()
        tokenizer.encode.side_effect = lambda word, **kwargs: {
            "vision": [100],
            "text": [101],
            "both": [102],
        }.get(word, [0])
        tokenizer.return_value = {
            "input_ids": torch.zeros((1, 10), dtype=torch.long),
            "attention_mask": torch.ones((1, 10), dtype=torch.long),
        }

        processor = Mock()

        logits = torch.zeros((1, 10, vocab_size))
        logits[0, -1, 100] = 2.0
        logits[0, -1, 101] = 1.0
        logits[0, -1, 102] = 0.5

        model = Mock()
        model.model = Mock(return_value=Mock(logits=logits))

        mad = MAD(processor, tokenizer)
        inputs = {
            "input_ids": torch.zeros((1, 10), dtype=torch.long),
            "pixel_values": torch.zeros((1, 3, 224, 224)),
            "question": "What color is the cat?",
        }
        weights = mad.query_modality_weights(model, inputs)

        assert isinstance(weights, dict)
        assert "vision" in weights
        assert "text" in weights
        assert "both" in weights

    def test_query_modality_weights_sum_to_one(self):
        vocab_size = 32000

        tokenizer = Mock()
        tokenizer.encode.side_effect = lambda word, **kwargs: {
            "vision": [100],
            "text": [101],
            "both": [102],
        }.get(word, [0])
        tokenizer.return_value = {
            "input_ids": torch.zeros((1, 10), dtype=torch.long),
            "attention_mask": torch.ones((1, 10), dtype=torch.long),
        }

        processor = Mock()

        logits = torch.zeros((1, 10, vocab_size))
        logits[0, -1, 100] = 1.0
        logits[0, -1, 101] = 2.0
        logits[0, -1, 102] = 3.0

        model = Mock()
        model.model = Mock(return_value=Mock(logits=logits))

        mad = MAD(processor, tokenizer)
        inputs = {
            "input_ids": torch.zeros((1, 10), dtype=torch.long),
            "pixel_values": torch.zeros((1, 3, 224, 224)),
            "question": "test",
        }
        weights = mad.query_modality_weights(model, inputs)

        total = sum(weights.values())
        assert abs(total - 1.0) < 1e-5

    def test_apply_output_shape_matches_input(self):
        tokenizer = Mock()
        processor = Mock()
        mad = MAD(processor, tokenizer)
        mad.weights = {"vision": 0.5, "text": 0.3, "both": 0.2}

        B, T, V = 1, 5, 32000
        logits_full = torch.randn(B, T, V)
        logits_no_vision = torch.randn(B, T, V)
        result = mad.apply(logits_full, logits_no_vision)

        assert result.shape == logits_full.shape

    def test_apply_alpha_v_zero_returns_logits_full(self):
        tokenizer = Mock()
        processor = Mock()
        mad = MAD(processor, tokenizer)
        mad.weights = {"vision": 0.0, "text": 1.0, "both": 0.0}

        logits_full = torch.randn(1, 5, 32000)
        logits_no_vision = torch.randn(1, 5, 32000)
        result = mad.apply(logits_full, logits_no_vision)

        assert torch.allclose(result, logits_full)

    def test_apply_large_contrastive_term_dominates(self):
        tokenizer = Mock()
        processor = Mock()
        mad = MAD(processor, tokenizer)
        mad.weights = {"vision": 10.0, "text": 0.0, "both": 0.0}

        logits_full = torch.randn(1, 5, 32000)
        logits_no_vision = -10.0 * torch.ones(1, 5, 32000)

        result = mad.apply(logits_full, logits_no_vision)

        assert not torch.allclose(result, logits_full)

    def test_apply_raises_if_weights_not_set(self):
        tokenizer = Mock()
        processor = Mock()
        mad = MAD(processor, tokenizer)

        logits_full = torch.randn(1, 5, 32000)
        logits_no_vision = torch.randn(1, 5, 32000)

        import pytest
        with pytest.raises(RuntimeError, match="query_modality_weights"):
            mad.apply(logits_full, logits_no_vision)
