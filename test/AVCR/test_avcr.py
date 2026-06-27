import sys
import os
from unittest.mock import MagicMock, patch, PropertyMock
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from core.AVCR.avcr import AVCR


@pytest.fixture
def mock_model():
    model = MagicMock()
    model.device = "cpu"
    return model


@pytest.fixture
def mock_tokenizer():
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2

    def decode_side_effect(token_ids, skip_special_tokens=True):
        mapping = {
            101: "because",
            102: "therefore",
            103: "since",
            104: "however",
            105: "but",
            106: "?",
            107: "the",
            108: "cat",
            109: "sat",
            110: "yes",
            111: "no",
            112: "corrected",
            113: "summary",
            0: "<pad>",
            1: "<s>",
            2: "</s>",
        }
        if isinstance(token_ids, list):
            text = " ".join(mapping.get(t, f"tok{t}") for t in token_ids)
            return text
        return mapping.get(token_ids, f"tok{token_ids}")

    tokenizer.decode.side_effect = decode_side_effect

    def encode_side_effect(text, add_special_tokens=True, return_tensors=None):
        if "yes or no" in text:
            tokens = [1, 110, 0]
        elif "correct the previous" in text:
            tokens = [1, 112, 0]
        elif "Summarize" in text:
            tokens = [1, 113, 0]
        else:
            tokens = [1, 107, 108, 109, 0]
        if return_tensors == "pt":
            return torch.tensor([tokens])
        return tokens

    tokenizer.encode.side_effect = encode_side_effect
    return tokenizer


@pytest.fixture
def mock_processor(mock_tokenizer):
    processor = MagicMock()
    processor.tokenizer = mock_tokenizer

    def decode_side_effect(token_ids, skip_special_tokens=True):
        mapping = {
            101: "because",
            102: "therefore",
            103: "since",
            104: "however",
            105: "but",
            106: "?",
            107: "the",
            108: "cat",
            109: "sat",
            110: "yes",
            111: "no",
            112: "corrected",
            113: "summary",
            0: "<pad>",
            1: "<s>",
            2: "</s>",
        }
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        if isinstance(token_ids, list):
            text = " ".join(mapping.get(t, f"tok{t}") for t in token_ids)
            return text
        return mapping.get(token_ids, f"tok{token_ids}")

    processor.decode.side_effect = decode_side_effect
    return processor


@pytest.fixture
def avcr(mock_model, mock_processor):
    return AVCR(mock_model, mock_processor)


class TestDetectReasoningNode:
    def test_detects_because(self, avcr):
        avcr.trigger_tokens = ["because"]
        tokenizer = MagicMock()
        tokenizer.decode.return_value = "because"
        assert avcr.detect_reasoning_node([1, 2, 3, 4, 101], tokenizer) is True

    def test_detects_question_mark(self, avcr):
        tokenizer = MagicMock()
        tokenizer.decode.return_value = "hello ?"
        assert avcr.detect_reasoning_node([1, 2, 3, 4, 106], tokenizer) is True

    def test_no_trigger(self, avcr):
        tokenizer = MagicMock()
        tokenizer.decode.return_value = "the cat sat"
        assert avcr.detect_reasoning_node([107, 108, 109], tokenizer) is False

    def test_detects_therefore(self, avcr):
        tokenizer = MagicMock()
        tokenizer.decode.return_value = "therefore"
        assert avcr.detect_reasoning_node([1, 2, 3, 4, 102], tokenizer) is True

    def test_partial_list_under_5(self, avcr):
        tokenizer = MagicMock()
        tokenizer.decode.return_value = "but"
        assert avcr.detect_reasoning_node([105], tokenizer) is True

    def test_empty_generated_tokens(self, avcr):
        tokenizer = MagicMock()
        tokenizer.decode.return_value = ""
        assert avcr.detect_reasoning_node([], tokenizer) is False


class TestCheckPhase:
    def _make_mock_output(self, logits_tensor):
        mock_out = MagicMock()
        mock_out.logits = logits_tensor
        mock_out.past_key_values = (None, None)
        return mock_out

    def test_returns_true_when_answer_yes(self, avcr, mock_model, mock_processor, mock_tokenizer):
        logits = torch.randn(1, 1, 32000)
        logits[0, 0, 110] = 100.0
        mock_model.side_effect = lambda **kwargs: self._make_mock_output(logits)
        mock_processor.tokenizer.decode.side_effect = None
        mock_processor.tokenizer.decode.return_value = "yes"
        result = avcr.check_phase(mock_model, mock_processor, torch.zeros(1, 3, 224, 224), "The cat sat.")
        assert result is True

    def test_returns_false_when_answer_no(self, avcr, mock_model, mock_processor, mock_tokenizer):
        logits = torch.randn(1, 1, 32000)
        logits[0, 0, 111] = 100.0
        mock_model.side_effect = lambda **kwargs: self._make_mock_output(logits)
        mock_processor.tokenizer.decode.side_effect = None
        mock_processor.tokenizer.decode.return_value = "no"
        result = avcr.check_phase(mock_model, mock_processor, torch.zeros(1, 3, 224, 224), "The cat sat.")
        assert result is False

    def test_returns_true_when_empty_context(self, avcr, mock_model, mock_processor):
        result = avcr.check_phase(mock_model, mock_processor, torch.zeros(1, 3, 224, 224), "")
        assert result is True


class TestReasonPhase:
    def _make_mock_output(self, logits_tensor):
        mock_out = MagicMock()
        mock_out.logits = logits_tensor
        mock_out.past_key_values = (None, None)
        return mock_out

    def test_returns_corrected_text(self, avcr, mock_model, mock_processor):
        logits = torch.randn(1, 1, 32000)
        logits[0, 0, 112] = 100.0
        logits[0, 0, 0] = 0.0
        mock_model.side_effect = lambda **kwargs: self._make_mock_output(logits)
        mock_processor.tokenizer.decode.side_effect = None
        mock_processor.tokenizer.decode.return_value = "corrected text"
        mock_processor.tokenizer.encode.return_value = [1, 112, 0]
        result = avcr.reason_phase(mock_model, mock_processor, torch.zeros(1, 3, 224, 224), "The cat sat.")
        assert len(result) > 0
        assert isinstance(result, str)


class TestFoldPhase:
    def test_returns_summary(self, avcr, mock_model, mock_processor, mock_tokenizer):
        mock_model.generate.return_value = torch.tensor([[1, 113, 0]])
        mock_processor.tokenizer.decode.side_effect = None
        mock_processor.tokenizer.decode.return_value = "summary"
        mock_tokenizer.encode.return_value = torch.tensor([[1, 113, 0]])
        avcr.model = mock_model
        result = avcr.fold_phase(mock_model, mock_processor, "The cat sat. Therefore it was happy.")
        assert len(result) > 0
        assert isinstance(result, str)


class TestGenerate:
    def test_skip_interruption_when_wv_above_threshold(self):
        model = MagicMock()
        model.device = "cpu"

        processor = MagicMock()
        tokenizer = MagicMock()
        tokenizer.eos_token_id = 2
        tokenizer.decode.return_value = "tok"
        processor.tokenizer = tokenizer
        processor.decode.return_value = "tok"

        avcr = AVCR(model, processor)

        mock_output = MagicMock()
        mock_output.logits = torch.randn(1, 1, 32000)
        mock_output.past_key_values = (None, None)

        with patch.object(avcr, "detect_reasoning_node", return_value=True) as mock_detect:
            with patch.object(avcr, "check_phase") as mock_check:
                with patch.object(avcr, "fold_phase") as mock_fold:
                    input_ids = torch.tensor([[1, 2]])
                    pixel_values = torch.zeros(1, 3, 224, 224)
                    inputs = {"input_ids": input_ids, "pixel_values": pixel_values}
                    pipeline_ctx = {"mad_weights": {"vision": 0.8}}

                    model.return_value = mock_output
                    model.generate.return_value = torch.tensor([[1, 2, 3]])

                    avcr.generate(model, inputs, max_new_tokens=1, pipeline_ctx=pipeline_ctx)

                    mock_detect.assert_not_called()
                    mock_check.assert_not_called()
                    mock_fold.assert_not_called()

    def test_calls_check_phase_when_triggered(self):
        model = MagicMock()
        model.device = "cpu"

        processor = MagicMock()
        tokenizer = MagicMock()
        tokenizer.eos_token_id = 2
        tokenizer.decode.return_value = "because"
        processor.tokenizer = tokenizer
        processor.decode.return_value = "because"

        avcr = AVCR(model, processor)

        mock_output = MagicMock()
        mock_output.logits = torch.randn(1, 1, 32000)
        mock_output.past_key_values = (None, None)

        with patch.object(avcr, "detect_reasoning_node", return_value=True) as mock_detect:
            with patch.object(avcr, "check_phase", return_value=True) as mock_check:
                with patch.object(avcr, "fold_phase") as mock_fold:
                    input_ids = torch.tensor([[1, 2]])
                    pixel_values = torch.zeros(1, 3, 224, 224)
                    inputs = {"input_ids": input_ids, "pixel_values": pixel_values}

                    model.return_value = mock_output
                    model.generate.return_value = torch.tensor([[1, 2, 3]])

                    avcr.generate(model, inputs, max_new_tokens=1)

                    mock_detect.assert_called()
                    mock_check.assert_called_once()

    def test_calls_reason_and_fold_when_check_fails(self):
        model = MagicMock()
        model.device = "cpu"

        processor = MagicMock()
        tokenizer = MagicMock()
        tokenizer.eos_token_id = 2
        tokenizer.decode.return_value = "because"
        processor.tokenizer = tokenizer
        processor.decode.return_value = "because"
        processor.tokenizer.encode.return_value = [1, 2]

        avcr = AVCR(model, processor)

        mock_output = MagicMock()
        mock_output.logits = torch.randn(1, 1, 32000)
        mock_output.past_key_values = (None, None)

        with patch.object(avcr, "detect_reasoning_node", return_value=True):
            with patch.object(avcr, "check_phase", return_value=False):
                with patch.object(avcr, "reason_phase", return_value="corrected text") as mock_reason:
                    with patch.object(avcr, "fold_phase") as mock_fold:
                        input_ids = torch.tensor([[1, 2]])
                        pixel_values = torch.zeros(1, 3, 224, 224)
                        inputs = {"input_ids": input_ids, "pixel_values": pixel_values}

                        model.return_value = mock_output
                        model.generate.return_value = torch.tensor([[1, 2, 3]])

                        avcr.generate(model, inputs, max_new_tokens=1)

                        mock_reason.assert_called_once()
                        mock_fold.assert_called()

    def test_fold_after_max_interval(self):
        model = MagicMock()
        model.device = "cpu"

        processor = MagicMock()
        tokenizer = MagicMock()
        tokenizer.eos_token_id = 2
        tokenizer.decode.return_value = "tok"
        processor.tokenizer = tokenizer
        processor.decode.return_value = "tok"
        processor.tokenizer.encode.return_value = [1, 2]

        avcr = AVCR(model, processor)
        avcr.max_fold_interval = 1

        mock_output = MagicMock()
        mock_output.logits = torch.randn(1, 1, 32000)
        mock_output.past_key_values = (None, None)

        with patch.object(avcr, "detect_reasoning_node", return_value=False):
            with patch.object(avcr, "fold_phase") as mock_fold:
                input_ids = torch.tensor([[1, 2]])
                pixel_values = torch.zeros(1, 3, 224, 224)
                inputs = {"input_ids": input_ids, "pixel_values": pixel_values}

                model.return_value = mock_output
                model.generate.return_value = torch.tensor([[1, 2, 3]])

                avcr.generate(model, inputs, max_new_tokens=3)

                assert mock_fold.call_count >= 2

    def test_returns_generated_token_ids(self):
        model = MagicMock()
        model.device = "cpu"

        processor = MagicMock()
        tokenizer = MagicMock()
        tokenizer.eos_token_id = 2
        tokenizer.decode.return_value = "tok"
        processor.tokenizer = tokenizer
        processor.decode.return_value = "tok"
        processor.tokenizer.encode.return_value = [1, 2]

        avcr = AVCR(model, processor)

        mock_output = MagicMock()
        mock_output.logits = torch.randn(1, 1, 32000)
        mock_output.past_key_values = (None, None)

        with patch.object(avcr, "detect_reasoning_node", return_value=False):
            with patch.object(avcr, "fold_phase"):
                input_ids = torch.tensor([[1, 2, 101, 102]])
                pixel_values = torch.zeros(1, 3, 224, 224)
                inputs = {"input_ids": input_ids, "pixel_values": pixel_values}

                model.return_value = mock_output

                result = avcr.generate(model, inputs, max_new_tokens=2)

                assert isinstance(result, list)
                assert len(result) > 4
