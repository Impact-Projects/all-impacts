import torch
import pytest


try:
    from core.IRIS.iris import compute_rvg, dpo_loss, cvp_loss, total_loss
except ImportError:
    import sys
    sys.path.insert(0, ".")
    from core.IRIS.iris import compute_rvg, dpo_loss, cvp_loss, total_loss


class TestDPOLoss:
    def test_dpo_loss_sign(self):
        chosen = torch.tensor(0.5)
        rejected = torch.tensor(0.1)
        loss = dpo_loss(chosen, rejected, beta=0.1)
        assert loss > 0
        assert loss.item() < 0.7
        assert loss.item() > 0.5

    def test_dpo_loss_reversed(self):
        chosen = torch.tensor(0.1)
        rejected = torch.tensor(0.5)
        loss = dpo_loss(chosen, rejected, beta=0.1)
        assert loss > 0.5

    def test_dpo_loss_equal(self):
        chosen = torch.tensor(0.3)
        rejected = torch.tensor(0.3)
        loss = dpo_loss(chosen, rejected, beta=0.1)
        expected = -torch.log(torch.sigmoid(torch.tensor(0.0)))
        assert abs(loss.item() - expected.item()) < 1e-6

    def test_dpo_loss_zero_beta(self):
        chosen = torch.tensor(0.5)
        rejected = torch.tensor(0.1)
        loss = dpo_loss(chosen, rejected, beta=0.0)
        expected = -torch.log(torch.sigmoid(torch.tensor(0.0)))
        assert abs(loss.item() - expected.item()) < 1e-6

    def test_dpo_large_difference(self):
        chosen = torch.tensor(5.0)
        rejected = torch.tensor(-5.0)
        loss = dpo_loss(chosen, rejected, beta=1.0)
        expected = -torch.log(torch.sigmoid(torch.tensor(10.0)))
        assert abs(loss.item() - expected.item()) < 1e-4


class TestCVPLoss:
    def test_cvp_loss_within_margin(self):
        chosen = torch.tensor(0.6)
        rejected = torch.tensor(0.0)
        loss = cvp_loss(chosen, rejected, margin=0.5)
        assert loss.item() == pytest.approx(0.0)

    def test_cvp_loss_below_margin(self):
        chosen = torch.tensor(0.3)
        rejected = torch.tensor(0.0)
        loss = cvp_loss(chosen, rejected, margin=0.5)
        expected = 0.5 - (0.3 - 0.0)
        assert loss.item() == pytest.approx(expected)

    def test_cvp_loss_negative_diff(self):
        chosen = torch.tensor(0.1)
        rejected = torch.tensor(0.5)
        loss = cvp_loss(chosen, rejected, margin=0.5)
        expected = 0.5 - (0.1 - 0.5)
        assert loss.item() == pytest.approx(expected)

    def test_cvp_loss_exact_margin(self):
        chosen = torch.tensor(0.5)
        rejected = torch.tensor(0.0)
        loss = cvp_loss(chosen, rejected, margin=0.5)
        assert loss.item() == pytest.approx(0.0)

    def test_cvp_zero_margin(self):
        chosen = torch.tensor(0.3)
        rejected = torch.tensor(0.1)
        loss = cvp_loss(chosen, rejected, margin=0.0)
        assert loss.item() == pytest.approx(0.0)


class TestTotalLoss:
    def test_combines_losses(self):
        chosen = torch.tensor(0.5)
        rejected = torch.tensor(0.1)
        dpo = dpo_loss(chosen, rejected)
        cvp = cvp_loss(chosen, rejected)
        total = total_loss(chosen, rejected, lambda_cvp=0.1)
        expected = dpo + 0.1 * cvp
        assert abs(total.item() - expected.item()) < 1e-6

    def test_with_lambda_zero(self):
        chosen = torch.tensor(0.5)
        rejected = torch.tensor(0.1)
        total = total_loss(chosen, rejected, lambda_cvp=0.0)
        dpo = dpo_loss(chosen, rejected)
        assert abs(total.item() - dpo.item()) < 1e-6

    def test_rejected_better(self):
        chosen = torch.tensor(0.1)
        rejected = torch.tensor(0.9)
        total = total_loss(chosen, rejected, lambda_cvp=0.1)
        assert total.item() > 0.5


class MockAttention:
    def __init__(self, attn_weight):
        self.attn_weight = attn_weight

    def __getitem__(self, idx):
        return self.attn_weight[idx]


class MockOutput:
    def __init__(self, logits, attentions):
        self.logits = logits
        self.attentions = attentions


class MockModel(torch.nn.Module):
    def __init__(self, logits, attentions):
        super().__init__()
        self._logits = logits
        self._attentions = attentions

    def forward(self, input_ids, pixel_values=None, output_attentions=False, **kwargs):
        return MockOutput(self._logits, self._attentions)


class TestComputeRVG:
    @pytest.fixture
    def setup(self):
        vocab_size = 100
        seq_len = 6
        prompt_len = 4
        num_layers = 2
        num_heads = 2

        input_ids = torch.tensor([[0, 1, 2, 3]])
        response_ids = torch.tensor([[4, 5]])
        pixel_values = torch.randn(1, 3, 224, 224)

        logits = torch.randn(1, seq_len, vocab_size)
        logits[:, prompt_len - 1, :] = 0
        logits[:, prompt_len - 1, 4] = 5.0
        logits[:, prompt_len, :] = 0
        logits[:, prompt_len, 5] = 5.0

        attn_tensors = []
        for _ in range(num_layers):
            attn = torch.zeros(1, num_heads, seq_len, seq_len)
            attn[:, :, :, 0] = 0.5
            attn[:, :, :, 1] = 0.5
            attn_tensors.append(attn)

        return {
            "input_ids": input_ids,
            "response_ids": response_ids,
            "pixel_values": pixel_values,
            "logits": logits,
            "attentions": tuple(attn_tensors),
            "prompt_len": prompt_len,
        }

    def test_rvg_returns_scalar(self, setup):
        model = MockModel(setup["logits"], setup["attentions"])
        score = compute_rvg(
            model,
            setup["input_ids"],
            setup["pixel_values"],
            setup["response_ids"],
            image_token_id=0,
        )
        assert isinstance(score, float)

    def test_rvg_returns_float(self, setup):
        model = MockModel(setup["logits"], setup["attentions"])
        score = compute_rvg(
            model,
            setup["input_ids"],
            setup["pixel_values"],
            setup["response_ids"],
            image_token_id=0,
        )
        assert isinstance(score, float)

    def test_rvg_zero_attention(self):
        vocab_size = 100
        seq_len = 5
        num_layers = 2
        num_heads = 2

        input_ids = torch.tensor([[0, 1, 2]])
        response_ids = torch.tensor([[3, 4]])
        pixel_values = torch.randn(1, 3, 224, 224)

        logits = torch.randn(1, seq_len, vocab_size)

        attn_tensors = []
        for _ in range(num_layers):
            attn = torch.zeros(1, num_heads, seq_len, seq_len)
            attn_tensors.append(attn)

        model = MockModel(logits, tuple(attn_tensors))
        score = compute_rvg(
            model, input_ids, pixel_values, response_ids, image_token_id=0
        )
        assert isinstance(score, float)

    def test_rvg_with_image_tokens(self, setup):
        seq_len = setup["logits"].shape[1]
        model = MockModel(setup["logits"], setup["attentions"])
        score_with = compute_rvg(
            model,
            setup["input_ids"],
            setup["pixel_values"],
            setup["response_ids"],
            image_token_id=0,
        )
        attn_tensors_none = []
        for _ in range(2):
            attn = torch.zeros(1, 2, seq_len, seq_len)
            attn_tensors_none.append(attn)

        model2 = MockModel(setup["logits"], tuple(attn_tensors_none))
        score_without = compute_rvg(
            model2,
            setup["input_ids"],
            setup["pixel_values"],
            setup["response_ids"],
            image_token_id=99,
        )
        assert isinstance(score_with, float)
        assert isinstance(score_without, float)


try:
    from core.IRIS.train import IRISDataset
    TRAIN_AVAILABLE = True
except Exception:
    TRAIN_AVAILABLE = False


@pytest.mark.skipif(not TRAIN_AVAILABLE, reason="train module dependencies not available")
class TestIRISDataset:
    @pytest.fixture
    def processor(self):
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
        return proc

    def test_dpo_dataset_keys(self, processor):
        import torch
        pairs = [{
            "image": None,
            "question": "test question",
            "chosen": torch.tensor([5, 6, 7]),
            "rejected": torch.tensor([8, 9]),
            "pixel_values": torch.randn(3, 224, 224),
            "noisy_pixel_values": torch.randn(3, 224, 224),
            "input_ids": torch.tensor([0, 1, 2, 3]),
        }]
        dataset = IRISDataset(pairs, processor, for_sft=False)
        item = dataset[0]
        expected_keys = {
            "input_ids", "pixel_values", "noisy_pixel_values",
            "chosen_ids", "rejected_ids", "attention_mask",
        }
        assert set(item.keys()) == expected_keys

    def test_sft_dataset_keys(self, processor):
        samples = [{
            "image": torch.randn(3, 336, 336),
            "question": "test question",
            "chosen": "test answer",
        }]
        dataset = IRISDataset(samples, processor, for_sft=True)
        item = dataset[0]
        expected_keys = {"input_ids", "pixel_values", "labels", "attention_mask"}
        assert set(item.keys()) == expected_keys

    def test_dataset_length(self, processor):
        import torch
        pairs = [
            {
                "image": None, "question": "q1",
                "chosen": torch.tensor([1, 2]), "rejected": torch.tensor([3]),
                "pixel_values": torch.randn(3, 224, 224),
                "noisy_pixel_values": torch.randn(3, 224, 224),
                "input_ids": torch.tensor([0, 1]),
            },
            {
                "image": None, "question": "q2",
                "chosen": torch.tensor([4, 5, 6]), "rejected": torch.tensor([7]),
                "pixel_values": torch.randn(3, 224, 224),
                "noisy_pixel_values": torch.randn(3, 224, 224),
                "input_ids": torch.tensor([0, 1, 2]),
            },
        ]
        dataset = IRISDataset(pairs, processor, for_sft=False)
        assert len(dataset) == 2
