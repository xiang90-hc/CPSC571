"""Analytic tests: these verify mathematics, not Qwen's scientific outcomes."""
import pytest
import torch

from spatial_ig.attribution import grad_x_delta, patch_delta, segment_ig, signed_topk


class LinearScorer:
    device = torch.device("cpu")

    def score(self, h, context):
        return (h * context).sum()


class PolynomialScorer:
    device = torch.device("cpu")

    def score(self, h, context):
        return (h**3).sum() + 0.7 * h[0, 0] * h[1, 0]


def test_linear_ig_matches_exact_attribution_and_completeness():
    h0 = torch.tensor([[1.0, -2.0], [0.0, 3.0]])
    h1 = torch.tensor([[2.0, 2.0], [-4.0, 4.0]])
    weights = torch.tensor([[2.0, -1.0], [3.0, 4.0]])
    expected = ((h1 - h0) * weights).sum(-1)
    result = segment_ig(LinearScorer(), h0, h1, weights, steps=3, max_steps=3, rtol=1e-6, atol=1e-6)
    assert torch.allclose(result["scores"], expected)
    assert result["passed"]
    assert result["abs_error"] < 1e-6
    assert torch.allclose(grad_x_delta(LinearScorer(), h0, h1, weights), expected)


def test_nonlinear_midpoint_converges_and_retries():
    h0, h1 = torch.zeros(2, 2), torch.tensor([[1.0, -0.4], [0.5, 0.8]])
    result = segment_ig(PolynomialScorer(), h0, h1, None, steps=1, max_steps=128, rtol=1e-3, atol=1e-5)
    assert result["steps"] == 128
    assert result["gradient_evaluations"] == 129
    assert result["passed"]
    assert result["abs_error"] < 1e-3
    # First-order approximation misses cubic changes at a zero baseline.
    assert float(grad_x_delta(PolynomialScorer(), h0, h1, None).abs().sum()) == 0.0


def test_completeness_failure_is_reported():
    result = segment_ig(PolynomialScorer(), torch.zeros(2, 1), torch.ones(2, 1), None,
                        steps=1, max_steps=1, rtol=0, atol=1e-6)
    assert not result["passed"]
    assert result["abs_error"] > 0.1


def test_zero_delta_completeness_uses_absolute_error():
    h = torch.tensor([[1.0], [2.0]])
    result = segment_ig(PolynomialScorer(), h, h, None, steps=2, max_steps=2)
    assert result["rel_error"] is None
    assert result["passed"]
    assert result["abs_error"] == 0
    assert torch.equal(result["scores"], torch.zeros(2))


def test_patch_none_all_and_selected():
    h0, h1 = torch.zeros(3, 2), torch.arange(6, dtype=torch.float32).reshape(3, 2)
    weights = torch.tensor([[1.0, -2.0], [3.0, 4.0], [-1.0, 1.0]])
    scorer = LinearScorer()
    assert patch_delta(scorer, h0, h1, weights, []) == 0
    assert patch_delta(scorer, h0, h1, weights, [0, 1, 2]) == float(scorer.score(h1, weights) - scorer.score(h0, weights))
    assert patch_delta(scorer, h0, h1, weights, [1]) == float((h1[1] * weights[1]).sum())
    with pytest.raises(ValueError):
        patch_delta(scorer, h0, h1, weights, [1, 1])


def test_signed_selection_preserves_negative_contributions_and_stable_ties():
    score = torch.tensor([2.0, -4.0, 2.0, 1.0])
    assert signed_topk(score, 2, "raise").tolist() == [0, 2]
    assert signed_topk(score, 2, "lower").tolist() == [1, 3]
    assert signed_topk(score, 0, "raise").numel() == 0
    with pytest.raises(ValueError):
        signed_topk(score, 5, "raise")


def test_tiny_qwen_injection_matches_normal_forward_and_skips_vision():
    """Exercise the real pinned architecture using tiny random weights on CPU.

    No pretrained tokenizer/model is downloaded. This verifies the injection
    mechanism and MRoPE equivalence, not the quality of 3B predictions.
    """
    transformers = pytest.importorskip("transformers")
    if transformers.__version__ != "4.57.1":
        pytest.skip("Tiny integration test requires pinned transformers==4.57.1")
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    from spatial_ig.model import PromptContext, QwenScorer

    torch.manual_seed(7)
    cfg = Qwen2_5_VLConfig(
        text_config={"vocab_size": 100, "hidden_size": 32, "intermediate_size": 64,
                     "num_hidden_layers": 2, "num_attention_heads": 4,
                     "num_key_value_heads": 2, "max_position_embeddings": 128,
                     "rope_scaling": {"rope_type": "default", "mrope_section": [2, 1, 1]}},
        vision_config={"depth": 2, "hidden_size": 32, "intermediate_size": 64,
                       "num_heads": 4, "out_hidden_size": 32, "patch_size": 14,
                       "temporal_patch_size": 2, "spatial_merge_size": 2,
                       "window_size": 56, "fullatt_block_indexes": [1]},
        image_token_id=90, video_token_id=89, vision_start_token_id=91,
        vision_end_token_id=92,
    )
    model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    model.requires_grad_(False)
    scorer = QwenScorer.__new__(QwenScorer)
    scorer.model = model
    scorer.device = torch.device("cpu")
    scorer.dtype = torch.float32
    scorer.math_sdpa = False
    scorer.n_tokens = 4
    scorer.hidden_size = 32
    scorer.answer_ids = [5, 6]
    ids = torch.tensor([[1, 91, 90, 90, 90, 90, 92, 2, 3]])
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids),
              "image_grid_thw": torch.tensor([[1, 4, 4]]),
              "pixel_values": torch.randn(16, 3 * 2 * 14 * 14)}
    with torch.no_grad():
        h = model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"])[0]
        embeddings = model.get_input_embeddings()(ids)
        position_ids, _ = model.model.get_rope_index(
            ids, inputs["image_grid_thw"], attention_mask=inputs["attention_mask"])
    context = PromptContext(inputs, embeddings, ids == 90, position_ids, "test", "unused")
    normal = scorer.normal_score(context)

    def unexpected_vision(*args):
        raise AssertionError("Feature injection should not rerun the vision encoder")

    hook = model.visual.register_forward_pre_hook(unexpected_vision)
    try:
        point = h.detach().clone().requires_grad_(True)
        injected = scorer.score(point, context)
        assert float(injected.detach()) == pytest.approx(normal, abs=1e-6, rel=1e-5)
        (gradient,) = torch.autograd.grad(injected, point)
        assert torch.isfinite(gradient).all()
        assert float(gradient.abs().sum()) > 0
    finally:
        hook.remove()
