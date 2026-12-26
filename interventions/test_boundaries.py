"""Compare segmentation policies and relocate a cut in a synthetic sequence."""

import torch

from dlcm_hst import HierarchicalConceptLM, ModelConfig
from .controlled import ControlledHierarchicalEvaluator
from .replacement import PolicyEvaluator


def tiny_model():
    torch.manual_seed(3)
    cfg = ModelConfig(
        vocab_size=32,
        max_seq_len=16,
        token_dim=16,
        concept_dim=24,
        token_heads=2,
        token_kv_heads=1,
        concept_heads=3,
        concept_kv_heads=1,
        cross_heads=2,
        cross_kv_heads=1,
        head_dim=8,
        token_ffn_dim=32,
        concept_ffn_dim=48,
        encoder_layers=1,
        concept_layers=1,
        decoder_layers=1,
        d_scan=4,
    )
    return HierarchicalConceptLM(cfg).eval()


def test_policy_masks_and_native_replay():
    model = tiny_model()
    ids = torch.arange(16)
    examples = torch.tensor([[0] * 6 + [1] * 10])

    def run(policy):
        evaluator = PolicyEvaluator(
            model, theta=0.5, policy=policy, context_id="example", seed=31, rate=0.25
        )
        return evaluator.score(ids, example_ids=examples)

    fixed = run("fixed4")
    assert fixed.boundaries.flatten().nonzero().flatten().tolist() == [0, 4, 6, 10, 14]
    random = run("bernoulli")
    assert random.boundaries.flatten()[[0, 6]].all()
    assert torch.equal(random.boundaries, run("bernoulli").boundaries)
    native = run("own")
    control = ControlledHierarchicalEvaluator(model, theta=0.5)
    result = control.score(ids, example_ids=examples)
    assert torch.equal(native.boundaries.flatten(), result.boundaries.flatten())


def test_swap_preserves_count_and_targets():
    evaluator = ControlledHierarchicalEvaluator(tiny_model(), theta=0.5)
    tokens = torch.arange(16)

    # Swap lengths [2, 4] to [4, 2] between the fixed starts 4 and 10.
    def score(cut):
        starts = torch.zeros((1, 16), dtype=torch.bool)
        starts[0, [0, 4, cut, 10, 13]] = True
        return evaluator.score(
            tokens, forced_boundaries=starts, target_positions=[11, 12, 13, 14, 15]
        )

    a, b = score(6), score(8)
    assert a.concept_count == b.concept_count == 5
    assert torch.equal(a.target_positions, b.target_positions)
    assert a.concept_lengths.tolist() == [4, 2, 4, 3, 3]
    assert b.concept_lengths.tolist() == [4, 4, 2, 3, 3]
    assert torch.isfinite(a.nll).all() and torch.isfinite(b.nll).all()
