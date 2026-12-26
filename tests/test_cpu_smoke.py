import torch

from dlcm_hst.config import ModelConfig
from dlcm_hst.model import HierarchicalConceptLM
from indexer import LocalTransformerIndexer
from model_factory import build_arm
from teacher import block1_targets, distribution_kl


def tiny_config():
    return ModelConfig(
        vocab_size=64,
        token_dim=896,
        token_ffn_dim=256,
        token_heads=14,
        token_kv_heads=7,
        head_dim=64,
        encoder_layers=1,
        decoder_layers=1,
        concept_dim=1024,
        concept_ffn_dim=256,
        concept_heads=16,
        concept_kv_heads=8,
        concept_layers=1,
        cross_heads=14,
        cross_kv_heads=7,
    )


def test_public_modules_import_and_tiny_model_forward_cpu():
    torch.manual_seed(7)
    model = HierarchicalConceptLM(tiny_config()).eval()
    ids = torch.randint(0, 64, (1, 8))
    valid = torch.ones_like(ids, dtype=torch.bool)
    examples = torch.zeros_like(ids)
    with torch.inference_mode():
        output = model(
            ids, labels=ids, attention_mask=valid, example_ids=examples, return_logits=True
        )
    assert output.logits.shape == (1, 8, 64)
    assert torch.isfinite(output.logits).all()


def test_local_scorer_teacher_targets_and_alignment_loss_cpu():
    torch.manual_seed(11)
    scorer = LocalTransformerIndexer().eval()
    hidden = torch.randn(1, 12, 896)
    valid = torch.ones(1, 12, dtype=torch.bool)
    examples = torch.zeros(1, 12, dtype=torch.long)
    scores, starts = scorer.boundary_probabilities(hidden, valid, examples)
    target, mask, _ = block1_targets(hidden, valid, examples)
    loss = distribution_kl(scores, target, mask)
    assert scores.shape == target.shape == (1, 12)
    assert starts[0, 0]
    assert torch.isfinite(loss)


def test_three_arms_share_backbone_and_produce_finite_logits():
    torch.manual_seed(1)
    cfg = tiny_config()
    base = HierarchicalConceptLM(cfg)
    ids = torch.arange(8).unsqueeze(0)
    for arm in "ABC":
        model = build_arm(
            arm,
            cfg.to_dict(),
            base.shared_state_dict(),
            parser_state=base.parser.state_dict() if arm == "A" else None,
            stage1=arm != "A",
        ).eval()
        torch.testing.assert_close(model.embedding.weight, base.embedding.weight.bfloat16())
        with torch.no_grad():
            output = model(ids, labels=ids, return_logits=True)
        assert output.logits.shape == (1, 8, 64)
        assert torch.isfinite(output.logits).all()
