"""Explicit arm loader. Existing evaluation loaders must not guess C from A's config."""

import torch


def build_arm(arm, base_config, shared_state, parser_state=None, stage1=False):

    from dlcm_hst.config import ModelConfig
    from dlcm_hst.model import HierarchicalConceptLM
    from dlcm_hst.segmentation import BoundaryScorer, HSTIndexerScorer
    from dlcm_hst.layers import init_module
    from indexer import LocalTransformerIndexer

    if arm not in ("A", "B", "C"):
        raise ValueError("Unknown arm")
    cfg = ModelConfig(**{**base_config, "parser_type": "dlcm"})
    cfg.validate()
    model = HierarchicalConceptLM(cfg)

    class TransformerBoundaryScorer(BoundaryScorer):
        def __init__(self):
            super().__init__(alpha=0.7, target_ratio=4)
            self.core = LocalTransformerIndexer()

        def boundary_probabilities(self, h, valid, examples):
            return self.core.boundary_probabilities(h, valid, examples)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)  # One preregistered Stage-1 scorer initialization role.
        if arm == "B":
            model.parser = HSTIndexerScorer(896, 43, 0.7, 4)
            model.parser.apply(lambda m: init_module(m, 0.02))
        elif arm == "C":
            model.parser = TransformerBoundaryScorer()
    expected = {name for name in model.state_dict() if not name.startswith("parser.")}
    if set(shared_state) != expected:
        raise ValueError("Shared-scaffold key identity mismatch")
    missing, extra = model.load_state_dict(shared_state, strict=False)
    if extra or set(missing) != {name for name in model.state_dict() if name.startswith("parser.")}:
        raise ValueError("Shared-scaffold loading mismatch")
    if not stage1 or arm == "A":
        if parser_state is None:
            raise ValueError("Formal arm requires its exact authorized parser initialization")
        model.parser.load_state_dict(parser_state, strict=True)
    elif parser_state is not None:
        raise ValueError("B/C Stage-1 must not load old distilled scorer weights")
    model = model.to(dtype=torch.bfloat16)
    if stage1:
        if arm == "A":
            raise ValueError("A has no teacher Stage-1")
        model.eval()
        model.requires_grad_(False)
        model.parser.requires_grad_(True)
    return model
