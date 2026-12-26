"""Evaluate native, random or fixed grouping with frozen model weights."""

from dataclasses import replace
import numpy as np
import torch

from dlcm_hst.efficient_eval import MemoryEfficientConceptEvaluator
from dlcm_hst.segmentation import contiguous_segment_ids, dlcm_auxiliary_loss, global_mean
from .policies import bernoulli, fixed_four, own_passthrough


class PolicyEvaluator(MemoryEfficientConceptEvaluator):
    def __init__(self, model, *, theta, policy, context_id, seed=None, rate=None, **kwargs):
        super().__init__(model, theta=theta, **kwargs)
        if policy not in ("own", "bernoulli", "fixed4"):
            raise ValueError("Unknown frozen policy")
        self.policy = policy
        self.context_id = str(context_id)
        self.seed = seed
        self.rate = rate

    def _segmentation(self, hidden, valid, examples):
        original = super()._segmentation(hidden, valid, examples)
        v = valid.detach().cpu().numpy()
        ex = examples.detach().cpu().numpy()
        if self.policy == "own":
            chosen = own_passthrough(original.boundaries.detach().cpu().numpy(), ex, v)
        elif self.policy == "bernoulli":
            if self.seed is None or self.rate is None:
                raise ValueError("Frozen seed/rate required")
            chosen = bernoulli(ex, v, [self.context_id], self.seed, self.rate)
        else:
            chosen = fixed_four(ex, v)
        boundaries = torch.from_numpy(np.asarray(chosen, dtype=bool)).to(valid.device)
        if torch.any(boundaries & ~valid) or torch.any(original.forced_starts & ~boundaries):
            raise ValueError("Override violated forced/padding invariants")
        # Probabilities, scorer execution, smoothing and all downstream math stay
        # on the historical path. f is diagnostic here; no loss/gradient is used.
        f = global_mean(boundaries.to(original.probabilities.dtype), valid)
        return replace(
            original,
            boundaries=boundaries,
            segment_ids=contiguous_segment_ids(boundaries, valid),
            f_global=f,
            aux_loss=dlcm_auxiliary_loss(f, original.g_global, self.model.parser.target_ratio),
        )


def raw_scores(model, hidden, valid, examples):
    if hasattr(model.parser, "core"):
        return model.parser.core.raw_probabilities(hidden, valid, examples)
    if hasattr(model.parser, "raw_probabilities"):
        return model.parser.raw_probabilities(hidden)
    raise ValueError("This raw-score entry is for frozen B/C only")
