"""Nominal Bernoulli policy with explicit precision and no legacy imports."""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F


def forced_starts(valid, examples):
    if valid.dtype != torch.bool or valid.shape != examples.shape or valid.ndim != 2:
        raise ValueError("INVALID_POLICY_MASK")
    if valid.shape[1] == 0:
        raise ValueError("EMPTY_SEQUENCE")
    prior_valid = F.pad(valid[:, :-1], (1, 0), value=False)
    prior_examples = F.pad(examples[:, :-1], (1, 0), value=-1)
    return valid & (~prior_valid | (examples != prior_examples))


def log_probability(z, actions, valid, forced):
    if z.shape != actions.shape or valid.shape != z.shape or forced.shape != z.shape:
        raise ValueError("POLICY_SHAPE_MISMATCH")
    if any(m.dtype != torch.bool for m in (actions, valid, forced)):
        raise ValueError("POLICY_MASK_DTYPE")
    if bool((forced & ~valid).any()) or bool((forced & ~actions).any()) or bool((actions & ~valid).any()):
        raise ValueError("INVALID_FORCED_OR_PADDING_ACTION")
    if not bool(torch.isfinite(z).all()):
        raise FloatingPointError("NONFINITE_POLICY_LOGIT")
    # Index before evaluation: forced/padding can never add a score derivative.
    choose = valid & ~forced
    zz, aa = z[choose], actions[choose]
    return (-F.softplus(torch.where(aa, -zz, zz))).sum()


@dataclass
class Policy:
    p: torch.Tensor
    z: torch.Tensor
    q: torch.Tensor
    forced: torch.Tensor
    valid: torch.Tensor

    def sample(self, generator=None, *, uniforms=None):
        if uniforms is None:
            uniforms = torch.rand(self.q.shape, dtype=torch.float64,
                                  device=self.q.device, generator=generator)
        if uniforms.shape != self.q.shape or uniforms.dtype != torch.float64:
            raise ValueError("FP64_UNIFORM_SHAPE_REQUIRED")
        if not bool(torch.isfinite(uniforms).all()) or bool(((uniforms < 0) | (uniforms >= 1)).any()):
            raise ValueError("UNIFORM_OUT_OF_RANGE")
        return ((uniforms < self.q.detach()) | self.forced) & self.valid

    def score(self, actions):
        return log_probability(self.z, actions, self.valid, self.forced)

    def rate_loss(self, actions):
        denominator = self.valid.sum().clamp_min(1)
        f = (actions.to(self.p.dtype) * self.valid).sum() / denominator
        g = (self.p * self.valid).sum() / denominator
        return (4 / 3) * (3 * f * g + (1 - f) * (1 - g)) - 1


class AdjacentScorer(nn.Module):
    def __init__(self, token_dim, width, *, dtype=torch.float64, alpha=.7, epsilon=1 / 128):
        super().__init__()
        if dtype not in (torch.float32, torch.float64) or alpha != .7 or epsilon != 1 / 128:
            raise ValueError("UNSUPPORTED_PRECISION_OR_POLICY")
        self.input_proj = nn.Linear(3 * token_dim, width, dtype=dtype)
        self.output_proj = nn.Linear(width, 1, dtype=dtype)
        self.alpha, self.epsilon = alpha, epsilon

    def forward(self, hidden, valid, examples):
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            h = hidden.to(self.input_proj.weight.dtype)
            previous = F.pad(h[:, :-1], (0, 0, 1, 0))
            features = torch.cat([h, previous, h - previous], dim=-1)
            raw = self.output_proj(F.silu(self.input_proj(features))).squeeze(-1)
            if not bool(torch.isfinite(raw).all()):
                raise FloatingPointError("NONFINITE_SCORER")
            starts = forced_starts(valid, examples)
            p = torch.where(starts, torch.ones_like(raw), raw.sigmoid()) * valid
            limit = math.log((1 - self.epsilon) / self.epsilon)
            z = raw.clamp(-limit, limit) / self.alpha
            q = torch.where(starts, torch.ones_like(z), z.sigmoid()) * valid
            return Policy(p, z, q, starts, valid)
