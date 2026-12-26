"""Independent four-stage HST B hierarchy; no historical runtime dependency.

State names match the reference scaffold to permit a future strict initialization
check. Matching names do not establish checkpoint or numerical compatibility.
"""
from dataclasses import dataclass
import math
import torch
from torch import nn
from torch.nn import functional as F
from .config import Architecture
from .policy import AdjacentScorer, forced_starts


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        work = x if x.dtype == torch.float64 else x.float()
        normalized = work * torch.rsqrt(work.square().mean(-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight.to(x.dtype)


def rotate(x, positions, theta):
    # Angles intentionally stay FP32 for BF16/FP32 activation paths.
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    inverse = theta ** (-torch.arange(0, x.shape[-1], 2, device=x.device, dtype=dtype) / x.shape[-1])
    angle = positions.to(dtype)[..., None] * inverse
    cosine, sine = angle.cos().to(x.dtype)[:, None], angle.sin().to(x.dtype)[:, None]
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack([even * cosine - odd * sine, even * sine + odd * cosine], -1).flatten(-2)


def heads(layer, x, count, width):
    return layer(x).reshape(x.shape[0], x.shape[1], count, width).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, dim, nheads, kvheads, width, theta):
        super().__init__()
        self.nheads, self.kvheads, self.width, self.theta = nheads, kvheads, width, theta
        self.q_proj = nn.Linear(dim, nheads * width, bias=False)
        self.k_proj = nn.Linear(dim, kvheads * width, bias=False)
        self.v_proj = nn.Linear(dim, kvheads * width, bias=False)
        self.o_proj = nn.Linear(nheads * width, dim, bias=False)

    def forward(self, x, valid, positions):
        q = rotate(heads(self.q_proj, x, self.nheads, self.width), positions, self.theta)
        k = rotate(heads(self.k_proj, x, self.kvheads, self.width), positions, self.theta)
        v = heads(self.v_proj, x, self.kvheads, self.width)
        k = k.repeat_interleave(self.nheads // self.kvheads, dim=1)
        v = v.repeat_interleave(self.nheads // self.kvheads, dim=1)
        length = x.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=x.device).tril()
        allowed = causal[None, None] & valid[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.)
        out = out.transpose(1, 2).reshape_as(x)
        return self.o_proj(out) * valid[..., None]


class FeedForward(nn.Module):
    def __init__(self, dim, expansion):
        super().__init__()
        self.gate_proj = nn.Linear(dim, expansion, bias=False)
        self.up_proj = nn.Linear(dim, expansion, bias=False)
        self.down_proj = nn.Linear(expansion, dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, dim, expansion, nheads, kvheads, cfg):
        super().__init__()
        self.attn_norm = RMSNorm(dim, cfg.norm_eps)
        self.attn = Attention(dim, nheads, kvheads, cfg.head_dim, cfg.rope_theta)
        self.ffn_norm = RMSNorm(dim, cfg.norm_eps)
        self.ffn = FeedForward(dim, expansion)

    def forward(self, x, valid, positions):
        x = x + self.attn(self.attn_norm(x), valid, positions)
        return x + self.ffn(self.ffn_norm(x)) * valid[..., None]


@dataclass
class Concepts:
    values: torch.Tensor
    valid: torch.Tensor
    ends: torch.Tensor
    token_ids: torch.Tensor
    lengths: torch.Tensor


def pool(hidden, actions, valid, examples):
    starts = forced_starts(valid, examples)
    if bool((starts & ~actions).any()) or bool((actions & ~valid).any()):
        raise ValueError("INVALID_SEGMENT_BOUNDARIES")
    ids = actions.long().cumsum(-1) - 1
    ids = ids.masked_fill(~valid, -1)
    count = int((ids.max(-1).values + 1).max())
    if count == 0:
        raise ValueError("NO_VALID_CONCEPTS")
    safe = ids.clamp_min(0)
    # Pool in FP32 for BF16/FP32 activations; double reference is explicit.
    dtype = torch.float64 if hidden.dtype == torch.float64 else torch.float32
    sums = torch.zeros(hidden.shape[0], count, hidden.shape[-1], dtype=dtype, device=hidden.device)
    sums.scatter_add_(1, safe[..., None].expand_as(hidden), hidden.to(dtype) * valid[..., None])
    lengths = torch.zeros(hidden.shape[0], count, dtype=torch.long, device=hidden.device)
    lengths.scatter_add_(1, safe, valid.long())
    mask = lengths > 0
    values = (sums / lengths.clamp_min(1)[..., None]).to(hidden.dtype) * mask[..., None]
    positions = torch.arange(hidden.shape[1], device=hidden.device).expand_as(valid)
    ends = torch.zeros_like(lengths)
    ends.scatter_reduce_(1, safe, positions * valid, reduce="amax", include_self=True)
    return Concepts(values, mask, ends, ids, lengths)


class Smoother(nn.Module):
    def __init__(self, dim, cfg):
        super().__init__()
        self.norm = RMSNorm(dim, cfg.norm_eps)
        self.weight = nn.Parameter(torch.tensor([0., .025, .025])[:, None].expand(3, dim).clone())

    def forward(self, x, valid):
        z, out = self.norm(x), torch.zeros_like(x)
        # Slicing instead of padding handles one-concept inputs without length changes.
        for lag in range(min(3, x.shape[1])):
            contribution = z[:, :x.shape[1] - lag] * valid[:, :x.shape[1] - lag, None]
            out = out + F.pad(contribution * self.weight[lag].to(x.dtype), (0, 0, lag, 0))
        return (x + out) * valid[..., None]


class CrossAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.q_proj = nn.Linear(cfg.token_dim, cfg.token_dim, bias=False)
        self.k_proj = nn.Linear(cfg.concept_dim, cfg.token_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.concept_dim, cfg.token_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.token_dim, cfg.token_dim, bias=False)
        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)

    def forward(self, tokens, concepts, packed, valid, positions):
        c = self.cfg
        q = rotate(self.q_norm(heads(self.q_proj, tokens, c.token_heads, c.head_dim)), positions, c.rope_theta)
        k = rotate(self.k_norm(heads(self.k_proj, concepts, c.token_kv_heads, c.head_dim)), packed.ends, c.rope_theta)
        v = heads(self.v_proj, concepts, c.token_kv_heads, c.head_dim)
        k = k.repeat_interleave(c.token_heads // c.token_kv_heads, dim=1)
        v = v.repeat_interleave(c.token_heads // c.token_kv_heads, dim=1)
        visible = (torch.arange(concepts.shape[1], device=tokens.device)[None, None] < packed.token_ids[..., None])
        visible = visible & valid[..., None] & packed.valid[:, None]
        scores = q @ k.transpose(-1, -2) / math.sqrt(c.head_dim)
        allowed = visible[:, None]
        weights = scores.masked_fill(~allowed, -torch.finfo(scores.dtype).max).softmax(-1) * allowed
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
        result = (weights @ v).transpose(1, 2).reshape_as(tokens)
        return self.o_proj(result) * valid[..., None]


@dataclass
class Output:
    ce: torch.Tensor
    rate: torch.Tensor
    logp: torch.Tensor
    actions: torch.Tensor
    q: torch.Tensor
    logits: torch.Tensor | None
    concepts: Concepts


class HST(nn.Module):
    def __init__(self, cfg: Architecture, *, scorer_dtype=torch.float64):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.token_dim)
        token_block = lambda: Block(cfg.token_dim, cfg.token_ffn_dim, cfg.token_heads, cfg.token_kv_heads, cfg)
        self.encoder = nn.ModuleList([token_block() for _ in range(cfg.encoder_layers)])
        self.parser = AdjacentScorer(cfg.token_dim, cfg.indexer_dim, dtype=scorer_dtype)
        self.concept_up = nn.Linear(cfg.token_dim, cfg.concept_dim, bias=False)
        self.concept_transformer = nn.ModuleList([
            Block(cfg.concept_dim, cfg.concept_ffn_dim, cfg.concept_heads, cfg.concept_kv_heads, cfg)
            for _ in range(cfg.concept_layers)])
        self.concept_norm = RMSNorm(cfg.concept_dim, cfg.norm_eps)
        self.smoother = Smoother(cfg.concept_dim, cfg)
        self.cross_attention = CrossAttention(cfg)
        self.decoder = nn.ModuleList([token_block() for _ in range(cfg.decoder_layers)])
        self.final_norm = RMSNorm(cfg.token_dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.token_dim, cfg.vocab_size, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.lm_head.weight = self.embedding.weight

    def forward(self, input_ids, *, valid=None, examples=None, generator=None,
                actions=None, return_logits=False, loss_chunk=128, activation_dtype=None):
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] > self.cfg.max_seq_len:
            raise ValueError("MICROBATCH_ONE_AND_SEQUENCE_CAP_REQUIRED")
        if loss_chunk < 1:
            raise ValueError("INVALID_LOSS_CHUNK")
        valid = torch.ones_like(input_ids, dtype=torch.bool) if valid is None else valid
        examples = torch.zeros_like(input_ids) if examples is None else examples
        if valid.shape != input_ids.shape or not bool(valid[:, 1:].any()):
            raise ValueError("NO_VALID_NEXT_TOKEN_TARGET")
        if valid.dtype != torch.bool or not bool(valid[:, 0].all()) or bool((~valid[:, :-1] & valid[:, 1:]).any()):
            raise ValueError("FORWARD_REQUIRES_CONTIGUOUS_VALID_PREFIX")
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)[None]
        h = self.embedding(input_ids)
        if activation_dtype is not None:
            h = h.to(activation_dtype)
        for block in self.encoder:
            h = block(h, valid, positions)
        policy = self.parser(h, valid, examples)
        if actions is None:
            actions = policy.sample(generator)
        replay = self.parser(h.detach(), valid, examples)
        if not torch.equal(policy.q.detach(), replay.q.detach()) or not torch.equal(policy.z.detach(), replay.z.detach()):
            raise RuntimeError("SAMPLER_SCORE_REPLAY_MISMATCH")
        logp = replay.score(actions)
        packed = pool(h, actions, valid, examples)
        concepts = self.concept_up(packed.values) * packed.valid[..., None]
        for block in self.concept_transformer:
            concepts = block(concepts, packed.valid, packed.ends)
        concepts = self.smoother(self.concept_norm(concepts) * packed.valid[..., None], packed.valid)
        decoded = h + self.cross_attention(h, concepts, packed, valid, positions)
        for block in self.decoder:
            decoded = block(decoded, valid, positions)
        decoded = self.final_norm(decoded) * valid[..., None]
        pieces = []
        for begin in range(0, input_ids.shape[1] - 1, loss_chunk):
            end = min(input_ids.shape[1] - 1, begin + loss_chunk)
            projected = self.lm_head(decoded[:, begin:end])
            with torch.autocast(device_type=projected.device.type, enabled=False):
                token_loss = F.cross_entropy(projected.double().flatten(0, 1),
                                             input_ids[:, begin + 1:end + 1].flatten(), reduction="none")
                pieces.append((token_loss * valid[:, begin + 1:end + 1].flatten()).sum())
        ce = torch.stack(pieces).sum() / valid[:, 1:].sum()
        logits = self.lm_head(decoded) if return_logits else None
        return Output(ce, policy.rate_loss(actions), logp, actions, policy.q, logits, packed)
