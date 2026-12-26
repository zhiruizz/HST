"""One-block local causal Transformer boundary scorer."""

from dataclasses import dataclass, fields
import math
import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(128))
        self.eps = 1e-6

    def forward(self, x):
        scale = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return (x.float() * scale).to(x.dtype) * self.weight


@dataclass
class IndexerCache:
    keys: torch.Tensor
    values: torch.Tensor
    valid: torch.Tensor
    regions: torch.Tensor
    region_counter: torch.Tensor
    last_valid: torch.Tensor
    last_sample: torch.Tensor
    last_example: torch.Tensor
    offset: int

    def state_dict(self):
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_state_dict(cls, state):
        return cls(**state)


class LocalTransformerIndexer(nn.Module):
    width = 128
    heads = 4
    head_dim = 32
    window = 128
    tile = 32

    def __init__(self, token_dim=896):
        super().__init__()
        if token_dim != 896:
            raise ValueError("V1 fixes d=896; no width search")
        self.input_proj = nn.Linear(token_dim, 128, bias=False)
        self.attn_norm = RMSNorm()
        self.ffn_norm = RMSNorm()
        self.q_proj = nn.Linear(128, 128, bias=False)
        self.k_proj = nn.Linear(128, 128, bias=False)
        self.v_proj = nn.Linear(128, 128, bias=False)
        self.o_proj = nn.Linear(128, 128, bias=False)
        self.ffn_in = nn.Linear(128, 256, bias=False)
        self.ffn_out = nn.Linear(256, 128, bias=False)
        self.output_proj = nn.Linear(128, 1, bias=True)
        # Compute angles in FP32 even when this module is converted to BF16.
        self.theta = 10000.0
        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @staticmethod
    def _regions(valid, samples, last_valid=None, last_sample=None, counter=None):
        b, l = valid.shape
        if l == 0:
            raise ValueError("Empty chunks are unsupported")
        starts = torch.zeros_like(valid)
        starts[:, 0] = (
            valid[:, 0]
            if last_valid is None
            else valid[:, 0] & ((~last_valid) | (samples[:, 0] != last_sample))
        )
        starts[:, 1:] = valid[:, 1:] & ((~valid[:, :-1]) | (samples[:, 1:] != samples[:, :-1]))
        ids = starts.long().cumsum(-1)
        if counter is not None:
            ids = ids + counter[:, None]
        last = ids[:, -1]
        return ids.masked_fill(~valid, -1), last

    @staticmethod
    def _forced(valid, examples, samples, last_valid=None, last_example=None, last_sample=None):
        starts = torch.zeros_like(valid)
        starts[:, 0] = (
            valid[:, 0]
            if last_valid is None
            else valid[:, 0]
            & ((~last_valid) | (examples[:, 0] != last_example) | (samples[:, 0] != last_sample))
        )
        starts[:, 1:] = valid[:, 1:] & (
            (~valid[:, :-1])
            | (examples[:, 1:] != examples[:, :-1])
            | (samples[:, 1:] != samples[:, :-1])
        )
        return starts

    def _rope(self, x, positions):
        inv = 1 / (
            self.theta ** (torch.arange(0, 32, 2, device=x.device, dtype=torch.float32) / 32)
        )
        angles = positions.float().unsqueeze(-1) * inv
        cos = angles.cos().to(x.dtype).unsqueeze(1)
        sin = angles.sin().to(x.dtype).unsqueeze(1)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2)

    def _project(self, h, valid, positions):
        x = self.input_proj(h) * valid.unsqueeze(-1)
        z = self.attn_norm(x)
        b, l, _ = z.shape
        project = lambda layer: layer(z).view(b, l, 4, 32).transpose(1, 2)
        return (
            x,
            self._rope(project(self.q_proj), positions),
            self._rope(project(self.k_proj), positions),
            project(self.v_proj),
        )

    @staticmethod
    def _attention(q, k, v, allowed):
        # Explicit FP32 operands alone do not defeat an enclosing autocast region.
        # The frozen contract requires FP32 scores, softmax AND weighted reduction.
        with torch.autocast(device_type=q.device.type, enabled=False):
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(32)
            allowed = allowed[:, None]
            weights = torch.softmax(
                scores.masked_fill(~allowed, -torch.finfo(torch.float32).max), -1
            )
            weights = weights * allowed
            weights = weights / weights.sum(-1, keepdim=True).clamp_min(
                torch.finfo(torch.float32).tiny
            )
            return torch.matmul(weights, v.float()).to(q.dtype)

    def _finish(self, x, attended, valid):
        out = attended.transpose(1, 2).reshape(x.shape[0], x.shape[1], 128)
        y = x + self.o_proj(out)
        y = y + self.ffn_out(torch.nn.functional.silu(self.ffn_in(self.ffn_norm(y))))
        return torch.sigmoid(self.output_proj(y).squeeze(-1))

    @staticmethod
    def _inputs(h, valid, examples, samples, positions, offset=0):
        if h.ndim != 3 or h.shape[-1] != 896 or valid.shape != h.shape[:2]:
            raise ValueError("Scorer shape mismatch")
        valid = valid.bool()
        b, l = valid.shape
        if l == 0:
            raise ValueError("Empty sequence")
        samples = torch.zeros_like(valid, dtype=torch.long) if samples is None else samples
        examples = torch.zeros_like(valid, dtype=torch.long) if examples is None else examples
        if samples.shape != valid.shape or examples.shape != valid.shape:
            raise ValueError("ID shape mismatch")
        if positions is None:
            positions = torch.arange(offset, offset + l, device=h.device).view(1, -1).expand(b, -1)
        if positions.shape != valid.shape:
            raise ValueError("Position shape mismatch")
        return valid, examples, samples, positions

    def raw_probabilities(
        self, h, valid, example_ids=None, sample_ids=None, position_ids=None, reference=False
    ):
        valid, examples, samples, positions = self._inputs(
            h, valid, example_ids, sample_ids, position_ids
        )
        regions, _ = self._regions(valid, samples)
        x, q, k, v = self._project(h, valid, positions)
        length = h.shape[1]
        parts = []
        step = 1 if reference else self.tile
        for start in range(0, length, step):
            stop = min(start + step, length)
            left = max(0, start - 127)
            qi = torch.arange(start, stop, device=h.device)
            ki = torch.arange(left, stop, device=h.device)
            band = (qi[:, None] >= ki[None, :]) & (qi[:, None] - ki[None, :] < 128)
            allowed = band[None] & valid[:, start:stop, None] & valid[:, None, left:stop]
            allowed &= regions[:, start:stop, None] == regions[:, None, left:stop]
            parts.append(
                self._attention(
                    q[:, :, start:stop], k[:, :, left:stop], v[:, :, left:stop], allowed
                )
            )
        return self._finish(x, torch.cat(parts, 2), valid)

    def boundary_probabilities(
        self, h, valid, example_ids, sample_ids=None, position_ids=None, reference=False
    ):
        valid, examples, samples, positions = self._inputs(
            h, valid, example_ids, sample_ids, position_ids
        )
        raw = self.raw_probabilities(h, valid, examples, samples, positions, reference)
        starts = self._forced(valid, examples, samples)
        return (
            torch.where(
                valid, torch.where(starts, torch.ones_like(raw), raw), torch.zeros_like(raw)
            ),
            starts,
        )

    @torch.no_grad()
    def stream_probabilities(
        self, h, valid, example_ids=None, sample_ids=None, position_ids=None, cache=None
    ):
        if self.training:
            raise RuntimeError("Streaming cache is inference-only")
        offset = 0 if cache is None else cache.offset
        valid, examples, samples, positions = self._inputs(
            h, valid, example_ids, sample_ids, position_ids, offset
        )
        old_len = 0 if cache is None else cache.keys.shape[2]
        if cache is not None and (cache.keys.shape[0] != h.shape[0] or old_len > 127):
            raise ValueError("Invalid cache")
        regions, counter = self._regions(
            valid,
            samples,
            None if cache is None else cache.last_valid,
            None if cache is None else cache.last_sample,
            None if cache is None else cache.region_counter,
        )
        starts = self._forced(
            valid,
            examples,
            samples,
            None if cache is None else cache.last_valid,
            None if cache is None else cache.last_example,
            None if cache is None else cache.last_sample,
        )
        x, q, k, v = self._project(h, valid, positions)
        key_valid = valid
        key_regions = regions
        if cache is not None:
            k = torch.cat((cache.keys, k), 2)
            v = torch.cat((cache.values, v), 2)
            key_valid = torch.cat((cache.valid, valid), 1)
            key_regions = torch.cat((cache.regions, regions), 1)
        length = h.shape[1]
        parts = []
        for start in range(0, length, self.tile):
            stop = min(start + self.tile, length)
            left = max(0, old_len + start - 127)
            right = old_len + stop
            qi = torch.arange(old_len + start, old_len + stop, device=h.device)
            ki = torch.arange(left, right, device=h.device)
            band = (qi[:, None] >= ki[None, :]) & (qi[:, None] - ki[None, :] < 128)
            allowed = band[None] & valid[:, start:stop, None] & key_valid[:, None, left:right]
            allowed &= regions[:, start:stop, None] == key_regions[:, None, left:right]
            parts.append(
                self._attention(
                    q[:, :, start:stop], k[:, :, left:right], v[:, :, left:right], allowed
                )
            )
        raw = self._finish(x, torch.cat(parts, 2), valid)
        probabilities = torch.where(
            valid, torch.where(starts, torch.ones_like(raw), raw), torch.zeros_like(raw)
        )
        new = IndexerCache(
            k[:, :, -127:].detach().clone(),
            v[:, :, -127:].detach().clone(),
            key_valid[:, -127:].clone(),
            key_regions[:, -127:].clone(),
            counter.clone(),
            valid[:, -1].clone(),
            samples[:, -1].clone(),
            examples[:, -1].clone(),
            offset + length,
        )
        return probabilities, starts, new
