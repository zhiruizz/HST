from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _differentiable_all_reduce_sum(value: Tensor) -> Tensor:
    if not dist.is_available() or not dist.is_initialized():
        return value
    # torch.distributed.nn provides an autograd-aware collective. Import lazily
    # so single-process unit tests do not depend on distributed initialization.
    from torch.distributed.nn.functional import all_reduce

    return all_reduce(value, op=dist.ReduceOp.SUM)


def global_mean(values: Tensor, valid_mask: Tensor) -> Tensor:
    numerator = (values * valid_mask.to(values.dtype)).sum()
    denominator = valid_mask.sum().to(values.dtype)
    numerator = _differentiable_all_reduce_sum(numerator)
    denominator = _differentiable_all_reduce_sum(denominator)
    return numerator / denominator.clamp_min(1.0)


def dlcm_auxiliary_loss(f_global: Tensor, g_global: Tensor, target_ratio: float) -> Tensor:
    """DLCM paper Eq. 10, without algebraic rewriting."""

    ratio = torch.as_tensor(target_ratio, device=g_global.device, dtype=g_global.dtype)
    return ratio / (ratio - 1.0) * (
        (ratio - 1.0) * f_global * g_global + (1.0 - f_global) * (1.0 - g_global)
    ) - 1.0


def forced_example_starts(valid_mask: Tensor, example_ids: Tensor) -> Tensor:
    if valid_mask.shape != example_ids.shape:
        raise ValueError("valid_mask and example_ids must have identical shape")
    starts = torch.zeros_like(valid_mask)
    starts[:, 0] = valid_mask[:, 0]
    if valid_mask.size(1) > 1:
        changed = example_ids[:, 1:] != example_ids[:, :-1]
        starts[:, 1:] = valid_mask[:, 1:] & (~valid_mask[:, :-1] | changed)
    return starts


def contiguous_segment_ids(boundaries: Tensor, valid_mask: Tensor) -> Tensor:
    if boundaries.dtype != torch.bool:
        boundaries = boundaries.bool()
    ids = boundaries.long().cumsum(dim=-1) - 1
    return torch.where(valid_mask, ids, torch.full_like(ids, -1))


@dataclass
class SegmentationOutput:
    probabilities: Tensor
    sampling_probabilities: Tensor
    boundaries: Tensor
    segment_ids: Tensor
    forced_starts: Tensor
    g_global: Tensor
    f_global: Tensor
    aux_loss: Tensor
    # Shadow controls retain the HST indexer's stochastic/deterministic hard
    # decisions for its original rate objective while exposing a different
    # boundary vector to pooling. Ordinary parsers leave these fields unset.
    shadow_boundaries: Tensor | None = None
    actual_f_global: Tensor | None = None


class SegmentationPolicy(nn.Module, ABC):
    @abstractmethod
    def forward(
        self,
        hidden_states: Tensor,
        valid_mask: Tensor,
        example_ids: Tensor,
        *,
        deterministic: bool,
        generator: torch.Generator | None = None,
    ) -> SegmentationOutput:
        raise NotImplementedError


class BoundaryScorer(SegmentationPolicy, ABC):
    """Shared Global Parser pipeline with a replaceable Eq. 6 scorer only."""

    def __init__(self, alpha: float, target_ratio: float) -> None:
        super().__init__()
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = float(alpha)
        self.target_ratio = float(target_ratio)

    @staticmethod
    def sharpen(probabilities: Tensor, alpha: float) -> Tensor:
        # The paper names temperature sharpening but does not define the exact
        # transform. Logit-temperature sharpening is the frozen project choice.
        eps = torch.finfo(probabilities.dtype).eps
        clipped = probabilities.clamp(eps, 1.0 - eps)
        return torch.sigmoid(torch.logit(clipped) / alpha)

    @abstractmethod
    def boundary_probabilities(
        self,
        hidden_states: Tensor,
        valid_mask: Tensor,
        example_ids: Tensor,
    ) -> tuple[Tensor, Tensor]:
        raise NotImplementedError

    def forward(
        self,
        hidden_states: Tensor,
        valid_mask: Tensor,
        example_ids: Tensor,
        *,
        deterministic: bool,
        generator: torch.Generator | None = None,
    ) -> SegmentationOutput:
        probabilities, starts = self.boundary_probabilities(hidden_states, valid_mask, example_ids)
        sampling_probabilities = self.sharpen(probabilities, self.alpha)
        sampling_probabilities = torch.where(starts, torch.ones_like(sampling_probabilities), sampling_probabilities)
        sampling_probabilities = torch.where(valid_mask, sampling_probabilities, torch.zeros_like(sampling_probabilities))
        if deterministic:
            # The native diagnostic threshold is intentionally literal. The
            # separately frozen DLCM-R4-Cal threshold is applied only by the
            # external deterministic calibration protocol.
            boundaries = probabilities >= 0.5
        else:
            random_values = torch.rand(
                sampling_probabilities.shape,
                device=sampling_probabilities.device,
                dtype=sampling_probabilities.dtype,
                generator=generator,
            )
            boundaries = random_values < sampling_probabilities
        boundaries = (boundaries | starts) & valid_mask
        segment_ids = contiguous_segment_ids(boundaries, valid_mask)
        g_global = global_mean(probabilities, valid_mask)
        f_global = global_mean(boundaries.to(probabilities.dtype), valid_mask)
        aux_loss = dlcm_auxiliary_loss(f_global, g_global, self.target_ratio)
        return SegmentationOutput(
            probabilities=probabilities,
            sampling_probabilities=sampling_probabilities,
            boundaries=boundaries,
            segment_ids=segment_ids,
            forced_starts=starts,
            g_global=g_global,
            f_global=f_global,
            aux_loss=aux_loss,
        )


class DLCMEq6Scorer(BoundaryScorer):
    """Unchanged DLCM paper Eq. 5--6 cosine scorer."""

    def __init__(self, token_dim: int, d_scan: int, alpha: float, target_ratio: float) -> None:
        super().__init__(alpha=alpha, target_ratio=target_ratio)
        self.q_proj = nn.Linear(token_dim, d_scan, bias=False)
        self.k_proj = nn.Linear(token_dim, d_scan, bias=False)

    def boundary_probabilities(
        self,
        hidden_states: Tensor,
        valid_mask: Tensor,
        example_ids: Tensor,
    ) -> tuple[Tensor, Tensor]:
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        probabilities = torch.zeros(hidden_states.shape[:2], device=hidden_states.device, dtype=hidden_states.dtype)
        if hidden_states.size(1) > 1:
            cosine = F.cosine_similarity(q[:, :-1].float(), k[:, 1:].float(), dim=-1).to(hidden_states.dtype)
            probabilities[:, 1:] = (1.0 - cosine) / 2.0
        starts = forced_example_starts(valid_mask, example_ids)
        probabilities = torch.where(starts, torch.ones_like(probabilities), probabilities)
        probabilities = torch.where(valid_mask, probabilities, torch.zeros_like(probabilities))
        return probabilities, starts


class HSTIndexerScorer(BoundaryScorer):
    """Adjacent-state learned scorer replacing DLCM Eq. 6 and nothing else."""

    def __init__(
        self,
        token_dim: int,
        indexer_dim: int,
        alpha: float,
        target_ratio: float,
    ) -> None:
        super().__init__(alpha=alpha, target_ratio=target_ratio)
        self.token_dim = int(token_dim)
        self.indexer_dim = int(indexer_dim)
        self.input_proj = nn.Linear(3 * token_dim, indexer_dim, bias=True)
        self.output_proj = nn.Linear(indexer_dim, 1, bias=True)

    def raw_probabilities(self, hidden_states: Tensor) -> Tensor:
        previous = torch.zeros_like(hidden_states)
        previous[:, 1:] = hidden_states[:, :-1]
        features = torch.cat((hidden_states, previous, hidden_states - previous), dim=-1)
        logits = self.output_proj(F.silu(self.input_proj(features))).squeeze(-1)
        return torch.sigmoid(logits)

    def boundary_probabilities(
        self,
        hidden_states: Tensor,
        valid_mask: Tensor,
        example_ids: Tensor,
    ) -> tuple[Tensor, Tensor]:
        probabilities = self.raw_probabilities(hidden_states)
        starts = forced_example_starts(valid_mask, example_ids)
        probabilities = torch.where(starts, torch.ones_like(probabilities), probabilities)
        probabilities = torch.where(valid_mask, probabilities, torch.zeros_like(probabilities))
        return probabilities, starts


def fixed_stride_boundaries(
    valid_mask: Tensor,
    example_ids: Tensor,
    *,
    stride: int,
) -> tuple[Tensor, Tensor]:
    """Start fixed-width groups within each legal contiguous valid region."""

    if stride <= 0:
        raise ValueError("stride must be positive")
    starts = forced_example_starts(valid_mask, example_ids)
    valid_rank = valid_mask.long().cumsum(dim=-1) - 1
    start_rank = torch.where(starts, valid_rank, torch.zeros_like(valid_rank))
    active_start_rank = torch.cummax(start_rank, dim=-1).values
    offsets = valid_rank - active_start_rank
    boundaries = valid_mask & (offsets.remainder(stride) == 0)
    return boundaries & valid_mask, starts


class FixedStrideShadowIndexer(HSTIndexerScorer):
    """HST-identical shadow indexer whose scores cannot place concepts.

    ``super().forward`` preserves the exact HST probability, sharpening,
    Bernoulli draw, global-rate objective, RNG consumption, and gradient path.
    Only the boundary/segment tensors exposed to pooling are replaced by the
    deterministic fixed-stride policy.
    """

    def __init__(
        self,
        token_dim: int,
        indexer_dim: int,
        alpha: float,
        target_ratio: float,
        stride: int,
    ) -> None:
        super().__init__(
            token_dim=token_dim,
            indexer_dim=indexer_dim,
            alpha=alpha,
            target_ratio=target_ratio,
        )
        if stride <= 0:
            raise ValueError("stride must be positive")
        self.stride = int(stride)

    def forward(
        self,
        hidden_states: Tensor,
        valid_mask: Tensor,
        example_ids: Tensor,
        *,
        deterministic: bool,
        generator: torch.Generator | None = None,
    ) -> SegmentationOutput:
        shadow = super().forward(
            hidden_states,
            valid_mask,
            example_ids,
            deterministic=deterministic,
            generator=generator,
        )
        boundaries, starts = fixed_stride_boundaries(
            valid_mask,
            example_ids,
            stride=self.stride,
        )
        segment_ids = contiguous_segment_ids(boundaries, valid_mask)
        actual_f = global_mean(boundaries.to(shadow.probabilities.dtype), valid_mask)
        return SegmentationOutput(
            probabilities=shadow.probabilities,
            sampling_probabilities=shadow.sampling_probabilities,
            boundaries=boundaries,
            segment_ids=segment_ids,
            forced_starts=starts,
            g_global=shadow.g_global,
            f_global=shadow.f_global,
            aux_loss=shadow.aux_loss,
            shadow_boundaries=shadow.boundaries,
            actual_f_global=actual_f,
        )


class FixedStrideParser(SegmentationPolicy):
    """Deterministic contiguous fixed-width control with document resets.

    This parser has no trainable state.  A segment begins at every packed
    example transition and every ``stride`` valid tokens relative to that
    example start, so no segment can cross a document boundary.
    """

    def __init__(self, stride: int, target_ratio: float) -> None:
        super().__init__()
        if stride <= 0:
            raise ValueError("stride must be positive")
        self.stride = int(stride)
        self.target_ratio = float(target_ratio)

    def forward(
        self,
        hidden_states: Tensor,
        valid_mask: Tensor,
        example_ids: Tensor,
        *,
        deterministic: bool,
        generator: torch.Generator | None = None,
    ) -> SegmentationOutput:
        del deterministic, generator
        starts = forced_example_starts(valid_mask, example_ids)
        boundaries = torch.zeros_like(valid_mask)
        for batch_index in range(valid_mask.size(0)):
            valid_count = int(valid_mask[batch_index].sum().item())
            if valid_count == 0:
                continue
            example_starts = starts[batch_index, :valid_count].nonzero(
                as_tuple=False
            ).flatten().tolist()
            endpoints = example_starts[1:] + [valid_count]
            for start, stop in zip(example_starts, endpoints, strict=True):
                boundaries[batch_index, start:stop:self.stride] = True
        boundaries = (boundaries | starts) & valid_mask
        probabilities = boundaries.to(hidden_states.dtype)
        segment_ids = contiguous_segment_ids(boundaries, valid_mask)
        g_global = global_mean(probabilities, valid_mask)
        f_global = global_mean(probabilities, valid_mask)
        return SegmentationOutput(
            probabilities=probabilities,
            sampling_probabilities=probabilities,
            boundaries=boundaries,
            segment_ids=segment_ids,
            forced_starts=starts,
            g_global=g_global,
            f_global=f_global,
            aux_loss=dlcm_auxiliary_loss(f_global, g_global, self.target_ratio),
        )


# Source compatibility for the frozen DLCM implementation and checkpoints.
DLCMGlobalParser = DLCMEq6Scorer


@dataclass
class ConceptBatch:
    raw_concepts: Tensor
    valid_mask: Tensor
    start_positions: Tensor
    end_positions: Tensor
    example_ids: Tensor
    token_to_concept: Tensor
    lengths: Tensor


def mean_pool_contiguous_segments(
    hidden_states: Tensor,
    segmentation: SegmentationOutput,
    valid_mask: Tensor,
    example_ids: Tensor,
) -> ConceptBatch:
    """Paper Eq. 7 raw mean pooling with FP32 accumulation.

    Boundaries are required at every example transition. This assertion makes a
    cross-example pooling regression fail loudly instead of silently merging data.
    """

    batch, length, dim = hidden_states.shape
    starts = forced_example_starts(valid_mask, example_ids)
    if torch.any(starts & ~segmentation.boundaries):
        raise ValueError("a segment would cross an example boundary")

    token_to_concept = torch.where(
        valid_mask,
        segmentation.segment_ids,
        torch.full_like(segmentation.segment_ids, -1),
    )
    concepts_per_row = torch.where(
        valid_mask.any(dim=1),
        token_to_concept.max(dim=1).values + 1,
        torch.zeros(batch, dtype=torch.long, device=hidden_states.device),
    )
    max_concepts = int(concepts_per_row.max().item())
    if max_concepts == 0:
        empty_values = hidden_states.new_zeros((batch, 0, dim))
        empty_longs = torch.zeros((batch, 0), dtype=torch.long, device=hidden_states.device)
        return ConceptBatch(
            raw_concepts=empty_values,
            valid_mask=torch.zeros((batch, 0), dtype=torch.bool, device=hidden_states.device),
            start_positions=empty_longs,
            end_positions=empty_longs.clone(),
            example_ids=empty_longs.clone(),
            token_to_concept=token_to_concept,
            lengths=empty_longs.clone(),
        )

    safe_ids = token_to_concept.clamp_min(0)
    expanded_ids = safe_ids.unsqueeze(-1).expand(-1, -1, dim)
    valid_values = valid_mask.unsqueeze(-1)
    # Eq. 7 is accumulated in FP32 in one vectorized reduction. This avoids one
    # GPU launch per concept while preserving contiguous segment membership.
    sums = torch.zeros((batch, max_concepts, dim), dtype=torch.float32, device=hidden_states.device)
    sums.scatter_add_(1, expanded_ids, hidden_states.float() * valid_values)
    lengths = torch.zeros((batch, max_concepts), dtype=torch.long, device=hidden_states.device)
    lengths.scatter_add_(1, safe_ids, valid_mask.long())
    concept_mask = torch.arange(max_concepts, device=hidden_states.device).unsqueeze(0) < concepts_per_row.unsqueeze(1)
    raw = (sums / lengths.clamp_min(1).unsqueeze(-1)).to(hidden_states.dtype)
    raw = raw * concept_mask.unsqueeze(-1)

    positions = torch.arange(length, device=hidden_states.device).unsqueeze(0).expand(batch, -1)
    start_positions = torch.full(
        (batch, max_concepts), length, dtype=torch.long, device=hidden_states.device
    )
    start_positions.scatter_reduce_(
        1,
        safe_ids,
        torch.where(valid_mask, positions, torch.full_like(positions, length)),
        reduce="amin",
        include_self=True,
    )
    end_positions = torch.zeros((batch, max_concepts), dtype=torch.long, device=hidden_states.device)
    end_positions.scatter_reduce_(
        1,
        safe_ids,
        torch.where(valid_mask, positions, torch.zeros_like(positions)),
        reduce="amax",
        include_self=True,
    )
    start_positions = torch.where(concept_mask, start_positions, torch.zeros_like(start_positions))
    end_positions = torch.where(concept_mask, end_positions, torch.zeros_like(end_positions))
    concept_examples = example_ids.gather(1, start_positions.clamp_max(length - 1))
    concept_examples = torch.where(concept_mask, concept_examples, torch.full_like(concept_examples, -1))

    # Every member of a pooled concept must share the example id recorded at its
    # first token. This remains a loud invariant even in the vectorized path.
    member_examples = concept_examples.gather(1, safe_ids)
    if torch.any(valid_mask & (member_examples != example_ids)):
        raise ValueError("mean pooling crossed an example boundary")

    return ConceptBatch(
        raw_concepts=raw,
        valid_mask=concept_mask,
        start_positions=start_positions,
        end_positions=end_positions,
        example_ids=concept_examples,
        token_to_concept=token_to_concept,
        lengths=lengths,
    )
