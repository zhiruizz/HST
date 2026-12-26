"""Controlled scoring with explicit segment starts, positions and target windows."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Literal, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor
from dlcm_hst.layers import apply_rope, repeat_kv
from dlcm_hst.model import HierarchicalConceptLM
from dlcm_hst.segmentation import (
    ConceptBatch,
    FixedStrideShadowIndexer,
    SegmentationOutput,
    contiguous_segment_ids,
    dlcm_auxiliary_loss,
    global_mean,
    mean_pool_contiguous_segments,
)


PositionPolicy = Literal["start", "center", "end"]
CrossIntervention = Literal["full", "no_concept", "value_shuffle"]


class InterventionError(RuntimeError):
    pass


def _segmentation_from_boundaries(
    model: HierarchicalConceptLM,
    probabilities: Tensor,
    starts: Tensor,
    valid: Tensor,
    boundaries: Tensor,
) -> SegmentationOutput:
    boundaries = (boundaries.bool() | starts) & valid
    segment_ids = contiguous_segment_ids(boundaries, valid)
    g_global = global_mean(probabilities, valid)
    f_global = global_mean(boundaries.to(probabilities.dtype), valid)
    parser = model.parser
    alpha = float(getattr(parser, "alpha", model.cfg.parser_alpha))
    if hasattr(parser, "sharpen"):
        sampling = parser.sharpen(probabilities, alpha)
    else:
        sampling = probabilities
    return SegmentationOutput(
        probabilities=probabilities,
        sampling_probabilities=sampling,
        boundaries=boundaries,
        segment_ids=segment_ids,
        forced_starts=starts,
        g_global=g_global,
        f_global=f_global,
        aux_loss=dlcm_auxiliary_loss(f_global, g_global, model.cfg.parser_target_ratio),
    )


def concept_position_ids(concept_batch: ConceptBatch, policy: PositionPolicy) -> Tensor:
    if policy == "start":
        return concept_batch.start_positions
    if policy == "center":
        return torch.div(
            concept_batch.start_positions + concept_batch.end_positions,
            2,
            rounding_mode="floor",
        )
    if policy == "end":
        return concept_batch.end_positions
    raise InterventionError(f"unknown position policy: {policy}")


@dataclass
class ControlledScore:
    probabilities: Tensor
    boundaries: Tensor
    segment_ids: Tensor
    concept_lengths: Tensor
    concept_start_positions: Tensor
    concept_end_positions: Tensor
    concept_position_ids: Tensor
    nll: Tensor
    target_positions: Tensor
    candidate_log_probs: Tensor | None
    selected_logits: Tensor | None
    raw_concepts: Tensor | None
    reasoned_concepts: Tensor | None
    f: float
    r: float
    concept_count: int
    concept_activation_rms: float
    cross_attention_rms: float


class ControlledHierarchicalEvaluator:
    """Literal production hierarchy with frozen post-hoc interventions."""

    def __init__(
        self,
        model: HierarchicalConceptLM,
        *,
        theta: float,
        cross_chunk_size: int = 128,
        head_chunk_size: int = 64,
    ) -> None:
        if model.training:
            raise InterventionError("controlled evaluation requires model.eval()")
        if model.cfg.visibility_rule != "completed_only":
            raise InterventionError("controlled evaluation requires completed_only visibility")
        if cross_chunk_size <= 0 or head_chunk_size <= 0:
            raise InterventionError("chunk sizes must be positive")
        self.model = model
        self.theta = float(theta)
        self.cross_chunk_size = int(cross_chunk_size)
        self.head_chunk_size = int(head_chunk_size)

    def _segment(
        self,
        token_hidden: Tensor,
        valid: Tensor,
        example_ids: Tensor,
        forced_boundaries: Tensor | None,
    ) -> SegmentationOutput:
        parser = self.model.parser
        if isinstance(parser, FixedStrideShadowIndexer):
            fixed = parser(
                token_hidden,
                valid,
                example_ids,
                deterministic=True,
            )
            probabilities, starts, default = (
                fixed.probabilities,
                fixed.forced_starts,
                fixed.boundaries,
            )
        elif hasattr(parser, "boundary_probabilities"):
            probabilities, starts = parser.boundary_probabilities(token_hidden, valid, example_ids)
            default = probabilities.float() >= self.theta
        else:
            fixed = parser(
                token_hidden,
                valid,
                example_ids,
                deterministic=True,
            )
            probabilities, starts, default = (
                fixed.probabilities,
                fixed.forced_starts,
                fixed.boundaries,
            )
        chosen = (
            default
            if forced_boundaries is None
            else forced_boundaries.to(device=token_hidden.device, dtype=torch.bool)
        )
        if chosen.shape != valid.shape:
            raise InterventionError("forced boundary mask shape mismatch")
        return _segmentation_from_boundaries(self.model, probabilities, starts, valid, chosen)

    def _reason(
        self,
        raw_concepts: Tensor,
        concept_batch: ConceptBatch,
        positions: Tensor,
    ) -> Tensor:
        hidden = self.model.concept_up(raw_concepts) * concept_batch.valid_mask.unsqueeze(-1)
        for block in self.model.concept_transformer:
            hidden = block(hidden, concept_batch.valid_mask, positions)
        hidden = self.model.concept_norm(hidden) * concept_batch.valid_mask.unsqueeze(-1)
        return self.model.smoother(hidden, concept_batch.valid_mask)

    @staticmethod
    def _shuffle_visible_weights(weights: Tensor, visible_counts: Tensor) -> Tensor:
        """Move each key's weight to the cyclically assigned visible value."""

        shuffled = torch.zeros_like(weights)
        # weights: [1, heads, query, concepts]; visible sets are contiguous prefixes.
        for row, count_value in enumerate(visible_counts.tolist()):
            count = int(count_value)
            if count <= 0:
                continue
            if count == 1:
                shuffled[:, :, row, :1] = weights[:, :, row, :1]
            else:
                shuffled[:, :, row, :count] = torch.roll(
                    weights[:, :, row, :count], shifts=1, dims=-1
                )
        return shuffled

    def _cross(
        self,
        token_hidden: Tensor,
        reasoned: Tensor,
        token_positions: Tensor,
        concept_batch: ConceptBatch,
        concept_positions: Tensor,
        valid: Tensor,
        intervention: CrossIntervention,
        history_budget: int | None,
    ) -> Tensor:
        if intervention == "no_concept" or reasoned.size(1) == 0:
            return torch.zeros_like(token_hidden)
        cross = self.model.cross_attention
        batch, token_length, _ = token_hidden.shape
        if batch != 1:
            raise InterventionError("controlled evaluator requires batch size one")
        concept_length = reasoned.size(1)
        keys = (
            cross.k_proj(reasoned)
            .view(batch, concept_length, cross.num_kv_heads, cross.head_dim)
            .transpose(1, 2)
        )
        values = (
            cross.v_proj(reasoned)
            .view(batch, concept_length, cross.num_kv_heads, cross.head_dim)
            .transpose(1, 2)
        )
        keys = cross.k_norm(keys)
        key_cos, key_sin = cross.k_rope(concept_positions, keys.dtype)
        keys = repeat_kv(apply_rope(keys, key_cos, key_sin), cross.num_heads // cross.num_kv_heads)
        values = repeat_kv(values, cross.num_heads // cross.num_kv_heads)
        concept_indices = torch.arange(concept_length, device=token_hidden.device).view(1, 1, -1)
        outputs: list[Tensor] = []
        for start in range(0, token_length, self.cross_chunk_size):
            stop = min(start + self.cross_chunk_size, token_length)
            states = token_hidden[:, start:stop]
            query_positions = token_positions[:, start:stop]
            query = (
                cross.q_proj(states)
                .view(batch, stop - start, cross.num_heads, cross.head_dim)
                .transpose(1, 2)
            )
            query = cross.q_norm(query)
            query_cos, query_sin = cross.q_rope(query_positions, query.dtype)
            query = apply_rope(query, query_cos, query_sin)
            visible = concept_indices < concept_batch.token_to_concept[:, start:stop].unsqueeze(-1)
            visible &= valid[:, start:stop, None] & concept_batch.valid_mask[:, None, :]
            if history_budget is not None:
                if history_budget <= 0:
                    raise InterventionError("history budget must be positive")
                visible &= (
                    query_positions.unsqueeze(-1) - concept_batch.end_positions[:, None, :]
                    <= history_budget
                )
            scores = torch.matmul(query, keys.transpose(-2, -1)) / math.sqrt(cross.head_dim)
            expanded = visible[:, None, :, :]
            floor = -torch.finfo(scores.dtype).max
            weights = torch.softmax(scores.masked_fill(~expanded, floor), dim=-1)
            weights = weights * expanded.to(weights.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(
                torch.finfo(weights.dtype).tiny
            )
            if intervention == "value_shuffle":
                weights = self._shuffle_visible_weights(weights, visible[0].sum(dim=-1))
            elif intervention != "full":
                raise InterventionError(f"unknown cross intervention: {intervention}")
            attended = torch.matmul(weights, values)
            attended = attended.transpose(1, 2).reshape(
                batch, stop - start, cross.num_heads * cross.head_dim
            )
            outputs.append(cross.o_proj(attended) * valid[:, start:stop, None])
        return torch.cat(outputs, dim=1)

    def _losses(
        self,
        decoded: Tensor,
        input_ids: Tensor,
        target_positions: Tensor,
    ) -> Tensor:
        if target_positions.ndim != 1:
            raise InterventionError("target positions must be one-dimensional")
        if target_positions.numel() == 0:
            return torch.empty(0, dtype=torch.float32)
        if int(target_positions.min()) < 1 or int(target_positions.max()) >= input_ids.size(1):
            raise InterventionError("target positions fall outside the causal sequence")
        sources = decoded[0, target_positions - 1]
        targets = input_ids[0, target_positions]
        losses: list[Tensor] = []
        for start in range(0, sources.size(0), self.head_chunk_size):
            stop = min(start + self.head_chunk_size, sources.size(0))
            logits = self.model.lm_head(sources[start:stop]).float()
            losses.append(F.cross_entropy(logits, targets[start:stop], reduction="none").cpu())
        return torch.cat(losses)

    def _selected_logits(self, decoded: Tensor, source_positions: Tensor | None) -> Tensor | None:
        if source_positions is None:
            return None
        if source_positions.ndim != 1 or source_positions.numel() == 0:
            raise InterventionError(
                "selected source positions must be nonempty and one-dimensional"
            )
        if int(source_positions.min()) < 0 or int(source_positions.max()) >= decoded.size(1):
            raise InterventionError("selected source positions are out of range")
        values: list[Tensor] = []
        for start in range(0, source_positions.numel(), self.head_chunk_size):
            selected = source_positions[start : start + self.head_chunk_size]
            values.append(self.model.lm_head(decoded[0, selected]).float().cpu())
        return torch.cat(values, dim=0)

    @torch.inference_mode()
    def score(
        self,
        input_ids: Tensor,
        *,
        example_ids: Tensor | None = None,
        forced_boundaries: Tensor | None = None,
        position_policy: PositionPolicy = "end",
        cross_intervention: CrossIntervention = "full",
        history_budget: int | None = None,
        target_positions: Tensor | Sequence[int] | None = None,
        candidate_token_ids: Sequence[int] | None = None,
        selected_logit_positions: Tensor | Sequence[int] | None = None,
        collect_concepts: bool = False,
    ) -> ControlledScore:
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.ndim != 2 or input_ids.size(0) != 1 or input_ids.size(1) < 1:
            raise InterventionError("input_ids must have nonempty shape [1, length]")
        device = self.model.embedding.weight.device
        input_ids = input_ids.to(device=device, dtype=torch.long)
        if example_ids is None:
            example_ids = torch.zeros_like(input_ids)
        else:
            example_ids = example_ids.to(device=device, dtype=torch.long)
        if example_ids.shape != input_ids.shape:
            raise InterventionError("example_ids must match input_ids")
        valid = torch.ones_like(input_ids, dtype=torch.bool)
        token_positions = torch.arange(input_ids.size(1), device=device).view(1, -1)
        token_hidden = self.model.encode_tokens(input_ids, valid, token_positions)
        segmentation = self._segment(token_hidden, valid, example_ids, forced_boundaries)
        concept_batch = mean_pool_contiguous_segments(
            token_hidden, segmentation, valid, example_ids
        )
        positions = concept_position_ids(concept_batch, position_policy)
        positioned_batch = replace(concept_batch, end_positions=positions)
        reasoned = self._reason(concept_batch.raw_concepts, positioned_batch, positions)
        cross = self._cross(
            token_hidden,
            reasoned,
            token_positions,
            concept_batch,
            positions,
            valid,
            cross_intervention,
            history_budget,
        )
        decoded = token_hidden + cross
        for block in self.model.decoder:
            decoded = block(decoded, valid, token_positions)
        decoded = self.model.final_norm(decoded) * valid.unsqueeze(-1)

        if target_positions is None:
            target_tensor = torch.arange(1, input_ids.size(1), device=device)
        else:
            target_tensor = torch.as_tensor(target_positions, dtype=torch.long, device=device)
        nll = self._losses(decoded, input_ids, target_tensor)
        candidates = None
        if candidate_token_ids is not None:
            ids = torch.as_tensor(candidate_token_ids, dtype=torch.long, device=device)
            if ids.ndim != 1 or ids.numel() == 0:
                raise InterventionError("candidate token IDs must be nonempty and one-dimensional")
            last_logits = self.model.lm_head(decoded[:, -1:]).float().squeeze(0).squeeze(0)
            candidates = F.log_softmax(last_logits, dim=-1)[ids].cpu()
        selected = None
        if selected_logit_positions is not None:
            selected_positions = torch.as_tensor(
                selected_logit_positions, dtype=torch.long, device=device
            )
            selected = self._selected_logits(decoded, selected_positions)

        concept_count = int(concept_batch.valid_mask.sum().item())
        token_count = int(valid.sum().item())
        f_value = concept_count / token_count
        return ControlledScore(
            probabilities=segmentation.probabilities[0].float().cpu(),
            boundaries=segmentation.boundaries[0].cpu(),
            segment_ids=segmentation.segment_ids[0].cpu(),
            concept_lengths=concept_batch.lengths[0].cpu(),
            concept_start_positions=concept_batch.start_positions[0].cpu(),
            concept_end_positions=concept_batch.end_positions[0].cpu(),
            concept_position_ids=positions[0].cpu(),
            nll=nll,
            target_positions=target_tensor.cpu(),
            candidate_log_probs=candidates,
            selected_logits=selected,
            raw_concepts=concept_batch.raw_concepts[0].cpu() if collect_concepts else None,
            reasoned_concepts=reasoned[0].cpu() if collect_concepts else None,
            f=float(f_value),
            r=float(1.0 / f_value),
            concept_count=concept_count,
            concept_activation_rms=float(reasoned.float().pow(2).mean().sqrt().item()),
            cross_attention_rms=float(cross.float().pow(2).mean().sqrt().item()),
        )
