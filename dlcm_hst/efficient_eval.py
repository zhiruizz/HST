from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from .layers import apply_rope, repeat_kv
from .model import HierarchicalConceptLM
from .segmentation import (
    FixedStrideShadowIndexer,
    SegmentationOutput,
    contiguous_segment_ids,
    dlcm_auxiliary_loss,
    global_mean,
    mean_pool_contiguous_segments,
)


@dataclass
class EfficientScore:
    probabilities: Tensor
    boundaries: Tensor
    nll: Tensor
    scored_mask: Tensor
    target_tokens: Tensor
    logits: Tensor | None
    concept_lengths: Tensor
    concept_end_positions: Tensor


class MemoryEfficientConceptEvaluator:
    """Exact full-state DLCM/HST evaluation with only dense cross/head chunking.

    Token and concept self-attention, parser execution, segment finalization,
    concept reasoning, smoothing, and decoder self-attention remain monolithic.
    Only token-to-concept query rows and vocabulary projection rows are chunked;
    these operations have no recurrent state and therefore preserve the frozen
    model's discrete parser behavior exactly.
    """

    def __init__(
        self,
        model: HierarchicalConceptLM,
        *,
        theta: float,
        cross_chunk_size: int = 256,
        head_chunk_size: int = 128,
    ) -> None:
        if model.training:
            raise ValueError("evaluation requires model.eval()")
        if model.cfg.visibility_rule != "completed_only":
            raise ValueError("final evaluation is frozen to completed_only visibility")
        if cross_chunk_size <= 0 or head_chunk_size <= 0:
            raise ValueError("chunk sizes must be positive")
        self.model = model
        self.theta = float(theta)
        self.cross_chunk_size = int(cross_chunk_size)
        self.head_chunk_size = int(head_chunk_size)

    def _segmentation(
        self,
        token_hidden: Tensor,
        valid: Tensor,
        example_ids: Tensor,
    ) -> SegmentationOutput:
        if isinstance(self.model.parser, FixedStrideShadowIndexer):
            return self.model.parser(
                token_hidden,
                valid,
                example_ids,
                deterministic=True,
            )
        probabilities, starts = self.model.parser.boundary_probabilities(
            token_hidden, valid, example_ids
        )
        boundaries = (probabilities.float() >= self.theta) | starts
        boundaries = boundaries & valid
        segment_ids = contiguous_segment_ids(boundaries, valid)
        g_global = global_mean(probabilities, valid)
        f_global = global_mean(boundaries.to(probabilities.dtype), valid)
        return SegmentationOutput(
            probabilities=probabilities,
            sampling_probabilities=self.model.parser.sharpen(
                probabilities, self.model.parser.alpha
            ),
            boundaries=boundaries,
            segment_ids=segment_ids,
            forced_starts=starts,
            g_global=g_global,
            f_global=f_global,
            aux_loss=dlcm_auxiliary_loss(
                f_global, g_global, self.model.parser.target_ratio
            ),
        )

    def _chunked_cross_attention(
        self,
        token_hidden: Tensor,
        reasoned_concepts: Tensor,
        positions: Tensor,
        concept_batch: object,
        valid: Tensor,
        history_budget: int | None,
    ) -> Tensor:
        cross = self.model.cross_attention
        batch, token_length, _ = token_hidden.shape
        if batch != 1:
            raise ValueError("final evaluator requires batch size one")
        concept_length = reasoned_concepts.size(1)
        if concept_length == 0:
            return torch.zeros_like(token_hidden)

        keys = cross.k_proj(reasoned_concepts).view(
            batch, concept_length, cross.num_kv_heads, cross.head_dim
        ).transpose(1, 2)
        values = cross.v_proj(reasoned_concepts).view(
            batch, concept_length, cross.num_kv_heads, cross.head_dim
        ).transpose(1, 2)
        keys = cross.k_norm(keys)
        key_cos, key_sin = cross.k_rope(concept_batch.end_positions, keys.dtype)
        keys = apply_rope(keys, key_cos, key_sin)
        keys = repeat_kv(keys, cross.num_heads // cross.num_kv_heads)
        values = repeat_kv(values, cross.num_heads // cross.num_kv_heads)

        outputs: list[Tensor] = []
        concept_indices = torch.arange(concept_length, device=token_hidden.device).view(
            1, 1, -1
        )
        for start in range(0, token_length, self.cross_chunk_size):
            stop = min(token_length, start + self.cross_chunk_size)
            states = token_hidden[:, start:stop]
            query_positions = positions[:, start:stop]
            q = cross.q_proj(states).view(
                batch, stop - start, cross.num_heads, cross.head_dim
            ).transpose(1, 2)
            q = cross.q_norm(q)
            query_cos, query_sin = cross.q_rope(query_positions, q.dtype)
            q = apply_rope(q, query_cos, query_sin)

            visible = concept_indices < concept_batch.token_to_concept[
                :, start:stop
            ].unsqueeze(-1)
            visible = visible & valid[:, start:stop, None] & concept_batch.valid_mask[
                :, None, :
            ]
            if history_budget is not None:
                if history_budget <= 0:
                    raise ValueError("history budget must be positive")
                visible = visible & (
                    query_positions.unsqueeze(-1)
                    - concept_batch.end_positions[:, None, :]
                    <= history_budget
                )

            scores = torch.matmul(q, keys.transpose(-2, -1)) / math.sqrt(
                cross.head_dim
            )
            expanded = visible[:, None, :, :]
            floor = -torch.finfo(scores.dtype).max
            weights = torch.softmax(scores.masked_fill(~expanded, floor), dim=-1)
            weights = weights * expanded.to(weights.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(
                torch.finfo(weights.dtype).tiny
            )
            attended = torch.matmul(weights, values)
            attended = attended.transpose(1, 2).reshape(
                batch, stop - start, cross.num_heads * cross.head_dim
            )
            outputs.append(cross.o_proj(attended) * valid[:, start:stop, None])
        return torch.cat(outputs, dim=1)

    def _chunked_head(
        self,
        decoded: Tensor,
        input_ids: Tensor,
        valid: Tensor,
        collect_logits: bool,
    ) -> tuple[Tensor, Tensor | None]:
        losses: list[Tensor] = []
        logits_out: list[Tensor] = []
        for start in range(0, decoded.size(1), self.head_chunk_size):
            stop = min(decoded.size(1), start + self.head_chunk_size)
            logits = self.model.lm_head(decoded[:, start:stop]).float()
            available = min(stop, input_ids.size(1) - 1) - start
            if available > 0:
                targets = input_ids[:, start + 1 : start + 1 + available]
                losses.append(
                    F.cross_entropy(
                        logits[:, :available].reshape(-1, logits.size(-1)),
                        targets.reshape(-1),
                        reduction="none",
                    )
                )
            if collect_logits:
                logits_out.append(logits.cpu())
        return (
            torch.cat(losses).cpu(),
            torch.cat(logits_out, dim=1).squeeze(0) if collect_logits else None,
        )

    @torch.inference_mode()
    def score(
        self,
        input_ids: Tensor,
        *,
        example_ids: Tensor | None = None,
        history_budget: int | None = None,
        collect_logits: bool = False,
    ) -> EfficientScore:
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.ndim != 2 or input_ids.size(0) != 1:
            raise ValueError("input_ids must have shape [1, length]")
        device = self.model.embedding.weight.device
        input_ids = input_ids.to(device=device, dtype=torch.long)
        if example_ids is None:
            example_ids = torch.zeros_like(input_ids)
        else:
            example_ids = example_ids.to(device=device, dtype=torch.long)
        if example_ids.shape != input_ids.shape:
            raise ValueError("example_ids must match input_ids")
        valid = torch.ones_like(input_ids, dtype=torch.bool)
        positions = torch.arange(input_ids.size(1), device=device).view(1, -1)

        token_hidden = self.model.encode_tokens(input_ids, valid, positions)
        segmentation = self._segmentation(token_hidden, valid, example_ids)
        concept_batch = mean_pool_contiguous_segments(
            token_hidden, segmentation, valid, example_ids
        )
        concepts = self.model.concept_up(concept_batch.raw_concepts)
        concepts = concepts * concept_batch.valid_mask.unsqueeze(-1)
        reasoned = self.model.reason_over_concepts(concepts, concept_batch)
        cross = self._chunked_cross_attention(
            token_hidden,
            reasoned,
            positions,
            concept_batch,
            valid,
            history_budget,
        )
        decoded = token_hidden + cross
        for block in self.model.decoder:
            decoded = block(decoded, valid, positions)
        decoded = self.model.final_norm(decoded) * valid.unsqueeze(-1)
        nll, logits = self._chunked_head(
            decoded, input_ids, valid, collect_logits
        )
        return EfficientScore(
            probabilities=segmentation.probabilities.squeeze(0).cpu(),
            boundaries=segmentation.boundaries.squeeze(0).cpu(),
            nll=nll,
            scored_mask=torch.ones_like(nll, dtype=torch.bool),
            target_tokens=input_ids[0, 1:].cpu(),
            logits=logits,
            concept_lengths=concept_batch.lengths.squeeze(0).cpu(),
            concept_end_positions=concept_batch.end_positions.squeeze(0).cpu(),
        )
