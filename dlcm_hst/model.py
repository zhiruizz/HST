from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .config import ModelConfig, VisibilityRule
from .layers import RMSNorm, RotaryEmbedding, TransformerBlock, apply_rope, init_module, repeat_kv
from .segmentation import (
    ConceptBatch,
    DLCMGlobalParser,
    FixedStrideShadowIndexer,
    FixedStrideParser,
    HSTIndexerScorer,
    SegmentationOutput,
    global_mean,
    mean_pool_contiguous_segments,
)


class CausalConceptSmoother(nn.Module):
    """Parameter-light causal depthwise smoothing over adjacent concepts.

    The paper specifies S but not its internals. This residual depthwise FIR
    module is an explicit project choice: it mixes only the current and previous
    concepts, contains kernel_size * concept_dim parameters, and is identical for
    DLCM and HST.
    """

    def __init__(self, dim: int, kernel_size: int, norm_eps: float) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.norm = RMSNorm(dim, norm_eps)
        self.weight = nn.Parameter(torch.zeros(kernel_size, dim))
        with torch.no_grad():
            # Begin close to identity while giving the past taps a small nonzero
            # signal. No future tap exists.
            if kernel_size > 1:
                self.weight[1:].fill_(0.05 / (kernel_size - 1))

    def forward(self, concepts: Tensor, valid_mask: Tensor) -> Tensor:
        normalized = self.norm(concepts)
        mixed = torch.zeros_like(concepts)
        for lag in range(self.kernel_size):
            if lag == 0:
                shifted = normalized
                shifted_valid = valid_mask
            else:
                shifted = F.pad(normalized[:, :-lag], (0, 0, lag, 0))
                shifted_valid = F.pad(valid_mask[:, :-lag], (lag, 0), value=False)
            mixed = mixed + shifted * shifted_valid.unsqueeze(-1) * self.weight[lag]
        return (concepts + mixed) * valid_mask.unsqueeze(-1)


class TokenToConceptCrossAttention(nn.Module):
    """Exact L x M token-to-concept attention from paper Eqs. 12--14 and 16."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.num_heads = cfg.cross_heads
        self.num_kv_heads = cfg.cross_kv_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.token_dim, cfg.cross_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.concept_dim, cfg.cross_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.concept_dim, cfg.cross_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.cross_heads * cfg.head_dim, cfg.token_dim, bias=False)
        # Eq. 16: RMSNorm is applied independently in the shared head space.
        self.q_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, cfg.norm_eps)
        self.q_rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)
        self.k_rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)

    @staticmethod
    def visibility_mask(
        concept_batch: ConceptBatch,
        token_valid_mask: Tensor,
        rule: VisibilityRule,
    ) -> Tensor:
        _, token_length = token_valid_mask.shape
        concept_length = concept_batch.valid_mask.size(1)
        concept_indices = torch.arange(concept_length, device=token_valid_mask.device).view(1, 1, concept_length)
        if rule == "paper_literal_reference":
            # Paper Section 3.5.2: j(t) = sum_{i=1}^t b_i. With zero-based
            # indices, token t can see concept indices <= its current concept.
            visible = concept_indices <= concept_batch.token_to_concept.unsqueeze(-1)
        elif rule == "completed_only":
            # Authoritative one-concept causal shift: b_t starts concept j(t),
            # so a zero-based concept index m is visible exactly when m < j(t).
            # This deliberately excludes the complete pooled representation of
            # the token's current concept, including its not-yet-seen suffix.
            visible = concept_indices < concept_batch.token_to_concept.unsqueeze(-1)
        else:
            raise ValueError(f"unknown visibility rule: {rule}")
        return visible & token_valid_mask[:, :, None] & concept_batch.valid_mask[:, None, :]

    def forward(
        self,
        token_states: Tensor,
        concepts: Tensor,
        token_position_ids: Tensor,
        concept_batch: ConceptBatch,
        token_valid_mask: Tensor,
        rule: VisibilityRule,
    ) -> tuple[Tensor, Tensor]:
        batch, token_length, _ = token_states.shape
        concept_length = concepts.size(1)
        q = self.q_proj(token_states).view(batch, token_length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(concepts).view(batch, concept_length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(concepts).view(batch, concept_length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q_cos, q_sin = self.q_rope(token_position_ids, q.dtype)
        k_cos, k_sin = self.k_rope(concept_batch.end_positions, k.dtype)
        q = apply_rope(q, q_cos, q_sin)
        k = apply_rope(k, k_cos, k_sin)
        groups = self.num_heads // self.num_kv_heads
        k = repeat_kv(k, groups)
        v = repeat_kv(v, groups)

        visible = self.visibility_mask(concept_batch, token_valid_mask, rule)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        expanded_mask = visible[:, None, :, :]
        # An explicit normalized masked softmax makes the empty-row behavior
        # auditable: rows with no completed concept produce exactly zero.
        floor = -torch.finfo(scores.dtype).max
        weights = torch.softmax(scores.masked_fill(~expanded_mask, floor), dim=-1)
        weights = weights * expanded_mask.to(weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
        attended = torch.matmul(weights, v)
        attended = attended.transpose(1, 2).reshape(batch, token_length, self.num_heads * self.head_dim)
        output = self.o_proj(attended) * token_valid_mask.unsqueeze(-1)
        rows_with_visible_concept = visible.any(dim=-1)
        return output, rows_with_visible_concept


@dataclass
class ModelOutput:
    loss: Tensor | None
    ce_loss: Tensor | None
    auxiliary_loss: Tensor
    total_loss: Tensor | None
    logits: Tensor | None
    segmentation: SegmentationOutput
    concept_batch: ConceptBatch
    rows_with_visible_concept: Tensor
    deterministic_hard_f: Tensor
    cross_attention_rms: Tensor


class HierarchicalConceptLM(nn.Module):
    """Mandatory four-stage DLCM hierarchy with a replaceable parser policy."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.token_dim)
        self.encoder = nn.ModuleList(
            [
                TransformerBlock(
                    dim=cfg.token_dim,
                    ffn_dim=cfg.token_ffn_dim,
                    num_heads=cfg.token_heads,
                    num_kv_heads=cfg.token_kv_heads,
                    head_dim=cfg.head_dim,
                    norm_eps=cfg.norm_eps,
                    rope_theta=cfg.rope_theta,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.encoder_layers)
            ]
        )
        if cfg.parser_type == "dlcm":
            self.parser = DLCMGlobalParser(
                token_dim=cfg.token_dim,
                d_scan=cfg.d_scan,
                alpha=cfg.parser_alpha,
                target_ratio=cfg.parser_target_ratio,
            )
        elif cfg.parser_type == "hst_indexer":
            self.parser = HSTIndexerScorer(
                token_dim=cfg.token_dim,
                indexer_dim=cfg.hst_indexer_dim,
                alpha=cfg.parser_alpha,
                target_ratio=cfg.parser_target_ratio,
            )
        elif cfg.parser_type == "fixed_r4":
            self.parser = FixedStrideParser(
                stride=cfg.fixed_stride,
                target_ratio=cfg.parser_target_ratio,
            )
        elif cfg.parser_type == "fixed_r4_shadow_indexer":
            self.parser = FixedStrideShadowIndexer(
                token_dim=cfg.token_dim,
                indexer_dim=cfg.hst_indexer_dim,
                alpha=cfg.parser_alpha,
                target_ratio=cfg.parser_target_ratio,
                stride=cfg.fixed_stride,
            )
        else:
            raise ValueError(f"unsupported parser type: {cfg.parser_type}")
        self.concept_up = nn.Linear(cfg.token_dim, cfg.concept_dim, bias=False)
        self.concept_transformer = nn.ModuleList(
            [
                TransformerBlock(
                    dim=cfg.concept_dim,
                    ffn_dim=cfg.concept_ffn_dim,
                    num_heads=cfg.concept_heads,
                    num_kv_heads=cfg.concept_kv_heads,
                    head_dim=cfg.head_dim,
                    norm_eps=cfg.norm_eps,
                    rope_theta=cfg.rope_theta,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.concept_layers)
            ]
        )
        self.concept_norm = RMSNorm(cfg.concept_dim, cfg.norm_eps)
        self.smoother = CausalConceptSmoother(cfg.concept_dim, cfg.smoothing_kernel_size, cfg.norm_eps)
        self.cross_attention = TokenToConceptCrossAttention(cfg)
        self.decoder = nn.ModuleList(
            [
                TransformerBlock(
                    dim=cfg.token_dim,
                    ffn_dim=cfg.token_ffn_dim,
                    num_heads=cfg.token_heads,
                    num_kv_heads=cfg.token_kv_heads,
                    head_dim=cfg.head_dim,
                    norm_eps=cfg.norm_eps,
                    rope_theta=cfg.rope_theta,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.decoder_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.token_dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.token_dim, cfg.vocab_size, bias=False)
        self.apply(lambda module: init_module(module, cfg.initializer_std))
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embedding.weight

    @staticmethod
    def _chunked_cross_entropy(
        hidden_states: Tensor,
        labels: Tensor,
        valid_mask: Tensor,
        lm_head: nn.Linear,
        chunk_size: int,
    ) -> Tensor:
        losses: list[Tensor] = []
        counts: list[Tensor] = []
        # Position t predicts label t+1, matching the existing project scoring
        # semantics for continuously packed streams.
        inputs = hidden_states[:, :-1]
        targets = labels[:, 1:]
        target_valid = valid_mask[:, 1:]
        for start in range(0, inputs.size(1), chunk_size):
            stop = min(inputs.size(1), start + chunk_size)
            logits = lm_head(inputs[:, start:stop]).float()
            chunk_targets = targets[:, start:stop]
            chunk_valid = target_valid[:, start:stop]
            per_token = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                chunk_targets.reshape(-1),
                reduction="none",
            ).view_as(chunk_targets)
            losses.append((per_token * chunk_valid).sum())
            counts.append(chunk_valid.sum())
        return torch.stack(losses).sum() / torch.stack(counts).sum().clamp_min(1)

    def encode_tokens(self, input_ids: Tensor, valid_mask: Tensor, position_ids: Tensor) -> Tensor:
        hidden = self.embedding(input_ids)
        for block in self.encoder:
            hidden = block(hidden, valid_mask, position_ids)
        return hidden

    def reason_over_concepts(self, concepts: Tensor, concept_batch: ConceptBatch) -> Tensor:
        hidden = concepts
        for block in self.concept_transformer:
            hidden = block(hidden, concept_batch.valid_mask, concept_batch.end_positions)
        hidden = self.concept_norm(hidden) * concept_batch.valid_mask.unsqueeze(-1)
        return self.smoother(hidden, concept_batch.valid_mask)

    def forward(
        self,
        input_ids: Tensor,
        *,
        labels: Tensor | None = None,
        attention_mask: Tensor | None = None,
        example_ids: Tensor | None = None,
        deterministic_parser: bool | None = None,
        parser_generator: torch.Generator | None = None,
        visibility_rule: VisibilityRule | None = None,
        return_logits: bool = False,
        loss_chunk_size: int = 128,
    ) -> ModelOutput:
        batch, length = input_ids.shape
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if example_ids is None:
            example_ids = torch.zeros_like(input_ids)
        position_ids = torch.arange(length, device=input_ids.device).view(1, length).expand(batch, -1)
        deterministic = (not self.training) if deterministic_parser is None else deterministic_parser
        rule = self.cfg.visibility_rule if visibility_rule is None else visibility_rule

        # Stage 1: causal token encoder.
        token_hidden = self.encode_tokens(input_ids, attention_mask, position_ids)
        # Stage 2: parser, discrete segments, FP32 mean pooling, W_up.
        segmentation = self.parser(
            token_hidden,
            attention_mask,
            example_ids,
            deterministic=deterministic,
            generator=parser_generator,
        )
        concept_batch = mean_pool_contiguous_segments(token_hidden, segmentation, attention_mask, example_ids)
        concepts = self.concept_up(concept_batch.raw_concepts) * concept_batch.valid_mask.unsqueeze(-1)
        # Stage 3: causal concept transformer and frozen causal smoothing design.
        reasoned_concepts = self.reason_over_concepts(concepts, concept_batch)
        # Stage 4: exact L x M cross-attention, token decoder, tied LM head.
        cross, rows_with_visible = self.cross_attention(
            token_hidden,
            reasoned_concepts,
            position_ids,
            concept_batch,
            attention_mask,
            rule,
        )
        cross_attention_rms = (
            cross.float().pow(2).sum()
            / (attention_mask.sum().clamp_min(1) * cross.size(-1))
        ).sqrt()
        decoded = token_hidden + cross
        for block in self.decoder:
            decoded = block(decoded, attention_mask, position_ids)
        decoded = self.final_norm(decoded) * attention_mask.unsqueeze(-1)

        ce_loss = None
        total_loss = None
        if labels is not None:
            ce_loss = self._chunked_cross_entropy(decoded, labels, attention_mask, self.lm_head, loss_chunk_size)
            total_loss = ce_loss + self.cfg.parser_aux_weight * segmentation.aux_loss
        logits = self.lm_head(decoded) if return_logits else None
        hard_f = global_mean(
            (segmentation.probabilities >= 0.5).to(segmentation.probabilities.dtype),
            attention_mask,
        )
        return ModelOutput(
            loss=total_loss,
            ce_loss=ce_loss,
            auxiliary_loss=segmentation.aux_loss,
            total_loss=total_loss,
            logits=logits,
            segmentation=segmentation,
            concept_batch=concept_batch,
            rows_with_visible_concept=rows_with_visible,
            deterministic_hard_f=hard_f,
            cross_attention_rms=cross_attention_rms,
        )

    def shared_state_dict(self) -> dict[str, Tensor]:
        """All step-zero weights except parser-specific parameters."""

        return {name: value for name, value in self.state_dict().items() if not name.startswith("parser.")}

    def unique_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())
