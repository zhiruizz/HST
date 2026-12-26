from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal


VisibilityRule = Literal["paper_literal_reference", "completed_only"]
ParserType = Literal["dlcm", "hst_indexer", "fixed_r4", "fixed_r4_shadow_indexer"]


@dataclass(frozen=True)
class ModelConfig:
    """Frozen architecture values for the shared hierarchy.

    Parser-specific fields are intentionally isolated at the end. A future HST
    config must keep every shared field byte-identical.
    """

    vocab_size: int = 151_669
    max_seq_len: int = 2_048
    token_dim: int = 896
    concept_dim: int = 1_152
    encoder_layers: int = 3
    concept_layers: int = 5
    decoder_layers: int = 2
    token_heads: int = 14
    token_kv_heads: int = 7
    concept_heads: int = 18
    concept_kv_heads: int = 9
    cross_heads: int = 14
    cross_kv_heads: int = 7
    head_dim: int = 64
    token_ffn_dim: int = 3_584
    concept_ffn_dim: int = 4_608
    norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    initializer_std: float = 0.02
    dropout: float = 0.0
    smoothing_kernel_size: int = 3
    tie_embeddings: bool = True
    # Author-resolved production semantics. The paper-literal rule is retained
    # only as an explicitly named leakage reference for audit reproduction.
    visibility_rule: VisibilityRule = "completed_only"
    # DLCM Global Parser fields (paper-unspecified values remain provisional
    # until the declared smoke-only stability check is complete).
    parser_type: ParserType = "dlcm"
    d_scan: int = 64
    hst_indexer_dim: int = 43
    fixed_stride: int = 4
    parser_target_ratio: float = 4.0
    parser_alpha: float = 0.7
    parser_aux_weight: float = 0.01

    def validate(self) -> None:
        if self.token_dim != self.token_heads * self.head_dim:
            raise ValueError("token_dim must equal token_heads * head_dim")
        if self.concept_dim != self.concept_heads * self.head_dim:
            raise ValueError("concept_dim must equal concept_heads * head_dim")
        if self.token_heads % self.token_kv_heads:
            raise ValueError("token_heads must be divisible by token_kv_heads")
        if self.concept_heads % self.concept_kv_heads:
            raise ValueError("concept_heads must be divisible by concept_kv_heads")
        if self.cross_heads * self.head_dim != self.token_dim:
            raise ValueError("cross query width must equal token_dim")
        if self.cross_heads % self.cross_kv_heads:
            raise ValueError("cross_heads must be divisible by cross_kv_heads")
        if self.concept_dim <= self.token_dim:
            raise ValueError("concept_dim must be greater than token_dim")
        if self.d_scan <= 0:
            raise ValueError("d_scan must be positive")
        if self.hst_indexer_dim <= 0:
            raise ValueError("hst_indexer_dim must be positive")
        if self.fixed_stride <= 0:
            raise ValueError("fixed_stride must be positive")
        if not 0.0 < self.parser_alpha <= 1.0:
            raise ValueError("parser_alpha must be in (0, 1]")
        if self.parser_target_ratio <= 1.0:
            raise ValueError("parser_target_ratio must be greater than one")
        if self.smoothing_kernel_size < 2:
            raise ValueError("smoothing must integrate at least one prior concept")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = cls(**values)
        cfg.validate()
        return cfg
