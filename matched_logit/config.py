from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Architecture:
    vocab_size: int = 151669
    max_seq_len: int = 2048
    token_dim: int = 896
    concept_dim: int = 1152
    encoder_layers: int = 3
    concept_layers: int = 5
    decoder_layers: int = 2
    token_heads: int = 14
    token_kv_heads: int = 7
    concept_heads: int = 18
    concept_kv_heads: int = 9
    head_dim: int = 64
    token_ffn_dim: int = 3584
    concept_ffn_dim: int = 4608
    indexer_dim: int = 43
    norm_eps: float = 1e-6
    rope_theta: float = 10000.
    smoothing_taps: int = 3
    alpha: float = .7
    clip_epsilon: float = 1 / 128

    def validate(self):
        for d, h, kv in [(self.token_dim, self.token_heads, self.token_kv_heads),
                         (self.concept_dim, self.concept_heads, self.concept_kv_heads)]:
            if d != h * self.head_dim or h % kv or self.head_dim % 2:
                raise ValueError("INVALID_ATTENTION_GEOMETRY")
        if self.alpha != .7 or self.clip_epsilon != 1 / 128:
            raise ValueError("NAMED_POLICY_CONTRACT_CHANGED")
        if self.smoothing_taps != 3 or self.max_seq_len < 2:
            raise ValueError("INVALID_ARCHITECTURE")

    def to_dict(self):
        return asdict(self)


def tiny_architecture():
    return Architecture(vocab_size=19, max_seq_len=8, token_dim=8, concept_dim=12,
                        encoder_layers=1, concept_layers=1, decoder_layers=1,
                        token_heads=2, token_kv_heads=1, concept_heads=3,
                        concept_kv_heads=1, head_dim=4, token_ffn_dim=16,
                        concept_ffn_dim=24, indexer_dim=3)
