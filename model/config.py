# -*- coding: utf-8 -*-
"""Mur model configuration (clean-room Kotik v3 architecture)."""
from dataclasses import dataclass, asdict, field
from typing import Optional
import json


@dataclass
class MurConfig:
    vocab_size: int = 65536
    hidden_size: int = 768
    num_hidden_layers: int = 14
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    head_dim: int = 64
    intermediate_size: int = 2048

    # linear-recurrent layers (Gated Linear Attention, pure PyTorch chunked)
    linear_attention_heads: int = 12
    linear_head_dim: int = 64
    linear_conv_kernel: int = 4
    linear_chunk_size: int = 64

    # hybrid layout: every N-th layer is full GQA attention, the rest are linear
    full_attention_interval: int = 4

    # full attention / positions
    rope_theta: float = 1_000_000.0
    rope_scaling: Optional[dict] = None  # e.g. {"type": "yarn", "factor": 4.0}
    rms_norm_eps: float = 1e-6
    attention_sink: bool = False
    kv_compress_ratio: int = 1       # reserved (v2 sparse/compressed KV)
    sparse_top_k: int = 0            # reserved (v2 sparse indexer)

    # embeddings
    tie_word_embeddings: bool = True
    embedding_scale: float = 1.0

    # FFN: "swiglu" or "moe"
    ffn_type: str = "swiglu"
    moe_num_experts: int = 0
    moe_top_k: int = 2
    moe_intermediate_size: int = 0
    moe_shared_intermediate_size: int = 0
    moe_aux_loss_coef: float = 0.01

    # n-gram PLE (hashed per-layer embedding table)
    ngram_ple: Optional[dict] = None

    # Multi-Token Prediction: число MTP-модулей (0 = выкл) и вес их лосса
    num_mtp: int = 0
    mtp_loss_coef: float = 0.3

    initializer_range: float = 0.02

    def to_dict(self):
        return asdict(self)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=1)

    @classmethod
    def load(cls, path_or_dict):
        if isinstance(path_or_dict, dict):
            d = dict(path_or_dict)
        else:
            with open(path_or_dict, "r", encoding="utf-8") as fh:
                d = json.load(fh)
        d.pop("model_type", None)
        known = {f for f in cls.__dataclass_fields__}
        d = {k: v for k, v in d.items() if k in known}
        return cls(**d)


# PLE defaults per size class: heads * buckets * dim parameters
PLE_SMALL = {"max_n": 3, "heads": 8, "buckets": 65536, "dim": 16}
PLE_MEDIUM = {"max_n": 3, "heads": 16, "buckets": 131072, "dim": 32}
PLE_LARGE = {"max_n": 3, "heads": 16, "buckets": 262144, "dim": 32}

PRESETS = {
    # ~150M, tied, local pretrain on AMD GPU (ROCm)
    "mur_150m": MurConfig(
        vocab_size=65536, hidden_size=768, num_hidden_layers=14,
        num_attention_heads=12, num_key_value_heads=4, head_dim=64,
        intermediate_size=2048, linear_attention_heads=12, linear_head_dim=64,
        tie_word_embeddings=True, ngram_ple=dict(PLE_SMALL),
    ),
    # ~350M, tied, local / short rental
    "mur_350m": MurConfig(
        vocab_size=65536, hidden_size=1024, num_hidden_layers=18,
        num_attention_heads=16, num_key_value_heads=4, head_dim=64,
        intermediate_size=2816, linear_attention_heads=16, linear_head_dim=64,
        tie_word_embeddings=True, ngram_ple=dict(PLE_MEDIUM),
    ),
    # ~1.5B, untied, needs rental (or distillation)
    "mur_1p5b": MurConfig(
        vocab_size=65536, hidden_size=2048, num_hidden_layers=26,
        num_attention_heads=16, num_key_value_heads=4, head_dim=128,
        intermediate_size=4608, linear_attention_heads=16, linear_head_dim=128,
        tie_word_embeddings=False, ngram_ple=dict(PLE_LARGE),
    ),
    # ~5B MoE, ~1.7B active
    "mur_moe_5b": MurConfig(
        vocab_size=65536, hidden_size=2048, num_hidden_layers=24,
        num_attention_heads=16, num_key_value_heads=4, head_dim=128,
        intermediate_size=5632, linear_attention_heads=16, linear_head_dim=128,
        tie_word_embeddings=False, ngram_ple=dict(PLE_LARGE),
        ffn_type="moe", moe_num_experts=16, moe_top_k=2,
        moe_intermediate_size=1536, moe_shared_intermediate_size=1536,
    ),
    # 10B MoE, ~1.7B active
    "mur_moe_10b": MurConfig(
        vocab_size=65536, hidden_size=2560, num_hidden_layers=32,
        num_attention_heads=20, num_key_value_heads=4, head_dim=128,
        intermediate_size=5632, linear_attention_heads=20, linear_head_dim=128,
        tie_word_embeddings=False, ngram_ple=dict(PLE_LARGE),
        ffn_type="moe", moe_num_experts=32, moe_top_k=2,
        moe_intermediate_size=1024, moe_shared_intermediate_size=1536,
    ),
}


if __name__ == "__main__":
    import os
    out = os.path.dirname(os.path.abspath(__file__))
    cfg_dir = os.path.join(os.path.dirname(out), "configs")
    os.makedirs(cfg_dir, exist_ok=True)
    for name, cfg in PRESETS.items():
        p = os.path.join(cfg_dir, name + ".json")
        d = cfg.to_dict()
        d["model_type"] = "mur"
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(d, fh, ensure_ascii=False, indent=1)
        print("wrote", p)
