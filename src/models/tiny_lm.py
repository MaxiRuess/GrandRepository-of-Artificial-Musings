"""
A small decoder-only language model whose sequence-mixing layer is swappable,
used to compare attention variants under identical conditions.

Provides:
- VARIANTS: name -> (label, per-layer mixer pattern) for every compared model
- ABLATIONS: the subset of VARIANTS that drops or mis-scales one published ingredient
- build_mixer: construct one sequence-mixing layer by kind
- TinyLM: embedding -> [pre-norm mixer + pre-norm MLP] x L -> head
- memory_floats: floats a model must keep to decode after n tokens (KV caches + states)

Everything except the mixer is shared: width, depth, MLP, normalization,
initialization. There is no positional embedding; attention layers get position
from RoPE (all of them, so that position information is not a confound) and the
recurrent mixers are order-aware by construction.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn

from src.models.attention_variants import (
    MultiHeadAttention, GroupedQueryAttention, SlidingWindowAttention,
    MultiHeadLatentAttention, DeepSeekSparseAttention, GatedAttention, cache_size,
)
from src.models.sequence_mixers import (
    StateMixer, LightningAttention, GatedDeltaNet, KimiDeltaAttention,
)


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 128
    n_heads: int = 8
    n_layers: int = 4
    n_kv_heads: int = 2      # for GQA-style layers
    window: int = 8          # sliding-window size
    top_k: int = 8           # DSA selection budget
    d_state: int = 128       # total state width of the recurrent mixers
    conv_size: int = 4       # short-convolution kernel of the "+conv" delta-rule layers
    max_seq_len: int = 1024


# name -> (label for plots, layer pattern repeated cyclically over the depth)
VARIANTS = {
    "mha":              ("MHA",                          ["mha"]),
    "gqa":              ("GQA",                          ["gqa"]),
    "mqa":              ("MQA",                          ["mqa"]),
    "mla":              ("MLA",                          ["mla"]),
    "gated_full":       ("Gated attention",              ["gated_full"]),
    "swa_local":        ("Sliding window (all)",         ["swa"]),
    "swa_mix":          ("Sliding window 3:1",           ["swa", "swa", "swa", "gqa"]),
    "dsa":              ("DSA",                          ["dsa"]),
    "hybrid_gdn_conv":  ("Gated DeltaNet 3:1",           ["gdn_conv", "gdn_conv", "gdn_conv", "gated"]),
    "hybrid_kda_conv":  ("Kimi Delta Attn 3:1",          ["kda_conv", "kda_conv", "kda_conv", "mla"]),
    "hybrid_lightning": ("Lightning Attn 3:1",           ["lightning", "lightning", "lightning", "mla"]),
    "gdn_only_conv":    ("Gated DeltaNet (all)",         ["gdn_conv"]),
    "lightning_only":   ("Lightning Attn (all)",         ["lightning"]),
}

# Ablations: the same models with one ingredient of the published design removed or
# kept at a setting that does not survive shrinking the model. See notebook 06.
ABLATIONS = {
    "gated":            ("Gated attn, 25% RoPE",         ["gated"]),       # 25% of a 16-dim head = 2 frequencies
    "dsa_norope":       ("DSA, indexer w/o RoPE",        ["dsa_norope"]),  # indexer sees content only
    "hybrid_gdn":       ("Gated DeltaNet 3:1, no conv",  ["gdn", "gdn", "gdn", "gated"]),
    "hybrid_kda":       ("Kimi Delta 3:1, no conv",      ["kda", "kda", "kda", "mla"]),
    "gdn_only":         ("Gated DeltaNet (all), no conv", ["gdn"]),
    # Not a removal but a check: MLA's positional key is head_dim // 2 (as in DeepSeek), i.e.
    # 4 rotation frequencies here against 8 for the other attention variants. This one uses 8.
    "mla_wide_rope":    ("MLA, 16-dim RoPE key",         ["mla_wide_rope"]),
}
VARIANTS.update(ABLATIONS)


def build_mixer(kind, layer_idx, cfg):
    """Create the sequence-mixing layer of the given kind for layer `layer_idx`."""
    d, H = cfg.d_model, cfg.n_heads
    head_dim = d // H
    rope = dict(rope=True, max_seq_len=cfg.max_seq_len)
    mla = dict(kv_latent_dim=d // 4, q_latent_dim=d // 2, rope_head_dim=head_dim // 2,
               max_seq_len=cfg.max_seq_len)

    if kind == "mha":
        return MultiHeadAttention(d, H, **rope)
    if kind == "gqa":
        return GroupedQueryAttention(d, H, n_kv_heads=cfg.n_kv_heads, **rope)
    if kind == "mqa":
        return GroupedQueryAttention(d, H, n_kv_heads=1, **rope)
    if kind == "swa":
        return SlidingWindowAttention(d, H, n_kv_heads=cfg.n_kv_heads, window=cfg.window, **rope)
    if kind == "mla":
        return MultiHeadLatentAttention(d, H, **mla)
    if kind == "mla_wide_rope":
        return MultiHeadLatentAttention(d, H, **{**mla, "rope_head_dim": head_dim})
    if kind == "dsa":
        return DeepSeekSparseAttention(d, H, top_k=cfg.top_k, **mla)
    if kind == "dsa_norope":
        return DeepSeekSparseAttention(d, H, top_k=cfg.top_k, indexer_rope_fraction=0.0, **mla)
    if kind == "gated":
        return GatedAttention(d, H, n_kv_heads=cfg.n_kv_heads, max_seq_len=cfg.max_seq_len)
    if kind == "gated_full":
        return GatedAttention(d, H, n_kv_heads=cfg.n_kv_heads, rope_fraction=1.0, max_seq_len=cfg.max_seq_len)
    if kind == "gdn":
        return GatedDeltaNet(d, cfg.d_state, H, conv_size=0)       # ablation: bare update rule
    if kind == "kda":
        return KimiDeltaAttention(d, cfg.d_state, H, conv_size=0)  # ablation: bare update rule
    if kind == "gdn_conv":
        return GatedDeltaNet(d, cfg.d_state, H, conv_size=cfg.conv_size)
    if kind == "kda_conv":
        return KimiDeltaAttention(d, cfg.d_state, H, conv_size=cfg.conv_size)
    if kind == "lightning":
        # the decay schedule depends on depth: early layers forget fast, late layers slowly
        return LightningAttention(d, cfg.d_state, H, layer_frac=layer_idx / cfg.n_layers)
    raise ValueError(f"unknown mixer kind: {kind}")


class Block(nn.Module):
    """Pre-norm residual block: sequence mixer, then MLP."""

    def __init__(self, d_model, mixer):
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.mixer = mixer
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(),
                                 nn.Linear(4 * d_model, d_model))

    def forward(self, x):
        h = self.norm1(x)
        if isinstance(self.mixer, DeepSeekSparseAttention):
            out, aux = self.mixer.forward_with_indexer_loss(h)  # indexer needs its own loss
        else:
            out, aux = self.mixer(h), None
        x = x + out
        return x + self.mlp(self.norm2(x)), aux


class TinyLM(nn.Module):
    """
    Decoder-only language model with a swappable sequence mixer.

    Args:
        variant: key of VARIANTS
        cfg: ModelConfig

    Forward:
        idx: [B, N] token ids
        returns (logits [B, N, vocab], aux_loss) where aux_loss is the summed
        DSA indexer loss (a zero tensor for every other variant)
    """

    def __init__(self, variant, cfg):
        super().__init__()
        self.variant, self.cfg = variant, cfg
        pattern = VARIANTS[variant][1]
        self.layer_kinds = [pattern[i % len(pattern)] for i in range(cfg.n_layers)]

        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            Block(cfg.d_model, build_mixer(kind, i, cfg)) for i, kind in enumerate(self.layer_kinds)
        )
        self.norm = nn.RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def set_dense_warmup(self, on):
        """Switch DSA layers between dense attention (indexer warm-up) and top-k selection."""
        for block in self.blocks:
            if isinstance(block.mixer, DeepSeekSparseAttention):
                block.mixer.dense_warmup = on

    def forward(self, idx):
        x = self.embed(idx)
        aux_total = x.new_zeros(())
        for block in self.blocks:
            x, aux = block(x)
            if aux is not None:
                aux_total = aux_total + aux
        return self.head(self.norm(x)), aux_total


@torch.no_grad()
def memory_floats(model, n_tokens):
    """
    Floats the model must keep around to continue decoding after `n_tokens`:
    KV caches of attention layers plus the states of recurrent mixers.
    """
    x = torch.randn(1, n_tokens, model.cfg.d_model, device=model.embed.weight.device)
    total = 0
    for block in model.blocks:
        mixer = block.mixer
        if isinstance(mixer, StateMixer):
            state = mixer(x, return_state=True)[1]
            total += sum(t.numel() for t in (state if isinstance(state, tuple) else (state,)))
        else:
            cache = {}
            mixer(x, cache=cache)
            total += cache_size(cache)
    return total
