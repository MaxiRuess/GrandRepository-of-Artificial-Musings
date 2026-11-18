"""
Rotary Position Embeddings (RoPE) helpers.

Provides:
- precompute_rope_freqs: cos/sin tables for a given head dimension
- rotate: apply the rotation to one tensor (supports a position offset for cached decoding)
- apply_rope: rotate a query and a key tensor together

See notebooks/05_Papers/02_RoPE.ipynb for the derivation.

Reference: Su et al. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding.
https://arxiv.org/abs/2104.09864
"""

import torch


def precompute_rope_freqs(dim, max_seq_len, base=10000.0):
    """
    Precompute the RoPE rotation tables.

    Args:
        dim: Dimension being rotated (must be even)
        max_seq_len: Largest position to support
        base: Frequency base (10000 in the paper)

    Returns:
        cos, sin: tables of shape [max_seq_len, dim // 2]
    """
    assert dim % 2 == 0, "RoPE rotates pairs of dimensions, so dim must be even"
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    angles = torch.outer(torch.arange(max_seq_len).float(), freqs)
    return angles.cos(), angles.sin()


def rotate(x, cos, sin, offset=0):
    """
    Rotate each (even, odd) pair of dimensions by a position-dependent angle.

    Args:
        x: tensor of shape [..., seq_len, dim]
        cos, sin: tables of shape [max_seq_len, dim // 2]
        offset: absolute position of the first token in x (non-zero when decoding with a cache)

    Returns:
        Rotated tensor, same shape as x
    """
    seq_len = x.shape[-2]
    cos = cos[offset:offset + seq_len]
    sin = sin[offset:offset + seq_len]

    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rotated = torch.stack([x_even * cos - x_odd * sin,
                           x_even * sin + x_odd * cos], dim=-1)
    return rotated.flatten(-2)


def apply_rope(q, k, cos, sin, offset=0):
    """Rotate a query tensor and a key tensor that cover the same positions."""
    return rotate(q, cos, sin, offset), rotate(k, cos, sin, offset)
