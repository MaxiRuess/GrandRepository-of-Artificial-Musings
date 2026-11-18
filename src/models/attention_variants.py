"""
Softmax-attention variants used in modern LLMs, for educational purposes.

Provides:
- causal_mask, sliding_window_mask: boolean mask builders (True = may attend)
- cache_size: number of floats held in a KV cache
- GroupedQueryAttention: query heads share a smaller set of key/value heads
- MultiHeadAttention: the baseline (GQA with one K/V head per query head)
- SlidingWindowAttention: each token attends only to the last `window` tokens
- MultiHeadLatentAttention: caches a low-rank latent instead of full keys/values
- LightningIndexer, DeepSeekSparseAttention: a cheap indexer picks the top-k tokens
  that the (MLA) attention is allowed to see
- ZeroCenteredRMSNorm, GatedAttention: output gate, QK-norm and partial RoPE

All modules map [B, N, d_model] -> [B, N, d_model], are causal by default, and
accept an optional `cache` dict for token-by-token decoding.

References:
- Vaswani et al. (2017). Attention Is All You Need. https://arxiv.org/abs/1706.03762
- Ainslie et al. (2023). GQA: Training Generalized Multi-Query Transformer Models
  from Multi-Head Checkpoints. https://arxiv.org/abs/2305.13245
- DeepSeek-AI (2024). DeepSeek-V2 (Multi-head Latent Attention). https://arxiv.org/abs/2405.04434
- DeepSeek-AI (2025). DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek
  Sparse Attention. https://github.com/deepseek-ai/DeepSeek-V3.2-Exp
- Qiu et al. (2025). Gated Attention for Large Language Models: Non-linearity, Sparsity,
  and Attention-Sink-Free. https://arxiv.org/abs/2505.06708
- Raschka (2026). A Visual Guide to Attention Variants in Modern LLMs.
  https://magazine.sebastianraschka.com/p/visual-attention-variants
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.rope import precompute_rope_freqs, rotate


# ---------------------------------------------------------------------------
# Masks and cache helpers
# ---------------------------------------------------------------------------

def _positions(n_q, n_k, device):
    """Positions of queries and keys when the queries are the LAST n_q of n_k tokens."""
    n_k = n_q if n_k is None else n_k
    q_pos = torch.arange(n_k - n_q, n_k, device=device).unsqueeze(1)  # [n_q, 1]
    k_pos = torch.arange(n_k, device=device).unsqueeze(0)             # [1, n_k]
    return q_pos, k_pos


def causal_mask(n_q, n_k=None, device=None):
    """
    Boolean mask [n_q, n_k]: True where a query may attend (itself and earlier tokens).

    With n_k > n_q the queries are treated as the last n_q tokens, which is the
    situation during cached decoding (1 new query, many cached keys).
    """
    q_pos, k_pos = _positions(n_q, n_k, device)
    return k_pos <= q_pos


def sliding_window_mask(n_q, window, n_k=None, device=None):
    """Causal mask restricted to the most recent `window` tokens (including the query itself)."""
    q_pos, k_pos = _positions(n_q, n_k, device)
    return (k_pos <= q_pos) & (q_pos - k_pos < window)


def cache_size(cache):
    """Number of floats stored in a cache dict (non-tensor entries are ignored)."""
    return sum(t.numel() for t in cache.values() if torch.is_tensor(t))


# ---------------------------------------------------------------------------
# Grouped-Query Attention (and MHA / multi-query as special cases)
# ---------------------------------------------------------------------------

class GroupedQueryAttention(nn.Module):
    """
    Grouped-Query Attention: n_heads query heads share n_kv_heads key/value heads.

    Each K/V head serves a group of n_heads // n_kv_heads query heads, so the KV
    cache shrinks by that factor.
      n_kv_heads == n_heads  ->  standard multi-head attention
      n_kv_heads == 1        ->  multi-query attention

    Args:
        d_model: Model width
        n_heads: Number of query heads
        n_kv_heads: Number of key/value heads (defaults to n_heads)
        causal: If True, tokens cannot attend to later positions
        rope: If True, rotate queries and keys with RoPE (position information).
            Off by default: without it the layer is order-agnostic apart from the mask.
        max_seq_len: Longest supported sequence when rope=True

    Forward:
        x: [B, N, d_model]
        mask: optional boolean [N, N_keys] (True = may attend); overrides the default
        cache: optional dict, updated in place, for incremental decoding
        return_weights: also return attention weights [B, n_heads, N, N_keys]
    """

    def __init__(self, d_model, n_heads, n_kv_heads=None, causal=True, rope=False, max_seq_len=4096):
        super().__init__()
        n_kv_heads = n_heads if n_kv_heads is None else n_kv_heads
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads  # query heads per K/V head
        self.head_dim = d_model // n_heads
        self.causal = causal

        self.W_q = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.W_k = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.W_o = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        self.rope = rope
        if rope:
            cos, sin = precompute_rope_freqs(self.head_dim, max_seq_len)
            self.register_buffer("rope_cos", cos)
            self.register_buffer("rope_sin", sin)

    # --- hooks that subclasses override -----------------------------------

    def _default_mask(self, n_q, n_k, device):
        return causal_mask(n_q, n_k, device) if self.causal else None

    def _prepare_qk(self, q, k, offset):
        """Transform the new queries/keys before the dot product (e.g. norm, RoPE)."""
        if self.rope:
            q = rotate(q, self.rope_cos, self.rope_sin, offset)
            k = rotate(k, self.rope_cos, self.rope_sin, offset)
        return q, k

    def _finalize(self, out, x):
        """Transform the concatenated head outputs before the output projection."""
        return out

    def _trim_cache(self, cache):
        """Drop cache entries that can never be attended to again."""

    # --- forward ----------------------------------------------------------

    def forward(self, x, mask=None, cache=None, return_weights=False):
        B, N, _ = x.shape
        offset = cache.get("pos", 0) if cache is not None else 0

        q = self.W_q(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)     # [B, H, N, hd]
        k = self.W_k(x).view(B, N, self.n_kv_heads, self.head_dim).transpose(1, 2)  # [B, H_kv, N, hd]
        v = self.W_v(x).view(B, N, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = self._prepare_qk(q, k, offset)

        if cache is not None:
            if "k" in cache:  # prepend the keys/values of earlier tokens
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache.update(k=k, v=v, pos=offset + N)  # only H_kv heads are stored
            self._trim_cache(cache)
        n_keys = k.shape[2]

        # Each K/V head is shared by n_rep query heads
        k = k.repeat_interleave(self.n_rep, dim=1)  # [B, H, N_keys, hd]
        v = v.repeat_interleave(self.n_rep, dim=1)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is None:
            mask = self._default_mask(N, n_keys, x.device)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)

        out = (weights @ v).transpose(1, 2).contiguous().view(B, N, -1)
        out = self.W_o(self._finalize(out, x))
        return (out, weights) if return_weights else out


class MultiHeadAttention(GroupedQueryAttention):
    """Standard multi-head self-attention: every query head has its own K/V head."""

    def __init__(self, d_model, n_heads, causal=True, rope=False, max_seq_len=4096):
        super().__init__(d_model, n_heads, n_kv_heads=n_heads, causal=causal,
                         rope=rope, max_seq_len=max_seq_len)


# ---------------------------------------------------------------------------
# Sliding Window Attention
# ---------------------------------------------------------------------------

class SlidingWindowAttention(GroupedQueryAttention):
    """
    Sliding Window Attention: each token attends to itself and the previous
    `window - 1` tokens only.

    The mechanism is ordinary (grouped-query) attention with a banded mask. The
    saving is in the cache: keys/values older than the window are dropped, so
    memory per layer is O(window) instead of O(N).

    Args:
        d_model, n_heads, n_kv_heads: as in GroupedQueryAttention
        window: Number of most recent tokens visible to each query
    """

    def __init__(self, d_model, n_heads, n_kv_heads=None, window=4, rope=False, max_seq_len=4096):
        super().__init__(d_model, n_heads, n_kv_heads=n_kv_heads, causal=True,
                         rope=rope, max_seq_len=max_seq_len)
        self.window = window

    def _default_mask(self, n_q, n_k, device):
        return sliding_window_mask(n_q, self.window, n_k, device)

    def _trim_cache(self, cache):
        cache["k"] = cache["k"][:, :, -self.window:]
        cache["v"] = cache["v"][:, :, -self.window:]


# ---------------------------------------------------------------------------
# Multi-Head Latent Attention
# ---------------------------------------------------------------------------

class MultiHeadLatentAttention(nn.Module):
    """
    Multi-head Latent Attention (MLA) from DeepSeek-V2/V3.

    Instead of caching per-head keys and values, MLA caches one small latent
    vector per token and up-projects it to keys and values when needed:

        c_kv = W_DKV x            (cached, kv_latent_dim floats per token)
        k    = W_UK c_kv          (reconstructed)
        v    = W_UV c_kv          (reconstructed)

    RoPE cannot be applied to the reconstructed keys without breaking the
    low-rank trick, so position is carried by a separate small "decoupled RoPE"
    key (shared across heads, also cached) concatenated to the content key.

    Args:
        d_model: Model width
        n_heads: Number of attention heads
        kv_latent_dim: Size of the cached latent
        q_latent_dim: Size of the query bottleneck
        rope_head_dim: Per-head size of the positional part of Q and K
        max_seq_len: Longest supported sequence
        rope_base: RoPE frequency base
        causal: If True, tokens cannot attend to later positions
    """

    def __init__(self, d_model, n_heads, kv_latent_dim, q_latent_dim,
                 rope_head_dim, max_seq_len=4096, rope_base=10000.0, causal=True):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.kv_latent_dim = kv_latent_dim
        self.rope_head_dim = rope_head_dim
        self.causal = causal

        # Q path: down-project -> up-project to multi-head
        self.W_DQ = nn.Linear(d_model, q_latent_dim, bias=False)
        self.W_UQ = nn.Linear(q_latent_dim, n_heads * self.head_dim, bias=False)

        # KV path: down-project to latent -> up-project to K, V
        self.W_DKV = nn.Linear(d_model, kv_latent_dim, bias=False)
        self.W_UK = nn.Linear(kv_latent_dim, n_heads * self.head_dim, bias=False)
        self.W_UV = nn.Linear(kv_latent_dim, n_heads * self.head_dim, bias=False)

        # Decoupled RoPE projections (small, separate from content)
        self.W_QR = nn.Linear(d_model, n_heads * rope_head_dim, bias=False)
        self.W_KR = nn.Linear(d_model, rope_head_dim, bias=False)  # shared across heads

        # Output projection
        self.W_O = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        cos, sin = precompute_rope_freqs(rope_head_dim, max_seq_len, rope_base)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

    def forward(self, x, mask=None, cache=None, return_weights=False):
        B, N, _ = x.shape
        H, hd, rd = self.n_heads, self.head_dim, self.rope_head_dim
        offset = cache.get("pos", 0) if cache is not None else 0

        # Q: content part through the bottleneck, positional part rotated
        q_content = self.W_UQ(self.W_DQ(x)).view(B, N, H, hd).transpose(1, 2)  # [B, H, N, hd]
        q_rope = self.W_QR(x).view(B, N, H, rd).transpose(1, 2)                # [B, H, N, rd]
        q_rope = rotate(q_rope, self.rope_cos, self.rope_sin, offset)

        # KV: the latent and the shared positional key are all that gets cached
        c_kv = self.W_DKV(x)                                                   # [B, N, kv_latent_dim]
        k_rope = rotate(self.W_KR(x), self.rope_cos, self.rope_sin, offset)    # [B, N, rd]

        if cache is not None:
            if "c_kv" in cache:
                c_kv = torch.cat([cache["c_kv"], c_kv], dim=1)
                k_rope = torch.cat([cache["k_rope"], k_rope], dim=1)
            cache.update(c_kv=c_kv, k_rope=k_rope, pos=offset + N)
        n_keys = c_kv.shape[1]

        # Reconstruct per-head keys and values from the latent
        k_content = self.W_UK(c_kv).view(B, n_keys, H, hd).transpose(1, 2)     # [B, H, N_keys, hd]
        v = self.W_UV(c_kv).view(B, n_keys, H, hd).transpose(1, 2)

        # Concatenate content + position for Q and K
        q = torch.cat([q_content, q_rope], dim=-1)                             # [B, H, N, hd + rd]
        k = torch.cat([k_content, k_rope.unsqueeze(1).expand(-1, H, -1, -1)], dim=-1)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(hd + rd)
        if mask is None and self.causal:
            mask = causal_mask(N, n_keys, x.device)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)

        out = (weights @ v).transpose(1, 2).contiguous().view(B, N, H * hd)
        out = self.W_O(out)
        return (out, weights) if return_weights else out


# ---------------------------------------------------------------------------
# DeepSeek Sparse Attention
# ---------------------------------------------------------------------------

class LightningIndexer(nn.Module):
    """
    Lightning indexer from DeepSeek-V3.2: a small scorer that rates how relevant
    each preceding token s is for query token t.

        I[t, s] = sum_j  w[t, j] * ReLU( q[t, j] . k[s] )

    q[t, j] and the scalar weights w[t, j] come from the query token (one per
    indexer head j); k[s] comes from the preceding token and is shared by all
    indexer heads. ReLU replaces softmax, and there are only a few small heads,
    so this is far cheaper than the attention it steers.

    As in the paper, RoPE is applied to part of the indexer's query and key
    dimensions. Without it the indexer could only judge tokens by content and
    would have no way to prefer nearby ones.

    Args:
        d_model: Model width
        n_heads: Number of indexer heads
        head_dim: Dimension of indexer queries and keys
        rope_fraction: Fraction of the query/key dimensions rotated with RoPE (0 = none)
        max_seq_len: Longest supported sequence
    """

    def __init__(self, d_model, n_heads=4, head_dim=16, rope_fraction=0.5, max_seq_len=4096):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.rope_dim = int(head_dim * rope_fraction) // 2 * 2
        if self.rope_dim > 0:
            cos, sin = precompute_rope_freqs(self.rope_dim, max_seq_len)
            self.register_buffer("rope_cos", cos)
            self.register_buffer("rope_sin", sin)
        self.W_q = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.W_k = nn.Linear(d_model, head_dim, bias=False)
        self.W_w = nn.Linear(d_model, n_heads)  # bias lets a head keep a constant weight

    def _partial_rope(self, t, offset):
        """Rotate the first rope_dim dimensions of [..., seq, head_dim]; `offset` = position of the first token."""
        if self.rope_dim == 0:
            return t
        rotated = rotate(t[..., :self.rope_dim], self.rope_cos, self.rope_sin, offset)
        return torch.cat([rotated, t[..., self.rope_dim:]], dim=-1)

    def keys(self, x, offset=0):
        """Indexer keys [B, N, head_dim]; these are what a decoder caches."""
        return self._partial_rope(self.W_k(x), offset)

    def forward(self, x, keys=None, offset=0):
        """
        Args:
            x: query tokens [B, N, d_model]
            keys: indexer keys [B, N_keys, head_dim] (defaults to the keys of x)
            offset: absolute position of the first query token (non-zero when decoding with a cache)

        Returns:
            Index scores [B, N, N_keys]
        """
        B, N, _ = x.shape
        keys = self.keys(x, offset) if keys is None else keys
        q = self.W_q(x).view(B, N, self.n_heads, self.head_dim).transpose(1, 2)   # [B, H_I, N, d_I]
        q = self._partial_rope(q, offset).transpose(1, 2)                         # [B, N, H_I, d_I]
        w = self.W_w(x)                                                    # [B, N, H_I]
        per_head = F.relu(torch.einsum("bqhd,bkd->bqhk", q, keys))         # [B, N, H_I, N_keys]
        return torch.einsum("bqh,bqhk->bqk", w, per_head)


class DeepSeekSparseAttention(nn.Module):
    """
    DeepSeek Sparse Attention (DSA): Multi-head Latent Attention restricted to
    the top-k preceding tokens chosen by a lightning indexer.

        u_t = Attn( h_t, { c_s : I[t, s] in Top-k(I[t, :]) } )

    A sliding window keeps the k most RECENT tokens; DSA keeps the k most
    RELEVANT ones, wherever they are in the context.

    This implementation applies the selection as a mask, which is the clearest
    way to show the mechanism. A production kernel gathers only the selected
    entries, so the attention cost per query is O(k) instead of O(N).

    Args:
        d_model, n_heads, kv_latent_dim, q_latent_dim, rope_head_dim: as in MultiHeadLatentAttention
        top_k: Number of preceding tokens each query may attend to
        indexer_heads, indexer_dim: Size of the lightning indexer
        indexer_rope_fraction: Share of the indexer's query/key dims that get RoPE.
            With 0 the indexer sees content only and cannot prefer nearby tokens.
    """

    def __init__(self, d_model, n_heads, kv_latent_dim, q_latent_dim, rope_head_dim,
                 top_k, indexer_heads=4, indexer_dim=16, max_seq_len=4096, indexer_rope_fraction=0.5):
        super().__init__()
        self.top_k = top_k
        self.dense_warmup = False  # True = attend to everything while the indexer warms up
        self.attn = MultiHeadLatentAttention(d_model, n_heads, kv_latent_dim, q_latent_dim,
                                             rope_head_dim, max_seq_len=max_seq_len)
        self.indexer = LightningIndexer(d_model, indexer_heads, indexer_dim,
                                        rope_fraction=indexer_rope_fraction, max_seq_len=max_seq_len)

    def select_tokens(self, x, cache=None):
        """
        Run the indexer and the top-k selector.

        Returns:
            mask: boolean [B, N, N_keys], True for the selected tokens
            index_scores: [B, N, N_keys]
        """
        N = x.shape[1]
        # The indexer is trained with its own loss, so it sees a detached input
        h = x.detach()
        offset = cache.get("pos", 0) if cache is not None else 0
        keys = self.indexer.keys(h, offset)
        if cache is not None:
            if "k_idx" in cache:
                keys = torch.cat([cache["k_idx"], keys], dim=1)
            cache["k_idx"] = keys
        n_keys = keys.shape[1]

        index_scores = self.indexer(h, keys, offset)
        visible = causal_mask(N, n_keys, x.device)
        if self.dense_warmup:
            return visible.expand_as(index_scores), index_scores
        ranked = index_scores.masked_fill(~visible, float("-inf"))
        top = ranked.topk(min(self.top_k, n_keys), dim=-1).indices
        mask = torch.zeros_like(ranked, dtype=torch.bool).scatter_(-1, top, True)
        return mask & visible, index_scores  # early tokens have fewer than k predecessors

    def forward(self, x, cache=None, return_weights=False):
        mask, _ = self.select_tokens(x, cache)
        return self.attn(x, mask=mask.unsqueeze(1), cache=cache, return_weights=return_weights)

    def forward_with_indexer_loss(self, x):
        """
        Training entry point: returns (output, indexer loss).

        The indexer receives no gradient from the model's main loss (its input is
        detached and top-k is not differentiable), so its alignment loss has to be
        added to the training objective explicitly.
        """
        mask, index_scores = self.select_tokens(x)
        out, weights = self.attn(x, mask=mask.unsqueeze(1), return_weights=True)
        return out, indexer_alignment_loss(index_scores, weights, mask)


def indexer_alignment_loss(index_scores, attn_weights, mask=None):
    """
    Training loss of the lightning indexer: KL divergence between the main
    attention distribution and the indexer's distribution over preceding tokens.

    The target is the attention summed over heads and L1-normalized. With
    `mask` given, both distributions are restricted to the selected tokens
    (the paper's sparse training stage); without it, to all visible tokens
    (the dense warm-up stage).

    Args:
        index_scores: [B, N, N_keys] from the indexer
        attn_weights: [B, H, N, N_keys] from the attention being imitated
        mask: optional boolean [B, N, N_keys]
    """
    N, n_keys = index_scores.shape[-2:]
    if mask is None:
        mask = causal_mask(N, n_keys, index_scores.device).expand_as(index_scores)
    target = attn_weights.detach().sum(dim=1) * mask
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    log_pred = torch.log_softmax(index_scores.masked_fill(~mask, float("-inf")), dim=-1)
    log_pred = log_pred.masked_fill(~mask, 0.0)  # avoid 0 * -inf
    kl = target * (torch.log(target.clamp_min(1e-9)) - log_pred)
    return kl.sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# Gated Attention
# ---------------------------------------------------------------------------

class ZeroCenteredRMSNorm(nn.Module):
    """
    RMSNorm whose learnable scale is stored as (1 + weight) with weight
    initialized to zero. Weight decay then pulls the scale towards 1 instead
    of towards 0, which keeps the norm scales from drifting to large values.
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * (1.0 + self.weight)


class GatedAttention(GroupedQueryAttention):
    """
    Gated attention block in the style of Qwen3-Next / Qwen3.5: ordinary
    (grouped-query) full attention with three stability-oriented changes.

    1. Output gate: the concatenated head outputs Y are multiplied elementwise
       by a sigmoid gate computed from the layer input X, before the output
       projection:  Y' = Y * sigmoid(X W_g)
    2. QK-norm: queries and keys are RMS-normalized per head (zero-centered
       scale), which bounds the attention logits.
    3. Partial RoPE: only the first `rope_fraction` of each head's dimensions
       are rotated; the rest carry no position information.

    Args:
        d_model, n_heads, n_kv_heads, causal: as in GroupedQueryAttention
        rope_fraction: Fraction of each head's dimensions that RoPE rotates
        max_seq_len: Longest supported sequence
    """

    def __init__(self, d_model, n_heads, n_kv_heads=None, rope_fraction=0.25,
                 max_seq_len=4096, causal=True):
        super().__init__(d_model, n_heads, n_kv_heads=n_kv_heads, causal=causal)
        self.W_g = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim)

        self.rope_dim = int(self.head_dim * rope_fraction) // 2 * 2  # must be even
        if self.rope_dim > 0:
            cos, sin = precompute_rope_freqs(self.rope_dim, max_seq_len)
            self.register_buffer("rope_cos", cos)
            self.register_buffer("rope_sin", sin)

    def _partial_rope(self, t, offset):
        if self.rope_dim == 0:
            return t
        rotated = rotate(t[..., :self.rope_dim], self.rope_cos, self.rope_sin, offset)
        return torch.cat([rotated, t[..., self.rope_dim:]], dim=-1)

    def _prepare_qk(self, q, k, offset):
        q, k = self.q_norm(q), self.k_norm(k)
        return self._partial_rope(q, offset), self._partial_rope(k, offset)

    def gate(self, x):
        """Gate values in (0, 1), shape [B, N, n_heads * head_dim]."""
        return torch.sigmoid(self.W_g(x))

    def _finalize(self, out, x):
        return out * self.gate(x)


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------

def _decode_with_cache(module, x):
    """Feed x one token at a time through `module` using a cache."""
    cache = {}
    steps = [module(x[:, t:t + 1], cache=cache) for t in range(x.shape[1])]
    return torch.cat(steps, dim=1), cache


def _is_causal(module, x, t):
    """Changing tokens from position t onward must not change outputs before t."""
    x2 = x.clone()
    x2[:, t:] += torch.randn_like(x2[:, t:])
    return torch.allclose(module(x)[:, :t], module(x2)[:, :t], atol=1e-5)


def _self_check():
    torch.manual_seed(0)
    B, N, d, H = 2, 12, 32, 4
    x = torch.randn(B, N, d)

    modules = {
        "MHA": MultiHeadAttention(d, H),
        "GQA": GroupedQueryAttention(d, H, n_kv_heads=2),
        "MQA": GroupedQueryAttention(d, H, n_kv_heads=1),
        "SWA": SlidingWindowAttention(d, H, n_kv_heads=2, window=4),
        "MLA": MultiHeadLatentAttention(d, H, kv_latent_dim=8, q_latent_dim=16, rope_head_dim=4),
        "DSA": DeepSeekSparseAttention(d, H, kv_latent_dim=8, q_latent_dim=16, rope_head_dim=4, top_k=3),
        "Gated": GatedAttention(d, H, n_kv_heads=2),
        "GQA+RoPE": GroupedQueryAttention(d, H, n_kv_heads=2, rope=True),
        "SWA+RoPE": SlidingWindowAttention(d, H, n_kv_heads=2, window=4, rope=True),
    }
    for name, m in modules.items():
        out = m(x)
        assert out.shape == x.shape, f"{name}: bad shape {out.shape}"
        assert _is_causal(m, x, t=6), f"{name}: not causal"
        stepped, cache = _decode_with_cache(m, x)
        assert torch.allclose(out, stepped, atol=1e-5), f"{name}: cached decode != full forward"
        print(f"  {name}: shape, causality, cached decode OK   (cache floats/batch: {cache_size(cache) // B})")

    # MHA equals PyTorch's scaled_dot_product_attention on the same projections
    mha = modules["MHA"]
    split = lambda t: t.view(B, N, H, d // H).transpose(1, 2)
    ref = F.scaled_dot_product_attention(split(mha.W_q(x)), split(mha.W_k(x)), split(mha.W_v(x)),
                                         is_causal=True)
    ref = mha.W_o(ref.transpose(1, 2).contiguous().view(B, N, d))
    assert torch.allclose(mha(x), ref, atol=1e-5), "MHA != F.scaled_dot_product_attention"
    print("  MHA matches F.scaled_dot_product_attention")

    # GQA equals an MHA whose K/V heads are copies of the shared ones
    gqa = modules["GQA"]
    tiled = MultiHeadAttention(d, H)
    tile = lambda w: w.view(gqa.n_kv_heads, gqa.head_dim, d).repeat_interleave(gqa.n_rep, dim=0).reshape(d, d)
    tiled.load_state_dict({"W_q.weight": gqa.W_q.weight, "W_o.weight": gqa.W_o.weight,
                           "W_k.weight": tile(gqa.W_k.weight), "W_v.weight": tile(gqa.W_v.weight)})
    assert torch.allclose(gqa(x), tiled(x), atol=1e-5), "GQA != MHA with tied K/V heads"
    print("  GQA matches MHA with tied K/V heads")

    # A window covering the whole sequence is full attention; the cache never exceeds the window
    swa_full = SlidingWindowAttention(d, H, n_kv_heads=2, window=N)
    swa_full.load_state_dict(gqa.state_dict())
    assert torch.allclose(swa_full(x), gqa(x), atol=1e-5), "SWA(window=N) != GQA"
    _, swa_cache = _decode_with_cache(modules["SWA"], x)
    assert swa_cache["k"].shape[2] == modules["SWA"].window, "SWA cache not trimmed to window"
    print("  SWA(window>=N) matches GQA; SWA cache is capped at the window")

    # DSA: at most top_k tokens are attended; selecting everything recovers the inner MLA
    dsa = modules["DSA"]
    mask, index_scores = dsa.select_tokens(x)
    assert mask.sum(-1).max().item() == dsa.top_k, "DSA selected more than top_k tokens"
    _, w = dsa(x, return_weights=True)
    assert (w > 0).sum(-1).max().item() <= dsa.top_k, "DSA attends outside the selection"
    dsa_all = DeepSeekSparseAttention(d, H, kv_latent_dim=8, q_latent_dim=16, rope_head_dim=4, top_k=N)
    dsa_all.load_state_dict(dsa.state_dict())
    assert torch.allclose(dsa_all(x), dsa.attn(x), atol=1e-5), "DSA(top_k=N) != MLA"
    loss = indexer_alignment_loss(index_scores, dsa.attn(x, return_weights=True)[1])
    assert torch.isfinite(loss) and loss.item() >= 0, "indexer loss is not a valid KL"
    print("  DSA attends to <= top_k tokens; DSA(top_k>=N) matches its inner MLA; indexer loss OK")

    # Gated attention: QK-norm bounds the logits by sqrt(head_dim) whatever the input scale
    gated = modules["Gated"]
    hd = gated.head_dim
    q = gated.W_q(1000 * x).view(B, N, H, hd).transpose(1, 2)
    k = gated.W_k(1000 * x).view(B, N, gated.n_kv_heads, hd).transpose(1, 2)
    q, k = gated._prepare_qk(q, k, 0)
    logits = (q @ k.repeat_interleave(gated.n_rep, dim=1).transpose(-2, -1)) / math.sqrt(hd)
    assert logits.abs().max().item() <= math.sqrt(hd) + 1e-3, "QK-norm does not bound the logits"
    g = gated.gate(x)
    assert g.min().item() > 0 and g.max().item() < 1, "gate outside (0, 1)"
    print("  Gated attention: logits bounded by sqrt(head_dim); gate in (0, 1)")

    print("All attention_variants checks passed.")


if __name__ == "__main__":
    _self_check()
