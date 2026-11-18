"""
Linear-attention / recurrent sequence mixers used in hybrid LLM architectures,
for educational purposes.

These layers replace the token-to-token attention matrix with a fixed-size
state matrix S (a "fast-weight" associative memory mapping keys to values)
that is updated once per token. Memory is O(1) in sequence length.

Provides:
- StateMixer: shared base class holding the per-token loop (update state, read with query)
- LightningAttention: decayed linear attention      S_t = lambda S_{t-1} + v_t k_t^T
- DeltaNetLayer: delta rule (erase, then write)      S_t = S_{t-1}(I - b_t k_t k_t^T) + b_t v_t k_t^T
- GatedDeltaNet: delta rule + scalar decay per head  S_t = a_t S_{t-1}(I - b_t k_t k_t^T) + b_t v_t k_t^T
- KimiDeltaAttention: delta rule + per-channel decay S_t = S_{t-1} Diag(a_t)(I - b_t k_t k_t^T) + b_t v_t k_t^T

All read out with o_t = S_t q_t. The modules are bare mixers: they map
[B, N, d_model] -> [B, N, d_model] with no normalization or residual, and are
written as explicit per-token loops for clarity (real implementations use
chunkwise-parallel forms).

References:
- Qin et al. (2023). TransNormerLLM (Lightning Attention). https://arxiv.org/abs/2307.14995
- Schlag et al. (2021). Linear Transformers Are Secretly Fast Weight Programmers (delta rule).
  https://arxiv.org/abs/2102.11174
- Yang et al. (2024). Gated Delta Networks: Improving Mamba2 with Delta Rule.
  https://arxiv.org/abs/2412.06464
- Kimi Team (2025). Kimi Linear: An Expressive, Efficient Attention Architecture.
  https://arxiv.org/abs/2510.26692
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class StateMixer(nn.Module):
    """
    Shared scaffolding: project x to per-head queries, keys and values, run a
    recurrent state update token by token, and read out with the query.

    State shape: [B, n_heads, head_dim, head_dim]  (rows = value dims, columns = key dims)
    Layers with a short convolution return the state as a tuple (S, conv_tail).

    Forward:
        x: [B, N, d_model]
        state: optional state from a previous call (for incremental decoding)
        return_state: also return the final state
    """

    def __init__(self, d_model, d_state=32, n_heads=1):
        super().__init__()
        assert d_state % n_heads == 0, "d_state must be divisible by n_heads"
        self.d_state = d_state
        self.n_heads = n_heads
        self.head_dim = d_state // n_heads

        self.proj_q = nn.Linear(d_model, d_state, bias=False)
        self.proj_k = nn.Linear(d_model, d_state, bias=False)
        self.proj_v = nn.Linear(d_model, d_state, bias=False)
        self.out_proj = nn.Linear(d_state, d_model, bias=False)

    def _split(self, t):
        B, N, _ = t.shape
        return t.view(B, N, self.n_heads, self.head_dim)

    def _qkv(self, x, extra):
        """
        Per-head queries, keys, values, each [B, N, H, head_dim], plus any extra
        state a subclass needs to carry between calls (None if it has none).
        """
        raise NotImplementedError

    def _step(self, S, k, v, t, gates):
        """One state update. S: [B, H, hd, hd]; k, v: [B, H, hd]."""
        raise NotImplementedError

    def _gates(self, x):
        """Precompute any data-dependent gates for the whole sequence."""
        return {}

    def _readout(self, o):
        return o

    def forward(self, x, state=None, return_state=False):
        B, N, _ = x.shape
        S, extra = state if isinstance(state, tuple) else (state, None)
        q, k, v, extra = self._qkv(x, extra)
        gates = self._gates(x)

        if S is None:
            S = x.new_zeros(B, self.n_heads, self.head_dim, self.head_dim)
        outputs = []
        for t in range(N):
            S = self._step(S, k[:, t], v[:, t], t, gates)
            outputs.append((S @ q[:, t].unsqueeze(-1)).squeeze(-1))   # o_t = S_t q_t   [B, H, hd]

        out = self._readout(torch.stack(outputs, dim=1)).reshape(B, N, self.d_state)
        out = self.out_proj(out)
        final_state = S if extra is None else (S, extra)
        return (out, final_state) if return_state else out


def _outer(a, b):
    """Batched outer product a b^T for [B, H, hd] tensors -> [B, H, hd, hd]."""
    return a.unsqueeze(-1) * b.unsqueeze(-2)


# ---------------------------------------------------------------------------
# Lightning Attention (decayed linear attention)
# ---------------------------------------------------------------------------

class LightningAttention(StateMixer):
    """
    Lightning Attention in its recurrent (inference) form, from TransNormerLLM:

        S_t = lambda * S_{t-1} + v_t k_t^T
        o_t = S_t q_t

    The state only ever accumulates: old associations fade through the fixed
    decay lambda but are never corrected. lambda is not learned (the paper found
    learned decay unstable); each head gets its own rate,

        lambda_h = exp(-(8 h / H) * (1 - layer_frac))

    so head 0 never forgets and later heads forget faster. Queries and keys
    pass through a Swish kernel, and the readout is RMS-normalized because the
    accumulated state grows with sequence length.

    Simplification: the paper's output gate (O = Norm(...) * U) and positional
    encoding are omitted.

    Args:
        d_model: Model width
        d_state: Total state width (split across heads)
        n_heads: Number of heads
        layer_frac: Depth of this layer in the network, l / L in [0, 1)
    """

    def __init__(self, d_model, d_state=32, n_heads=1, layer_frac=0.0):
        super().__init__(d_model, d_state, n_heads)
        h = torch.arange(n_heads).float()
        self.register_buffer("decay", torch.exp(-(8 * h / n_heads) * (1 - layer_frac)))

    def _qkv(self, x, extra):
        return (self._split(F.silu(self.proj_q(x))),
                self._split(F.silu(self.proj_k(x))),
                self._split(self.proj_v(x)), None)

    def _step(self, S, k, v, t, gates):
        return self.decay.view(1, -1, 1, 1) * S + _outer(v, k)

    def _readout(self, o):
        return o * o.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()


# ---------------------------------------------------------------------------
# Delta-rule family
# ---------------------------------------------------------------------------

class DeltaNetLayer(StateMixer):
    """
    DeltaNet: the state is updated with the delta rule instead of plain accumulation.

        S_t = S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
            = S_{t-1} + beta_t (v_t - S_{t-1} k_t) k_t^T

    S_{t-1} k_t is what the memory currently returns for key k_t. The update
    moves that prediction towards the new value v_t, so writing to an existing
    key REPLACES the old value instead of adding to it. beta_t in (0, 1) is a
    data-dependent writing strength. Keys and queries are L2-normalized so that
    (I - beta k k^T) never amplifies the state.

    Short convolution (conv_size > 1): the memory is addressed by content only,
    so on its own the layer has no way to refer to "the previous token".
    Qwen3-Next's Gated DeltaNet therefore passes the q, k, v projections through
    a depthwise causal convolution over the last 4 tokens (followed by an
    activation) before normalizing; the Kimi Linear paper describes a short
    convolution on queries and keys. `conv_size` enables the Qwen form. It is
    off by default in this class (the textbook delta rule); GatedDeltaNet and
    KimiDeltaAttention default to 4, because without it they fail key-value recall.

    Args:
        d_model: Model width
        d_state: Total state width (split across heads)
        n_heads: Number of heads
        conv_size: Kernel size of the short causal convolution (0 or 1 = none)
    """

    def __init__(self, d_model, d_state=32, n_heads=1, conv_size=0):
        super().__init__(d_model, d_state, n_heads)
        self.proj_beta = nn.Linear(d_model, n_heads)
        self.conv_size = conv_size
        if conv_size > 1:
            # depthwise: every q/k/v channel gets its own filter over the last conv_size tokens
            self.conv = nn.Conv1d(3 * d_state, 3 * d_state, conv_size, groups=3 * d_state, bias=False)

    def _short_conv(self, qkv, tail):
        """Causal depthwise conv over [B, N, 3 * d_state]; `tail` holds the previous conv_size - 1 inputs."""
        inp = qkv.transpose(1, 2)                                          # [B, C, N]
        if tail is None:
            tail = inp.new_zeros(inp.shape[0], inp.shape[1], self.conv_size - 1)
        padded = torch.cat([tail, inp], dim=-1)                            # left context only -> causal
        out = F.silu(self.conv(padded)).transpose(1, 2)                    # [B, N, C]
        return out, padded[:, :, -(self.conv_size - 1):]

    def _qkv(self, x, extra):
        qkv = torch.cat([self.proj_q(x), self.proj_k(x), self.proj_v(x)], dim=-1)
        if self.conv_size > 1:
            qkv, extra = self._short_conv(qkv, extra)
        q, k, v = qkv.split(self.d_state, dim=-1)
        return (F.normalize(self._split(q), dim=-1), F.normalize(self._split(k), dim=-1),
                self._split(v), extra)

    def _beta(self, x):
        return torch.sigmoid(self.proj_beta(x))                          # [B, N, H]

    def _gates(self, x):
        return {"beta": self._beta(x)}

    def _delta_update(self, S, k, v, beta):
        """S + beta (v - S k) k^T"""
        predicted = (S @ k.unsqueeze(-1)).squeeze(-1)                    # what memory returns for k
        return S + beta.view(*beta.shape, 1, 1) * _outer(v - predicted, k)

    def _step(self, S, k, v, t, gates):
        return self._delta_update(S, k, v, gates["beta"][:, t])


class GatedDeltaNet(DeltaNetLayer):
    """
    Gated DeltaNet (used in Qwen3-Next / Qwen 3.5): the delta rule plus a
    data-dependent decay gate.

        S_t = alpha_t S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T

    alpha_t in (0, 1) is ONE scalar per head: alpha -> 1 keeps the memory
    (pure delta rule), alpha -> 0 wipes it. The delta rule gives targeted
    replacement of single associations; the gate gives fast wholesale forgetting.

    Args:
        d_model: Model width
        d_state: Total state width (split across heads)
        n_heads: Number of heads
        conv_size: Kernel size of the short causal convolution on q, k, v (see DeltaNetLayer).
            Defaults to 4 as in Qwen3-Next; pass 0 for the bare update rule, which
            cannot bind a value to the key before it and stalls on key-value recall.
    """

    #: bias so that sigmoid(.) starts near 1, i.e. the layer starts out remembering
    ALPHA_BIAS_INIT = 4.0

    def __init__(self, d_model, d_state=32, n_heads=1, conv_size=4):
        super().__init__(d_model, d_state, n_heads, conv_size)
        self.proj_alpha = nn.Linear(d_model, self._alpha_dim())
        nn.init.constant_(self.proj_alpha.bias, self.ALPHA_BIAS_INIT)

    def _alpha_dim(self):
        return self.n_heads

    def _alpha(self, x):
        """Decay gate, broadcastable over the state: [B, N, H, 1, 1]."""
        B, N, _ = x.shape
        return torch.sigmoid(self.proj_alpha(x)).view(B, N, self.n_heads, 1, 1)

    def _gates(self, x):
        return {"beta": self._beta(x), "alpha": self._alpha(x)}

    def _step(self, S, k, v, t, gates):
        S = gates["alpha"][:, t] * S                                     # forget
        return self._delta_update(S, k, v, gates["beta"][:, t])          # erase + write


class KimiDeltaAttention(GatedDeltaNet):
    """
    Kimi Delta Attention (KDA, from Kimi Linear): Gated DeltaNet with a
    CHANNEL-WISE decay gate.

        S_t = S_{t-1} Diag(alpha_t) (I - beta_t k_t k_t^T) + beta_t v_t k_t^T

    alpha_t is a vector in (0, 1)^head_dim: every key channel of the memory has
    its own forgetting rate, instead of one rate for the whole head.

    Simplification: the paper computes alpha through a low-rank projection; here it
    is a single linear projection. The paper's short convolution on queries and
    keys is available through conv_size (applied to q, k and v, as in Gated DeltaNet).

    Args:
        d_model: Model width
        d_state: Total state width (split across heads)
        n_heads: Number of heads
        conv_size: Kernel size of the short causal convolution (default 4, see GatedDeltaNet)
    """

    def _alpha_dim(self):
        return self.d_state

    def _alpha(self, x):
        """Decay gate over key channels (state columns): [B, N, H, 1, head_dim]."""
        B, N, _ = x.shape
        return torch.sigmoid(self.proj_alpha(x)).view(B, N, self.n_heads, 1, self.head_dim)


# ---------------------------------------------------------------------------
# Self-check
# ---------------------------------------------------------------------------

def _self_check():
    torch.manual_seed(0)
    B, N, d, d_state, H = 2, 10, 32, 16, 2
    x = torch.randn(B, N, d)

    modules = {
        "LightningAttention": LightningAttention(d, d_state, H),
        "DeltaNetLayer": DeltaNetLayer(d, d_state, H),
        "GatedDeltaNet": GatedDeltaNet(d, d_state, H, conv_size=0),
        "KimiDeltaAttention": KimiDeltaAttention(d, d_state, H, conv_size=0),
        "GatedDeltaNet+conv": GatedDeltaNet(d, d_state, H),
        "KimiDeltaAttention+conv": KimiDeltaAttention(d, d_state, H),
    }
    for name, m in modules.items():
        out, state = m(x, return_state=True)
        S = state[0] if isinstance(state, tuple) else state   # conv layers also carry a conv tail
        assert out.shape == x.shape, f"{name}: bad shape {out.shape}"
        assert S.shape == (B, H, d_state // H, d_state // H), f"{name}: bad state shape"

        # Causal: changing later tokens leaves earlier outputs untouched
        x2 = x.clone()
        x2[:, 5:] += torch.randn_like(x2[:, 5:])
        assert torch.allclose(out[:, :5], m(x2)[:, :5], atol=1e-5), f"{name}: not causal"

        # Token-by-token decoding with a carried state equals the full pass
        s, steps = None, []
        for t in range(N):
            o, s = m(x[:, t:t + 1], state=s, return_state=True)
            steps.append(o)
        assert torch.allclose(out, torch.cat(steps, dim=1), atol=1e-5), f"{name}: stepwise != full"
        print(f"  {name}: shape, causality, stepwise decode OK   (state floats/batch: {S.numel() // B})")

    # With the decay gate held at 1, Gated DeltaNet and KDA are exactly DeltaNet
    delta = modules["DeltaNetLayer"]
    for name in ("GatedDeltaNet", "KimiDeltaAttention"):
        gated = modules[name]
        gated.load_state_dict(delta.state_dict(), strict=False)
        nn.init.zeros_(gated.proj_alpha.weight)
        nn.init.constant_(gated.proj_alpha.bias, 50.0)   # sigmoid(50) == 1 in float32
        assert torch.allclose(gated(x), delta(x), atol=1e-5), f"{name}(alpha=1) != DeltaNet"
    print("  GatedDeltaNet and KimiDeltaAttention with alpha=1 match DeltaNetLayer")

    # Delta rule overwrites: writing a new value to an existing key replaces the old one
    k = F.normalize(torch.randn(1, 1, 8), dim=-1)
    v1, v2 = torch.randn(1, 1, 8), torch.randn(1, 1, 8)
    one = torch.ones(1, 1)
    S = torch.zeros(1, 1, 8, 8)
    for v in (v1, v2):
        S = delta._delta_update(S, k, v, one)
    recalled = (S @ k.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(recalled, v2, atol=1e-5), "delta rule did not overwrite"
    print("  Delta rule overwrites an existing key with the new value")

    assert modules["GatedDeltaNet+conv"].conv_size == 4 and modules["KimiDeltaAttention+conv"].conv_size == 4, \
        "the short convolution must be on by default"
    print("  GatedDeltaNet and KimiDeltaAttention use the short convolution by default")

    print("All sequence_mixers checks passed.")


if __name__ == "__main__":
    _self_check()
