from nbbuild import Notebook

nb = Notebook("05_Hybrid_Linear_Attention.ipynb")

nb.md(r"""
# Attention Variants 5: Hybrid Architectures and Linear Attention

Every variant so far still computes a token-to-token attention matrix, so cost grows with context
length. The models in this notebook go further: **most layers do not use attention at all**. They
use a recurrent mixer with a fixed-size state, and keep a full-attention layer only every few
layers for exact retrieval.

| Model | Cheap layers | Full-attention layers | Ratio |
|---|---|---|---|
| Qwen3-Next, Qwen 3.5 | Gated DeltaNet | Gated attention ([notebook 4](04_Gated_Attention.ipynb)) | 3 : 1 |
| Kimi Linear | Kimi Delta Attention | Gated MLA ([notebook 2](02_Multi_Head_Latent_Attention.ipynb)) | 3 : 1 |
| Ling 2.5 | Lightning Attention | MLA | not stated in the article |
| Nemotron 3 Nano / Super | Mamba-2 | Self-attention | not stated in the article |

We will:
1. Replace the attention matrix with a state matrix (linear attention)
2. See why plain accumulation fails, and how the delta rule fixes it
3. Add decay gates: Gated DeltaNet (one per head) and Kimi Delta Attention (one per channel)
4. Compare all four update rules on overwrite and recall
5. Measure memory and per-token cost against softmax attention
6. Assemble a 3:1 hybrid stack

Mamba-2, the state-space alternative used by Nemotron, is covered in the
[Nemotron-3 replication notebook](../../07_Model_Replications/02_Nemotron3_Super.ipynb).

The implementations live in `src/models/sequence_mixers.py`.

**References:**
- Qin et al. (2023). *TransNormerLLM* (Lightning Attention). https://arxiv.org/abs/2307.14995
- Yang et al. (2024). *Gated Delta Networks: Improving Mamba2 with Delta Rule.* https://arxiv.org/abs/2412.06464
- Kimi Team (2025). *Kimi Linear: An Expressive, Efficient Attention Architecture.* https://arxiv.org/abs/2510.26692
- Raschka (2026). *A Visual Guide to Attention Variants in Modern LLMs.* https://magazine.sebastianraschka.com/p/visual-attention-variants
""")

nb.setup("""
from src.models.attention_variants import MultiHeadAttention, GatedAttention, cache_size
from src.models.sequence_mixers import (
    StateMixer, LightningAttention, DeltaNetLayer, GatedDeltaNet, KimiDeltaAttention,
)
""")

nb.md(r"""
## 1. From an Attention Matrix to a State Matrix

Drop the softmax from attention and the output for token $t$ is

$o_t = \sum_{s \le t} v_s (k_s \cdot q_t) = \left(\sum_{s \le t} v_s k_s^T\right) q_t = S_t q_t$

The sum in brackets does not depend on the query. It is a matrix $S_t$ that can be kept as a running
**state** and updated once per token:

$S_t = S_{t-1} + v_t k_t^T \qquad o_t = S_t q_t$

This is **linear attention**. $S$ acts as an associative memory: writing adds the outer product
$v k^T$, and reading with a query similar to $k$ returns something close to $v$.

| | Softmax attention | Linear attention |
|---|---|---|
| What is kept | Keys and values of every token | One $d_v \times d_k$ matrix per head |
| Memory vs context length | Grows linearly | Constant |
| Cost of one new token | Grows with context | Constant |
| Retrieval | Exact (looks at every token) | Lossy (everything is superimposed in $S$) |

**Lightning Attention** is this recurrence with a fixed decay $\lambda$ per head:
$S_t = \lambda S_{t-1} + v_t k_t^T$. The article names it as the linear layer of Ling 2.5 without giving
equations, so the implementation here follows its definition in the TransNormerLLM paper.
""")

nb.md(r"""
All layers in this notebook share one base class, `StateMixer`, which holds the loop: for each
token, update the state, then read it with the query. The variants differ only in `_step`.
""")

nb.code(r"""
print(inspect.getsource(StateMixer))
print(inspect.getsource(LightningAttention))
""")

nb.code(r"""
d_model, d_state, n_heads, seq_len = 64, 32, 4, 16
x = torch.randn(1, seq_len, d_model)

lightning = LightningAttention(d_model, d_state, n_heads)
out, state = lightning(x, return_state=True)

print(f"Output: {tuple(out.shape)}")
print(f"State:  {tuple(state.shape)}  [batch, heads, value dims, key dims]  -> {state.numel()} floats, for any sequence length")
print(f"Per-head decay lambda: {[round(v, 3) for v in lightning.decay.tolist()]}  (head 0 never forgets)")

# Token-by-token decoding carries only the state
s, steps = None, []
for t in range(seq_len):
    o, s = lightning(x[:, t:t + 1], state=s, return_state=True)
    steps.append(o)
print(f"Stepwise decode matches full pass: {torch.allclose(out, torch.cat(steps, dim=1), atol=1e-5)}")
""")

nb.md(r"""
## 2. The Problem with Accumulation, and the Delta Rule

Plain accumulation can only **add**. Suppose key $k$ was stored with value $v_1$, and later the same key
should map to $v_2$. After both writes the memory returns $v_1 + v_2$: the old association is still
there and corrupts the new one. The fixed decay $\lambda$ fades everything equally and cannot target
one association.

The **delta rule** fixes this. Before writing, check what the memory currently returns for $k$, and
write only the **difference** to the target:

$S_t = S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^T$

Rearranged, this is an erase followed by a write:

$S_t = S_{t-1}(I - \beta_t k_t k_t^T) + \beta_t v_t k_t^T$

The factor $(I - \beta_t k_t k_t^T)$ removes whatever was stored along direction $k_t$; then the new value is
written. $\beta_t \in (0, 1)$ is a learned, data-dependent writing strength. Keys are L2-normalized so the
erase never amplifies the state.
""")

nb.code(r"""
print(inspect.getsource(DeltaNetLayer))
""")

nb.code(r"""
def write_accumulate(S, k, v):
    return S + torch.outer(v, k)

def write_delta(S, k, v, beta=1.0):
    return S + beta * torch.outer(v - S @ k, k)

set_seed(0)
dim = 16
k = F.normalize(torch.randn(dim), dim=0)
v1, v2 = torch.randn(dim), torch.randn(dim)

S_acc = write_accumulate(write_accumulate(torch.zeros(dim, dim), k, v1), k, v2)
S_delta = write_delta(write_delta(torch.zeros(dim, dim), k, v1), k, v2)

print("Store k -> v1, then update k -> v2, then read k:")
print(f"  accumulation: error vs v2 = {(S_acc @ k - v2).norm().item():.4f}   (returns v1 + v2)")
print(f"  delta rule:   error vs v2 = {(S_delta @ k - v2).norm().item():.4f}   (returns v2)")
""")

nb.md(r"""
## 3. Gating: Gated DeltaNet and Kimi Delta Attention

The delta rule replaces one association at a time. It has no way to clear the memory quickly, for
example when the topic changes. **Gated DeltaNet** (Qwen3-Next, Qwen 3.5) adds a decay gate $\alpha_t$:

$S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^T) + \beta_t v_t k_t^T$

| Gate | Range | Role |
|---|---|---|
| $\alpha_t$ | $(0, 1)$ | How much of the old state is **kept** ($\alpha \to 1$ pure delta rule, $\alpha \to 0$ wipe) |
| $\beta_t$ | $(0, 1)$ | How strongly the new association is **written** |

The update rules of this family differ in which of the two mechanisms they have:

| Method | Update rule | Decay | Delta rule |
|---|---|---|---|
| Linear attention | $S_t = S_{t-1} + v_t k_t^T$ | no | no |
| Lightning Attention | $S_t = \lambda S_{t-1} + v_t k_t^T$ | fixed | no |
| Mamba-2 | $S_t = \alpha_t S_{t-1} + v_t k_t^T$ | learned | no |
| DeltaNet | $S_t = S_{t-1}(I - \beta_t k_t k_t^T) + \beta_t v_t k_t^T$ | no | yes |
| Gated DeltaNet | $S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^T) + \beta_t v_t k_t^T$ | learned, per head | yes |
| Kimi Delta Attention | $S_t = S_{t-1}\text{Diag}(\alpha_t)(I - \beta_t k_t k_t^T) + \beta_t v_t k_t^T$ | learned, per channel | yes |

In Gated DeltaNet $\alpha_t$ is a **scalar per head**: the whole memory of a head decays at one rate.
**Kimi Delta Attention** (KDA) makes it a **vector** with one entry per key channel, so different
parts of the memory can be forgotten at different rates.

**One more ingredient: a short convolution.** The state is addressed by content only, so these
layers have no direct way to refer to "the previous token". Qwen3-Next's Gated DeltaNet therefore
passes $q$, $k$ and $v$ through a depthwise causal convolution over the last 4 tokens before
normalizing, and the Kimi Linear paper describes a short convolution on queries and keys. The classes below take it as
`conv_size`, which defaults to 4 for Gated DeltaNet and Kimi Delta Attention. This notebook passes
`conv_size=0` to show the bare update rules.
[Notebook 6](06_Training_Comparison.ipynb) trains these layers with and without it, and the
difference is large.
""")

nb.code(r"""
print(inspect.getsource(GatedDeltaNet))
print(inspect.getsource(KimiDeltaAttention))
""")

nb.code(r"""
gdn = GatedDeltaNet(d_model, d_state, n_heads, conv_size=0)
kda = KimiDeltaAttention(d_model, d_state, n_heads, conv_size=0)

print(f"{'':<22}{'alpha gate shape':<22}{'parameters':>10}")
for name, layer in [("Gated DeltaNet", gdn), ("Kimi Delta Attention", kda)]:
    alpha = layer._alpha(x)
    print(f"{name:<22}{str(tuple(alpha.shape)):<22}{sum(p.numel() for p in layer.parameters()):>10,}")
print("\nalpha shape is [batch, tokens, heads, 1, channels]: 1 value per head vs one per key channel")

# Selective forgetting: store two associations on different key channels, then decay
dim = 8
S = torch.zeros(dim, dim)
k_a, k_b = torch.eye(dim)[0], torch.eye(dim)[5]          # two orthogonal keys
v_a, v_b = torch.randn(dim), torch.randn(dim)
S = write_delta(write_delta(S, k_a, v_a), k_b, v_b)

scalar_alpha = 0.1                                       # Gated DeltaNet: one rate for everything
channel_alpha = torch.ones(dim); channel_alpha[0] = 0.1  # KDA: forget channel 0 only

for name, S_decayed in [("scalar gate (GDN)", scalar_alpha * S), ("channel-wise gate (KDA)", S * channel_alpha)]:
    keep_a = (S_decayed @ k_a).norm() / v_a.norm()
    keep_b = (S_decayed @ k_b).norm() / v_b.norm()
    print(f"  {name:<24} association A kept: {keep_a:.0%}   association B kept: {keep_b:.0%}")
""")

nb.md(r"""
The scalar gate can only fade both associations together. The channel-wise gate removes A and
leaves B intact.

## 4. The Update Rules Compared

A small memory test, run directly on the update rules (no learned weights). We store a sequence of
key-value pairs in a $32 \times 32$ state, then **overwrite** the first half of the keys with new values,
and finally read every key back.

The keys are random unit vectors, so they overlap slightly even when there are few of them.
""")

nb.code(r"""
def run_memory_test(rule, n_pairs, dim=32, trials=20):
    # Mean relative recall error after storing n_pairs, overwriting half, and reading all back
    errs = []
    for _ in range(trials):
        keys = F.normalize(torch.randn(n_pairs, dim), dim=-1)
        values = torch.randn(n_pairs, dim)
        new_values = torch.randn(n_pairs // 2, dim)

        S = torch.zeros(dim, dim)
        for k, v in zip(keys, values):
            S = rule(S, k, v)
        for k, v in zip(keys[:n_pairs // 2], new_values):        # overwrite first half
            S = rule(S, k, v)

        target = torch.cat([new_values, values[n_pairs // 2:]])
        recalled = keys @ S.T
        errs.append(((recalled - target).norm(dim=-1) / target.norm(dim=-1)).mean().item())
    return sum(errs) / len(errs)

rules = {
    "Linear attention (accumulate)": lambda S, k, v: S + torch.outer(v, k),
    "Lightning (decay 0.9)":         lambda S, k, v: 0.9 * S + torch.outer(v, k),
    "DeltaNet (beta = 1)":           lambda S, k, v: write_delta(S, k, v),
    "Gated DeltaNet (alpha = 0.98)": lambda S, k, v: write_delta(0.98 * S, k, v),
}

set_seed(0)
pair_counts = [4, 8, 16, 32, 64]
results = {name: [run_memory_test(rule, n) for n in pair_counts] for name, rule in rules.items()}

print(f"{'recall error after overwrite':<32}" + "".join(f"{n:>8}" for n in pair_counts) + "   <- pairs stored (state is 32 x 32)")
for name, errs in results.items():
    print(f"{name:<32}" + "".join(f"{e:>8.2f}" for e in errs))

plt.figure(figsize=(7.5, 4))
for name, errs in results.items():
    plt.plot(pair_counts, errs, marker="o", label=name)
plt.axvline(32, color="gray", linestyle=":", alpha=0.7)
plt.xscale("log", base=2)
plt.xlabel("Key-value pairs stored")
plt.ylabel("Relative recall error")
plt.title("Recall after overwriting half the keys")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
""")

nb.md(r"""
Three things show up:

- **Accumulation fails even with 4 pairs.** Every overwritten key returns old value plus new value.
  A fixed decay helps only by fading the old values along with everything else.
- **The delta rule is several times more accurate when the state has room.** Its error is not zero
  because random keys are not orthogonal: erasing along one key also removes a little of its
  neighbours. With orthogonal keys the recall is exact, as in Section 2.
- **Every rule degrades as the number of pairs approaches the state dimension (32).** Past that
  point the delta rule has no advantage left over decayed accumulation.

A fixed state has a fixed capacity. That limit is the reason hybrids keep some full-attention layers.

## 5. Memory and Cost vs Softmax Attention

We decode token by token and track what each layer has to keep, and how long one new token takes.
""")

nb.code(r"""
d_model, n_heads = 64, 4
layers = {
    "Softmax attention (MHA)": MultiHeadAttention(d_model, n_heads),
    "Lightning Attention": LightningAttention(d_model, d_state=64, n_heads=n_heads),
    "Gated DeltaNet": GatedDeltaNet(d_model, d_state=64, n_heads=n_heads, conv_size=0),
    "Kimi Delta Attention": KimiDeltaAttention(d_model, d_state=64, n_heads=n_heads, conv_size=0),
}

n_tokens, checkpoints = 2048, [128, 256, 512, 1024, 2048]
xs = torch.randn(1, n_tokens, d_model)

memory = {name: [] for name in layers}
step_ms = {name: [] for name in layers}
with torch.no_grad():
    for name, layer in layers.items():
        is_attn = isinstance(layer, MultiHeadAttention)
        carry = {} if is_attn else None
        t0 = time.perf_counter()
        for t in range(n_tokens):
            if is_attn:
                layer(xs[:, t:t + 1], cache=carry)
            else:
                _, carry = layer(xs[:, t:t + 1], state=carry, return_state=True)
            if t + 1 in checkpoints:
                # average time per token over the most recent stretch
                elapsed, t0 = time.perf_counter() - t0, time.perf_counter()
                prev = checkpoints[checkpoints.index(t + 1) - 1] if t + 1 != checkpoints[0] else 0
                step_ms[name].append(1000 * elapsed / (t + 1 - prev))
                memory[name].append(cache_size(carry) if is_attn else carry.numel())

print(f"{'floats kept after N tokens':<28}" + "".join(f"{n:>9}" for n in checkpoints))
for name in layers:
    print(f"{name:<28}" + "".join(f"{m:>9,}" for m in memory[name]))

print(f"\n{'ms per new token near N':<28}" + "".join(f"{n:>9}" for n in checkpoints))
for name in layers:
    print(f"{name:<28}" + "".join(f"{m:>9.3f}" for m in step_ms[name]))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for name in layers:
    axes[0].plot(checkpoints, memory[name], marker="o", label=name)
    axes[1].plot(checkpoints, step_ms[name], marker="o", label=name)
axes[0].set_ylabel("Floats kept (one layer)")
axes[0].set_title("Memory: KV cache vs fixed state")
axes[0].set_yscale("log")
axes[1].set_ylabel("ms per new token")
axes[1].set_title("Cost of decoding one more token (CPU)")
for ax in axes:
    ax.set_xlabel("Tokens decoded so far")
    ax.set_xscale("log", base=2)
    ax.grid(alpha=0.3)
axes[0].legend()
plt.tight_layout()
plt.show()
""")

nb.md(r"""
The attention cache grows with every token, and the time for the next token rises with it. The
state-based layers keep the same number of floats and take about the same time per token at any
context length. Absolute timings on a small CPU example are noisy and will differ between
machines; the trend is the point.

## 6. A 3:1 Hybrid Stack

A fixed-size state cannot hold everything, so exact retrieval from far back in the context is where
linear layers are weakest. Full attention is good at exactly that. Hybrid models interleave the
two: Qwen3-Next and Kimi Linear repeat **three linear layers, then one full-attention layer**.

Below is a small stack in the Qwen pattern, using Gated DeltaNet and the gated attention block
from notebook 4, each wrapped with pre-norm and a residual connection.
""")

nb.code(r"""
class Block(nn.Module):
    # Pre-norm + residual around any sequence mixer
    def __init__(self, mixer, d_model):
        super().__init__()
        self.norm = nn.RMSNorm(d_model)
        self.mixer = mixer

    def forward(self, x):
        return x + self.mixer(self.norm(x))


def build_hybrid(d_model, n_cycles, linear_per_cycle=3, n_heads=4, d_state=64):
    blocks = []
    for _ in range(n_cycles):
        blocks += [Block(GatedDeltaNet(d_model, d_state, n_heads, conv_size=0), d_model) for _ in range(linear_per_cycle)]
        blocks.append(Block(GatedAttention(d_model, n_heads, n_kv_heads=1), d_model))
    return nn.Sequential(*blocks)


hybrid = build_hybrid(d_model=64, n_cycles=2)
x = torch.randn(2, 32, 64)
print(f"Hybrid stack: {tuple(x.shape)} -> {tuple(hybrid(x).shape)}")
print("Layer pattern:", " ".join("A" if isinstance(b.mixer, GatedAttention) else "L" for b in hybrid),
      "  (L = Gated DeltaNet, A = gated attention)")

# Memory to carry while decoding: fixed states for L layers, a growing KV cache for A layers
n_linear = sum(isinstance(b.mixer, GatedDeltaNet) for b in hybrid)
n_attn = len(hybrid) - n_linear
state_floats = n_linear * 4 * 16 * 16                    # heads x head_dim x head_dim
kv_per_token = 2 * 1 * 16                                # K and V, 1 K/V head, head_dim 16
mha_per_token = 2 * 4 * 16

print(f"\n{'context':>8} | {'all-attention (MHA) stack':>25} | {'3:1 hybrid':>10} | {'hybrid / all-attention':>22}")
print("-" * 76)
for n in [256, 4_096, 65_536]:
    all_attn = len(hybrid) * mha_per_token * n
    hyb = state_floats + n_attn * kv_per_token * n
    print(f"{n:>8,} | {all_attn:>25,} | {hyb:>10,} | {hyb / all_attn:>22.1%}")
""")

nb.md(r"""
Only one layer in four keeps a cache that grows with context, and that layer uses grouped-query
attention, so its cache is small as well. The linear layers contribute a constant.

The article notes the trade-off: these hybrids are more efficient on long contexts, at some cost in
modeling performance compared with full attention in every layer, and with more implementation
complexity.

## 7. Key Takeaways

1. **Linear attention replaces the attention matrix with a state matrix.** $S_t$ is an associative memory of fixed size, updated once per token and read with the query, so memory and per-token cost do not grow with context.

2. **Plain accumulation cannot overwrite.** Storing a new value under an existing key adds to the old one. Lightning Attention only fades the whole state with a fixed decay.

3. **The delta rule erases before it writes.** $S_t = S_{t-1}(I - \beta_t k_t k_t^T) + \beta_t v_t k_t^T$ replaces the value stored under $k_t$.

4. **Gated DeltaNet adds a learned decay gate per head; Kimi Delta Attention makes it per channel.** The first can clear a head's memory quickly, the second can forget parts of it selectively.

5. **A fixed state has fixed capacity.** Recall degrades once the number of stored associations approaches the state dimension, which is why hybrids keep a full-attention layer every few layers (3:1 in Qwen3-Next and Kimi Linear).

### Series Recap

| Notebook | Variant | What it changes |
|---|---|---|
| [1](01_MHA_to_GQA.ipynb) | GQA | Fewer K/V heads in the cache |
| [2](02_Multi_Head_Latent_Attention.ipynb) | MLA | A compressed latent in the cache |
| [3](03_Sliding_Window_and_Sparse.ipynb) | Sliding window, DSA | Fewer tokens attended per query |
| [4](04_Gated_Attention.ipynb) | Gated attention | Stability and expressiveness of the full-attention block |
| 5 | Gated DeltaNet, KDA, Lightning | No attention matrix in most layers |

[Notebook 6](06_Training_Comparison.ipynb) trains a small model with every variant from this
series and compares them on language modeling and key-value recall.

### Further Reading

- Katharopoulos et al. (2020). *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention.* https://arxiv.org/abs/2006.16236
- Schlag et al. (2021). *Linear Transformers Are Secretly Fast Weight Programmers.* https://arxiv.org/abs/2102.11174
- Yang et al. (2024). *Gated Delta Networks.* https://arxiv.org/abs/2412.06464
- Kimi Team (2025). *Kimi Linear.* https://arxiv.org/abs/2510.26692
- Related notebooks: [Qwen 3.5 replication](../../07_Model_Replications/03_Qwen3_5.ipynb), [Nemotron-3 Super replication](../../07_Model_Replications/02_Nemotron3_Super.ipynb) (Mamba-2)
""")

nb.save()
