from nbbuild import Notebook

nb = Notebook("03_Sliding_Window_and_Sparse.ipynb")

nb.md(r"""
# Attention Variants 3: Sliding Window and Sparse Attention

[GQA](01_MHA_to_GQA.ipynb) and [MLA](02_Multi_Head_Latent_Attention.ipynb) make each cached token
cheaper. This notebook covers the other lever: letting each query attend to **fewer tokens**.

- **Sliding Window Attention (SWA)** keeps the most *recent* tokens. The rule is fixed by position.
- **DeepSeek Sparse Attention (DSA)** keeps the most *relevant* tokens. The rule is learned.

We will:
1. Build the sliding-window mask and see how it caps the KV cache
2. Measure how information still crosses the whole sequence when local layers are stacked, and why models interleave global layers
3. Implement DSA's lightning indexer and top-k token selector
4. Train the indexer to imitate the attention it steers
5. Compare what each method stores and computes as the context grows

The implementations live in `src/models/attention_variants.py`.

**References:**
- Beltagy et al. (2020). *Longformer: The Long-Document Transformer.* https://arxiv.org/abs/2004.05150
- Gemma Team (2025). *Gemma 3 Technical Report.* https://arxiv.org/abs/2503.19786
- DeepSeek-AI (2025). *DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention.* https://github.com/deepseek-ai/DeepSeek-V3.2-Exp
- Raschka (2026). *A Visual Guide to Attention Variants in Modern LLMs.* https://magazine.sebastianraschka.com/p/visual-attention-variants
""")

nb.setup("""
from src.models.attention_variants import (
    GroupedQueryAttention, SlidingWindowAttention, MultiHeadLatentAttention,
    LightningIndexer, DeepSeekSparseAttention, indexer_alignment_loss,
    causal_mask, sliding_window_mask, cache_size,
)
""")

nb.md(r"""
## 1. Two Ways to Make Attention Cheaper

| Lever | Variants | What shrinks |
|---|---|---|
| Store less **per token** | GQA, MLA | Size of each cache entry |
| Attend to **fewer tokens** | Sliding window, DSA | Number of entries each query reads |

The two levers are independent and are combined in practice: Gemma 3 uses GQA with sliding windows,
and DeepSeek-V3.2 uses MLA with DSA.

## 2. Sliding Window Attention

In full causal attention, token $t$ attends to tokens $0 \dots t$. With a window of size $w$ it attends only
to tokens $t - w + 1 \dots t$:

$M_{t,s} = 1 \text{ if } 0 \le t - s < w, \text{ else } 0$

The attention computation is unchanged. Only the mask differs.
""")

nb.code(r"""
print(inspect.getsource(sliding_window_mask))
print(inspect.getsource(SlidingWindowAttention))
""")

nb.code(r"""
n = 16
masks = [("Full causal", causal_mask(n))] + [(f"Window = {w}", sliding_window_mask(n, w)) for w in (8, 4, 2)]

fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
for ax, (title, m) in zip(axes, masks):
    ax.imshow(m.int(), cmap="Blues", vmin=0, vmax=1)
    ax.set_title(f"{title}\n{int(m.sum())} attended pairs")
    ax.set_xlabel("Key position")
axes[0].set_ylabel("Query position")
plt.tight_layout()
plt.show()
""")

nb.md(r"""
### The cache stops growing

A key that has left the window can never be attended to again, so it can be deleted. The cache of a
sliding-window layer holds at most $w$ tokens, however long the context gets.
""")

nb.code(r"""
d_model, n_heads, n_kv_heads, window, n_tokens = 64, 8, 2, 16, 96
x = torch.randn(1, n_tokens, d_model)

full = GroupedQueryAttention(d_model, n_heads, n_kv_heads)
local = SlidingWindowAttention(d_model, n_heads, n_kv_heads, window=window)

sizes = {"Full attention (GQA)": [], f"Sliding window (w={window})": []}
for (name, trace), layer in zip(sizes.items(), (full, local)):
    cache, outs = {}, []
    for t in range(n_tokens):
        outs.append(layer(x[:, t:t + 1], cache=cache))
        trace.append(cache_size(cache))
    same = torch.allclose(torch.cat(outs, dim=1), layer(x), atol=1e-5)
    print(f"{name:<24} final cache: {trace[-1]:>5} floats | cached decode == full forward: {same}")

plt.figure(figsize=(7, 3.8))
for name, trace in sizes.items():
    plt.plot(range(1, n_tokens + 1), trace, label=name)
plt.axvline(window, color="gray", linestyle=":", alpha=0.7)
plt.xlabel("Tokens decoded")
plt.ylabel("Cache size (floats, one layer)")
plt.title("A sliding-window layer has a constant-size cache")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
""")

nb.md(r"""
## 3. Local and Global Layers

A single local layer cannot see beyond its window. Stacking helps: after one layer, token $t$ holds
information from $w$ tokens; the next layer reads those enriched tokens, so the **receptive field**
grows by $w - 1$ per layer. After $L$ local layers it is $L(w - 1) + 1$ tokens.

That growth is linear in depth, and information from far away has to be relayed through many
intermediate tokens. So models that use sliding windows interleave a few **global** (full attention)
layers:

| Model | Local : global | Window |
|---|---|---|
| Gemma 2 | 1 : 1 | 4096 |
| Gemma 3 | 5 : 1 | 1024 |
| Xiaomi MiMo-V2-Flash | 5 : 1 | 128 |
| OLMo 3, Arcee Trinity | 3 : 1 | not stated in the article |

We can compute the receptive field exactly by composing the masks: if layer $l$ lets $t$ read $s$, and
layer $l-1$ lets $s$ read $r$, then after both layers $t$ depends on $r$.
""")

nb.code(r"""
def receptive_field(layer_masks):
    # Compose boolean masks layer by layer; row t marks every input token that can influence t
    reach = torch.eye(layer_masks[0].shape[0])
    history = []
    for m in layer_masks:
        reach = ((m.float() @ reach) > 0).float()
        history.append(reach.clone())
    return history

n, w, n_layers = 64, 4, 6
local_m, global_m = sliding_window_mask(n, w), causal_mask(n)

stacks = {
    "6 local layers": [local_m] * 6,
    "5 local + 1 global (5:1)": [local_m] * 5 + [global_m],
}

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (name, masks) in zip(axes, stacks.items()):
    seen = [int(r[-1].sum()) for r in receptive_field(masks)]   # tokens visible to the LAST token
    ax.bar(range(1, n_layers + 1), seen, color=["tab:blue"] * 5 + ["tab:blue" if "6 local" in name else "tab:red"])
    ax.axhline(n, color="gray", linestyle=":")
    ax.set_title(name)
    ax.set_xlabel("After layer")
    for i, s in enumerate(seen):
        ax.text(i + 1, s + 1, str(s), ha="center")
    print(f"{name:<26} tokens visible to the last token after each layer: {seen}")
axes[0].set_ylabel(f"Receptive field (of {n} tokens)")
plt.tight_layout()
plt.show()
""")

nb.md(r"""
With local layers only, the last token sees $l(w - 1) + 1$ tokens after $l$ layers: 4, 7, 10, ... One
global layer closes the gap in a single step.

### What the mix costs

Local layers cache $w$ tokens and global layers cache all $N$. For a repeating pattern of $a$ local
layers and $b$ global layers, the cache relative to an all-global model is

$\frac{a \cdot \min(w, N) + b \cdot N}{(a + b) \cdot N}$
""")

nb.code(r"""
def cache_fraction(n_local, n_global, window, n_tokens):
    return (n_local * min(window, n_tokens) + n_global * n_tokens) / ((n_local + n_global) * n_tokens)

configs = [("Gemma 2 (1:1, w=4096)", 1, 1, 4096), ("Gemma 3 (5:1, w=1024)", 5, 1, 1024),
           ("MiMo-V2-Flash (5:1, w=128)", 5, 1, 128)]
contexts = [1_024, 8_192, 32_768, 131_072]

print(f"{'KV cache vs all-global':<28}" + "".join(f"{n:>10,}" for n in contexts) + "   <- context length")
for name, a, b, w in configs:
    print(f"{name:<28}" + "".join(f"{cache_fraction(a, b, w, n):>10.1%}" for n in contexts))
""")

nb.md(r"""
The saving grows with context length and approaches the share of global layers ($1/2$ for a 1:1
pattern, $1/6$ for 5:1). The global layers that remain are what dominates the cache on long contexts.

## 4. DeepSeek Sparse Attention

A sliding window assumes the relevant tokens are the recent ones. That is often wrong on long
contexts: the definition a model needs may be 50,000 tokens back. DSA drops the assumption and
**learns** which tokens to keep.

It has two parts:

**Lightning indexer.** A small scorer that rates every preceding token $s$ for the query token $t$:

$I_{t,s} = \sum_{j=1}^{H^I} w_{t,j} \cdot \text{ReLU}(q_{t,j} \cdot k_s)$

It has few heads ($H^I$), small vectors, and ReLU instead of softmax, so it is much cheaper than the
attention it steers.
As in the paper, part of the indexer's query and key dimensions are rotated with RoPE, so it can
weigh position as well as content. [Notebook 6](06_Training_Comparison.ipynb) shows what happens
when an indexer sees content only.

**Token selector.** Keep the $k$ highest-scoring tokens and run normal attention over just those:

$u_t = \text{Attn}(h_t, \{c_s \mid I_{t,s} \in \text{Top-k}(I_{t,:})\})$

In DeepSeek-V3.2 the attention is MLA and $k = 2048$, for contexts of up to 128K tokens.
""")

nb.code(r"""
print(inspect.getsource(LightningIndexer))
print(inspect.getsource(DeepSeekSparseAttention))
""")

nb.code(r"""
d_model, n_heads, n, top_k = 64, 4, 24, 4

dsa = DeepSeekSparseAttention(d_model, n_heads, kv_latent_dim=16, q_latent_dim=32,
                              rope_head_dim=8, top_k=top_k)
x = torch.randn(1, n, d_model)

out, weights = dsa(x, return_weights=True)
selected, index_scores = dsa.select_tokens(x)

print(f"Output:        {tuple(out.shape)}")
print(f"Index scores:  {tuple(index_scores.shape)}  [batch, queries, keys]")
print(f"Tokens attended per query: max {int((weights[0, 0] > 0).sum(-1).max())} (top_k = {top_k})")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].imshow(causal_mask(n).int(), cmap="Blues", vmin=0, vmax=1)
axes[0].set_title("Full causal attention")
axes[1].imshow(sliding_window_mask(n, top_k).int(), cmap="Blues", vmin=0, vmax=1)
axes[1].set_title(f"Sliding window (w = {top_k})")
axes[2].imshow(selected[0].int(), cmap="Blues", vmin=0, vmax=1)
axes[2].set_title(f"DSA (top-k = {top_k}, untrained indexer)")
for ax in axes:
    ax.set_xlabel("Key position")
axes[0].set_ylabel("Query position")
plt.tight_layout()
plt.show()
""")

nb.md(r"""
The sliding window and DSA have the same budget of 4 tokens per query. The window always spends it
on the diagonal band. DSA spends it anywhere in the past, and differently for every query.

## 5. Training the Indexer

Top-k selection is not differentiable, so the indexer cannot learn from the language-modeling
loss. DeepSeek trains it with its own objective: make the indexer's scores match the **attention
distribution of the main model**.

For each query, sum the attention weights over heads and normalize to get a target distribution
$p_t$. The indexer loss is

$\mathcal{L}^I = \sum_t D_{KL}(p_t \,\|\, \text{Softmax}(I_t))$

Training runs in two stages: a short **dense warm-up** where the main model is frozen, attention is
dense, and only the indexer learns; then **sparse training** where top-k selection is switched on
and everything trains (the indexer still only on $\mathcal{L}^I$).

Below we run the warm-up stage on a small frozen MLA layer. The inputs are scaled up so that the
untrained attention is peaked enough to have something to find.
""")

nb.code(r"""
print(inspect.getsource(indexer_alignment_loss))
""")

nb.code(r"""
set_seed(42)
d_model, n_heads, n, top_k, scale = 64, 4, 64, 8, 3.0
dsa = DeepSeekSparseAttention(d_model, n_heads, kv_latent_dim=16, q_latent_dim=32, rope_head_dim=8,
                              top_k=top_k, indexer_heads=8, indexer_dim=32)

def attention_mass_captured(model, x):
    # Share of the dense attention mass that falls on the tokens chosen by each selection rule
    with torch.no_grad():
        p = model.attn(x, return_weights=True)[1].mean(dim=1)          # dense attention [B, N, N]
        learned = model.select_tokens(x)[0]
        recent = sliding_window_mask(n, top_k)
        oracle = torch.zeros_like(learned).scatter_(-1, p.topk(top_k, dim=-1).indices, True)
        rows = slice(top_k, None)                                       # queries with more than k predecessors
        return {name: (p * m)[:, rows].sum(-1).mean().item()
                for name, m in [("indexer top-k", learned), ("sliding window", recent), ("oracle top-k", oracle)]}

x_eval = torch.randn(32, n, d_model) * scale
before = attention_mass_captured(dsa, x_eval)

# Dense warm-up: main attention frozen, only the indexer is optimized
opt = torch.optim.Adam(dsa.indexer.parameters(), lr=1e-2)
losses = []
for step in range(600):
    xb = torch.randn(32, n, d_model) * scale
    with torch.no_grad():
        target = dsa.attn(xb, return_weights=True)[1]
    loss = indexer_alignment_loss(dsa.select_tokens(xb)[1], target)
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses.append(loss.item())

after = attention_mass_captured(dsa, x_eval)

print(f"Indexer loss: {losses[0]:.3f} -> {losses[-1]:.3f}")
print(f"\nAttention mass on the {top_k} selected tokens (of up to {n}):")
print(f"  sliding window (most recent {top_k}): {after['sliding window']:.1%}")
print(f"  indexer top-k, before warm-up:   {before['indexer top-k']:.1%}")
print(f"  indexer top-k, after warm-up:    {after['indexer top-k']:.1%}")
print(f"  oracle top-k (upper bound):      {after['oracle top-k']:.1%}")
""")

nb.code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(losses)
axes[0].set_yscale("log")
axes[0].set_xlabel("Warm-up step")
axes[0].set_ylabel("Indexer KL loss")
axes[0].set_title("Indexer learns to imitate the attention distribution")
axes[0].grid(alpha=0.3)

names = ["Sliding\nwindow", "Indexer\n(before)", "Indexer\n(after)", "Oracle\ntop-k"]
vals = [after["sliding window"], before["indexer top-k"], after["indexer top-k"], after["oracle top-k"]]
axes[1].bar(names, vals, color=["tab:gray", "tab:blue", "tab:blue", "tab:green"])
axes[1].set_ylabel("Attention mass captured")
axes[1].set_title(f"Mass on {top_k} selected tokens")
axes[1].set_ylim(0, max(vals) + 0.1)
for i, v in enumerate(vals):
    axes[1].text(i, v + 0.01, f"{v:.0%}", ha="center")
plt.tight_layout()
plt.show()
""")

nb.md(r"""
Before warm-up the indexer's choice is arbitrary and captures no more attention mass than the most
recent tokens do. After warm-up it closes more than half of the gap to the oracle, which picks the
truly highest-attention tokens. This layer's attention is untrained and close to random, which is
the hardest case for the indexer; in a trained model the attention has learnable structure, and
the indexer is kept aligned throughout the sparse training stage.

## 6. What Is Stored and What Is Computed

SWA and DSA differ in what they save:

| | Tokens attended per query | Tokens kept in the cache |
|---|---|---|
| Full attention | $N$ | $N$ |
| Sliding window | $w$ | $w$ |
| DSA | $k$ | $N$ (any token may be selected later) |

DSA reduces **compute**, not cache size: every token must stay available, plus a small indexer key
per token. The indexer itself still scores all $N$ tokens, but with a much smaller constant.
""")

nb.code(r"""
d_model, n_heads, budget = 64, 4, 16
lengths = [16, 32, 64, 128, 256]

layers = {
    "Full attention (MLA)": MultiHeadLatentAttention(d_model, n_heads, 16, 32, 8),
    f"Sliding window (w={budget})": SlidingWindowAttention(d_model, n_heads, n_kv_heads=1, window=budget),
    f"DSA (top-k={budget})": DeepSeekSparseAttention(d_model, n_heads, 16, 32, 8, top_k=budget),
}

attended = {name: [] for name in layers}
cached = {name: [] for name in layers}
for n in lengths:
    xs = torch.randn(1, n, d_model)
    for name, layer in layers.items():
        with torch.no_grad():
            w = layer(xs, return_weights=True)[1]
            cache = {}
            for t in range(n):
                layer(xs[:, t:t + 1], cache=cache)
        attended[name].append(int((w[0, 0, -1] > 0).sum()))     # keys read by the last query
        cached[name].append(cache_size(cache))

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for name in layers:
    axes[0].plot(lengths, attended[name], marker="o", label=name)
    axes[1].plot(lengths, cached[name], marker="o", label=name)
axes[0].set_title("Tokens attended by the last query")
axes[0].set_ylabel("Tokens")
axes[1].set_title("Cache size after decoding")
axes[1].set_ylabel("Floats (one layer)")
for ax in axes:
    ax.set_xlabel("Sequence length")
    ax.set_xscale("log", base=2)
    ax.grid(alpha=0.3)
axes[0].legend()
plt.tight_layout()
plt.show()

for name in layers:
    print(f"{name:<24} attended: {attended[name]}   cache floats: {cached[name]}")
""")

nb.md(r"""
## 7. Key Takeaways

1. **Sliding window attention is ordinary attention with a banded mask.** Each token sees the last $w$ tokens, and the layer's cache is capped at $w$ entries.

2. **Stacked local layers grow the receptive field by $w - 1$ per layer.** That is slow, so models interleave global layers (1:1 in Gemma 2, 5:1 in Gemma 3) to move information across the whole sequence in one step.

3. **DSA selects by relevance instead of recency.** A lightning indexer scores every preceding token, and only the top-k go through the full attention.

4. **The indexer is trained to imitate the main attention.** Top-k is not differentiable, so the indexer gets its own KL loss against the attention distribution, first in a dense warm-up and then during sparse training.

5. **SWA saves memory and compute; DSA saves compute.** DSA must keep every token available because any of them may be selected later.

### Next

[04_Gated_Attention](04_Gated_Attention.ipynb) looks at changes inside the full-attention block
itself: an output gate, QK-norm and partial RoPE.

### Further Reading

- Child et al. (2019). *Generating Long Sequences with Sparse Transformers.* https://arxiv.org/abs/1904.10509
- Gemma Team (2025). *Gemma 3 Technical Report.* https://arxiv.org/abs/2503.19786
- DeepSeek-AI (2025). *DeepSeek-V3.2-Exp.* https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf
""")

nb.save()
