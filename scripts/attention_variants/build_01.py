from nbbuild import Notebook

nb = Notebook("01_MHA_to_GQA.ipynb")

nb.md(r"""
# Attention Variants 1: From Multi-Head to Grouped-Query Attention

This is the first notebook in a series that implements the attention variants found in
current open-weight LLMs, following Sebastian Raschka's *A Visual Guide to Attention Variants
in Modern LLMs*. We start with the baseline, **Multi-Head Attention (MHA)**, and the first
widely adopted modification, **Grouped-Query Attention (GQA)**.

GQA changes one thing: several query heads share a single key/value head. That makes the
**KV cache** smaller, which is the main memory cost of running an LLM on long contexts.

We will:
1. Recap multi-head attention and look at its per-head attention patterns
2. Build a KV cache and check that cached decoding matches a full forward pass
3. Implement GQA and see multi-query attention (MQA) and MHA as its two extremes
4. Measure parameters and cache size across the MHA → GQA → MQA spectrum
5. Show that GQA is exactly MHA with tied K/V heads
6. Estimate KV-cache memory for a real model configuration

The implementations live in `src/models/attention_variants.py`.

**References:**
- Vaswani et al. (2017). *Attention Is All You Need.* https://arxiv.org/abs/1706.03762
- Ainslie et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* https://arxiv.org/abs/2305.13245
- Raschka (2026). *A Visual Guide to Attention Variants in Modern LLMs.* https://magazine.sebastianraschka.com/p/visual-attention-variants
""")

nb.setup("""
from src.models.attention_variants import (
    MultiHeadAttention, GroupedQueryAttention, causal_mask, cache_size,
)
""")

nb.md(r"""
## 1. Multi-Head Attention Recap

Each head projects the input $x$ into queries, keys and values, and computes

$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_h}} + M\right)V$

where $d_h$ is the head dimension and $M$ is the causal mask ($-\infty$ above the diagonal, so a
token cannot look at later tokens). With $H$ heads, the model runs $H$ of these in parallel on
separate slices of the projections and concatenates the results.

The important detail for this series: **every head has its own keys and values**. For a model of
width $d$ with $H$ heads, each token produces $H \cdot d_h = d$ floats of keys and $d$ floats of values.
""")

nb.code(r"""
d_model, n_heads, seq_len = 64, 4, 10

mha = MultiHeadAttention(d_model, n_heads)
x = torch.randn(1, seq_len, d_model)
out, weights = mha(x, return_weights=True)

print(f"Input:             {tuple(x.shape)}")
print(f"Output:            {tuple(out.shape)}")
print(f"Attention weights: {tuple(weights.shape)}  [batch, heads, queries, keys]")
print(f"Rows sum to 1:     {torch.allclose(weights.sum(-1), torch.ones(1, n_heads, seq_len))}")

print("\nCausal mask (True = may attend):")
print(causal_mask(5).int())
""")

nb.code(r"""
fig, axes = plt.subplots(1, n_heads, figsize=(14, 3.5))
for h, ax in enumerate(axes):
    im = ax.imshow(weights[0, h].detach(), cmap="viridis", vmin=0, vmax=1)
    ax.set_title(f"Head {h}")
    ax.set_xlabel("Key position")
    if h == 0:
        ax.set_ylabel("Query position")
fig.colorbar(im, ax=axes, shrink=0.8)
fig.suptitle("Multi-head attention: each head has its own pattern (untrained weights)")
plt.show()
""")

nb.md(r"""
## 2. The KV Cache

An LLM generates one token at a time. Without a cache, generating token $t$ would recompute the
keys and values of all $t-1$ earlier tokens, even though they never change (the causal mask means
earlier tokens cannot see later ones).

The **KV cache** stores each token's keys and values once. A new token then only needs to:
1. compute its own query, key and value,
2. append its key and value to the cache,
3. attend over the cached keys.

The cost is memory. The cache holds $K$ and $V$ for every token, every head and every layer, so it
grows linearly with context length. On long contexts it can exceed the size of the
model weights. Every variant in this series is, in one way or another, an answer to that cost.
""")

nb.code(r"""
# Decode token by token with a cache and compare with one full forward pass
full = mha(x)

cache = {}
stepped, sizes = [], []
for t in range(seq_len):
    stepped.append(mha(x[:, t:t + 1], cache=cache))   # one new token
    sizes.append(cache_size(cache))
stepped = torch.cat(stepped, dim=1)

print(f"Cached decode matches full forward: {torch.allclose(full, stepped, atol=1e-5)}")
print(f"Cached keys shape after {seq_len} tokens:  {tuple(cache['k'].shape)}  [batch, kv_heads, tokens, head_dim]")
print(f"Floats in cache per token:          {sizes[0]}  (= 2 x d_model = {2 * d_model})")
print(f"Cache size after each token:        {sizes}")
""")

nb.md(r"""
## 3. Grouped-Query Attention

GQA keeps all $H$ query heads but projects only $G < H$ key/value heads. Each K/V head is shared by
a **group** of $H / G$ query heads:

- queries: $H$ heads (unchanged)
- keys and values: $G$ heads, each repeated $H / G$ times before the dot product

Since only the $G$ distinct K/V heads need to be stored, the cache shrinks by a factor of $H / G$.
The K and V projection matrices shrink by the same factor.

In the code below, the whole difference from MHA is the size of `W_k` / `W_v` and the two
`repeat_interleave` lines.
""")

nb.code(r"""
print(inspect.getsource(GroupedQueryAttention))
""")

nb.code(r"""
n_heads, n_kv_heads = 8, 2
gqa = GroupedQueryAttention(d_model, n_heads, n_kv_heads=n_kv_heads)

cache = {}
out = gqa(x, cache=cache)

print(f"Query heads: {gqa.n_heads}, K/V heads: {gqa.n_kv_heads}, query heads per K/V head: {gqa.n_rep}")
print(f"W_q weight: {tuple(gqa.W_q.weight.shape)}")
print(f"W_k weight: {tuple(gqa.W_k.weight.shape)}   <- {gqa.n_rep}x fewer rows than W_q")
print(f"Cached keys: {tuple(cache['k'].shape)}  [batch, kv_heads, tokens, head_dim]")
print(f"Output:      {tuple(out.shape)}")

# Which K/V head does each query head read from?
print("\nQuery head -> K/V head:", torch.arange(n_kv_heads).repeat_interleave(gqa.n_rep).tolist())
""")

nb.md(r"""
## 4. The Spectrum: MHA → GQA → MQA

The number of K/V heads $G$ is a dial:

| Setting | Name | K/V heads |
|---|---|---|
| $G = H$ | Multi-Head Attention | one per query head |
| $1 < G < H$ | Grouped-Query Attention | one per group |
| $G = 1$ | Multi-Query Attention | one for all query heads |

Below we sweep $G$ for a fixed 8-head layer and measure the parameter count and the cache size
after decoding a sequence.
""")

nb.code(r"""
n_heads, n_tokens = 8, 128
x_long = torch.randn(1, n_tokens, d_model)

rows = []
for g in [8, 4, 2, 1]:
    layer = GroupedQueryAttention(d_model, n_heads, n_kv_heads=g)
    cache = {}
    layer(x_long, cache=cache)
    rows.append((g, sum(p.numel() for p in layer.parameters()), cache_size(cache) // n_tokens))

names = {8: "MHA", 1: "MQA"}
print(f"{'K/V heads':>9} | {'name':<5} | {'parameters':>10} | {'cache floats/token':>18} | {'cache vs MHA':>12}")
print("-" * 68)
for g, params, per_tok in rows:
    print(f"{g:>9} | {names.get(g, 'GQA'):<5} | {params:>10,} | {per_tok:>18} | {per_tok / rows[0][2]:>11.1%}")
""")

nb.code(r"""
labels = [f"G={g}\n({names.get(g, 'GQA')})" for g, _, _ in rows]

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].bar(labels, [r[2] for r in rows], color="tab:blue")
axes[0].set_ylabel("Cache floats per token")
axes[0].set_title("KV cache size (one layer)")
axes[1].bar(labels, [r[1] for r in rows], color="tab:orange")
axes[1].set_ylabel("Parameters")
axes[1].set_title("Attention parameters (one layer)")
plt.tight_layout()
plt.show()
""")

nb.md(r"""
The cache scales directly with $G$. The parameter count falls more slowly, because the query and
output projections (half of the layer) are unchanged.

The trade-off is modeling capacity: with fewer distinct K/V heads, different query heads must
read from the same keys and values. The GQA paper reports that a moderate number of groups keeps
quality close to MHA, while MQA ($G = 1$) loses more. That is why most current models choose an
intermediate value, such as 8 K/V heads for 32 query heads.
""")

nb.md(r"""
## 5. GQA Is MHA with Tied Heads

GQA does not introduce a new computation. It is multi-head attention under a weight-sharing
constraint: the K/V projections of all heads in a group are forced to be identical.

We can check this directly. Take a GQA layer, copy each of its K/V heads $H / G$ times into a
full MHA layer, and the two produce the same output.
""")

nb.code(r"""
n_heads, n_kv_heads = 8, 2
gqa = GroupedQueryAttention(d_model, n_heads, n_kv_heads=n_kv_heads)
mha_tied = MultiHeadAttention(d_model, n_heads)

def tile_heads(w):
    # [G * head_dim, d_model] -> [H * head_dim, d_model], repeating each head's rows
    return (w.view(n_kv_heads, gqa.head_dim, d_model)
             .repeat_interleave(gqa.n_rep, dim=0)
             .reshape(n_heads * gqa.head_dim, d_model))

mha_tied.load_state_dict({
    "W_q.weight": gqa.W_q.weight,
    "W_k.weight": tile_heads(gqa.W_k.weight),
    "W_v.weight": tile_heads(gqa.W_v.weight),
    "W_o.weight": gqa.W_o.weight,
})

diff = (gqa(x) - mha_tied(x)).abs().max().item()
print(f"Max difference between GQA and tied-head MHA: {diff:.2e}")
print(f"Same function: {diff < 1e-5}")
""")

nb.md(r"""
## 6. What This Means for a Real Model

The toy numbers above scale up directly. The KV cache of a full model holds

$\text{floats} = 2 \cdot L \cdot G \cdot d_h \cdot N$

for $L$ layers, $G$ K/V heads of dimension $d_h$, and $N$ tokens of context (the factor 2 is for
keys and values).

Below we plug in a Llama-3-8B-style configuration (32 layers, 32 query heads, 8 K/V heads, head
dimension 128) stored in 16-bit floats, and compare it with the same model using full MHA.
""")

nb.code(r"""
def kv_cache_gb(n_layers, n_kv_heads, head_dim, n_tokens, bytes_per_float=2):
    return 2 * n_layers * n_kv_heads * head_dim * n_tokens * bytes_per_float / 1e9

n_layers, n_q_heads, head_dim = 32, 32, 128
contexts = [2_048, 8_192, 32_768, 131_072]

print(f"{'context':>8} | {'MHA (G=32)':>11} | {'GQA (G=8)':>10} | {'MQA (G=1)':>10}")
print("-" * 49)
for n in contexts:
    sizes = [kv_cache_gb(n_layers, g, head_dim, n) for g in (32, 8, 1)]
    print(f"{n:>8,} | {sizes[0]:>8.2f} GB | {sizes[1]:>7.2f} GB | {sizes[2]:>7.2f} GB")

plt.figure(figsize=(7, 4))
for g, label in [(32, "MHA (G=32)"), (8, "GQA (G=8)"), (1, "MQA (G=1)")]:
    plt.plot(contexts, [kv_cache_gb(n_layers, g, head_dim, n) for n in contexts], marker="o", label=label)
plt.xscale("log", base=2)
plt.yscale("log")
plt.xlabel("Context length (tokens)")
plt.ylabel("KV cache (GB, fp16)")
plt.title("KV cache memory for a Llama-3-8B-style configuration")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
""")

nb.md(r"""
## 7. Key Takeaways

1. **The KV cache is the memory cost of attention at inference.** It stores keys and values for every token, K/V head and layer, and grows linearly with context length.

2. **GQA shares each K/V head across a group of query heads.** The cache and the K/V projections shrink by the group size $H / G$; the query and output projections are unchanged.

3. **MHA and MQA are the two ends of the same dial.** $G = H$ gives multi-head attention and $G = 1$ gives multi-query attention.

4. **GQA is MHA with tied K/V heads.** The attention computation itself is identical, which is why GQA is a drop-in change for existing architectures.

5. **The saving is linear, the quality cost is small for moderate $G$.** This is why GQA became the default in dense models such as Llama 3, Qwen3, Gemma 3 and Mistral Small.

### Next

GQA reduces the cache by storing fewer heads. The next notebook,
[02_Multi_Head_Latent_Attention](02_Multi_Head_Latent_Attention.ipynb), keeps all heads and compresses
what is stored instead.

### Further Reading

- Shazeer (2019). *Fast Transformer Decoding: One Write-Head Is All You Need* (multi-query attention). https://arxiv.org/abs/1911.02150
- Ainslie et al. (2023). *GQA.* https://arxiv.org/abs/2305.13245
- Related notebook: [Flash Attention](../../03_Training_Techniques/01_Flash_Attention.ipynb) for memory-efficient computation of the attention matrix itself
""")

nb.save()
