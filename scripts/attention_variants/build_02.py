from nbbuild import Notebook

nb = Notebook("02_Multi_Head_Latent_Attention.ipynb")

nb.md(r"""
# Attention Variants 2: Multi-Head Latent Attention (MLA)

[Notebook 1](01_MHA_to_GQA.ipynb) reduced the KV cache by storing fewer key/value heads (GQA).
**Multi-Head Latent Attention**, introduced in DeepSeek-V2 and used in DeepSeek-V3, Kimi K2 and
others, takes a different route: it keeps every head but caches a **compressed latent vector**
per token, and reconstructs the keys and values from it when they are needed.

We will:
1. Derive the low-rank KV compression
2. Read the implementation
3. Compare what MHA, GQA and MLA put in the cache
4. Measure cache size against the latent dimension
5. Verify that reconstructed keys are low-rank
6. Understand why RoPE has to be "decoupled"
7. Show the inference trick that avoids reconstructing keys at all
8. Plug in the DeepSeek-V3 configuration

The implementation lives in `src/models/attention_variants.py`.

**References:**
- DeepSeek-AI (2024). *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.* https://arxiv.org/abs/2405.04434
- Raschka (2026). *A Visual Guide to Attention Variants in Modern LLMs.* https://magazine.sebastianraschka.com/p/visual-attention-variants
""")

nb.setup("""
from src.models.attention_variants import (
    MultiHeadAttention, GroupedQueryAttention, MultiHeadLatentAttention, cache_size,
)
""")

nb.md(r"""
## 1. The Idea: Cache a Latent, Not the Keys and Values

In MHA, each token $x_t$ is projected to a key and a value of total size $d$ each, and both are cached.
MLA inserts a bottleneck. It first projects the token **down** to a small latent $c_t$, and then
projects the latent **up** to keys and values:

$c_t = W^{DKV} x_t$

$k_t = W^{UK} c_t \qquad v_t = W^{UV} c_t$

Only $c_t$ is cached. Its size $d_c$ is a free hyperparameter, much smaller than $2d$.

| | Cached per token (per layer) | K/V heads |
|---|---|---|
| MHA | $2 \cdot H \cdot d_h$ | $H$ distinct heads |
| GQA | $2 \cdot G \cdot d_h$ | $G$ distinct heads |
| MLA | $d_c + d_R$ | $H$ heads, all reconstructed from one latent |

($d_R$ is a small positional key explained in Section 6.)

GQA saves memory by reducing the **number** of K/V heads. MLA keeps all $H$ heads but restricts
them to a $d_c$-dimensional subspace. Queries get the same down/up treatment ($W^{DQ}$, $W^{UQ}$), which
saves parameters and activation memory but does not affect the cache, since queries are never cached.
""")

nb.md(r"""
## 2. The Implementation
""")

nb.code(r"""
print(inspect.getsource(MultiHeadLatentAttention))
""")

nb.code(r"""
d_model, n_heads, seq_len = 128, 8, 16

mla = MultiHeadLatentAttention(
    d_model=d_model, n_heads=n_heads,
    kv_latent_dim=32, q_latent_dim=64, rope_head_dim=8,
)
x = torch.randn(1, seq_len, d_model)
out, weights = mla(x, return_weights=True)

print(f"MLA: {tuple(x.shape)} -> {tuple(out.shape)}")
print(f"Attention weights: {tuple(weights.shape)}")
print(f"Parameters: {sum(p.numel() for p in mla.parameters()):,}")
print(f"\nProjection shapes (out, in):")
for name in ["W_DKV", "W_UK", "W_UV", "W_DQ", "W_UQ", "W_QR", "W_KR"]:
    print(f"  {name:<6} {tuple(getattr(mla, name).weight.shape)}")
""")

nb.md(r"""
## 3. What Ends Up in the Cache

We decode the same sequence token by token with three layers of the same width and head count,
and inspect each cache.
""")

nb.code(r"""
layers = {
    "MHA":       MultiHeadAttention(d_model, n_heads),
    "GQA (G=2)": GroupedQueryAttention(d_model, n_heads, n_kv_heads=2),
    "MLA":       mla,
}

for name, layer in layers.items():
    cache = {}
    stepped = torch.cat([layer(x[:, t:t + 1], cache=cache) for t in range(seq_len)], dim=1)
    same = torch.allclose(stepped, layer(x), atol=1e-5)

    print(f"{name}")
    for key, val in cache.items():
        if torch.is_tensor(val):
            print(f"  cache['{key}']: {tuple(val.shape)}")
    print(f"  floats per token: {cache_size(cache) // seq_len}   | cached decode == full forward: {same}\n")
""")

nb.md(r"""
MHA and GQA cache 4-D tensors with a head axis. MLA caches two flat tensors with **no head axis**:
the latent `c_kv` and the shared positional key `k_rope`. All 8 heads are rebuilt from those.
""")

nb.md(r"""
## 4. Cache Size vs Latent Dimension

The latent size $d_c$ sets the cache size directly. Below we sweep it and compare against MHA and
GQA at the same model width.
""")

nb.code(r"""
head_dim = d_model // n_heads
rope_dim = 8
latent_dims = [8, 16, 32, 64, 128]

mha_floats = 2 * n_heads * head_dim
gqa_floats = {g: 2 * g * head_dim for g in (4, 2, 1)}

mla_floats = []
for d_c in latent_dims:
    layer = MultiHeadLatentAttention(d_model, n_heads, kv_latent_dim=d_c, q_latent_dim=64, rope_head_dim=rope_dim)
    cache = {}
    layer(x, cache=cache)
    mla_floats.append(cache_size(cache) // seq_len)

print(f"MHA: {mha_floats} floats/token")
for g, f in gqa_floats.items():
    print(f"GQA (G={g}): {f} floats/token")
for d_c, f in zip(latent_dims, mla_floats):
    print(f"MLA (d_c={d_c:>3}): {f:>3} floats/token  ({mha_floats / f:.1f}x smaller than MHA)")

plt.figure(figsize=(7.5, 4.2))
plt.plot(latent_dims, mla_floats, marker="o", color="tab:red", label="MLA")
plt.axhline(mha_floats, color="black", linestyle="--", label="MHA")
for g, f in gqa_floats.items():
    plt.axhline(f, color="tab:blue", linestyle=":", alpha=0.8)
    plt.text(latent_dims[0], f, f"GQA G={g}", va="bottom", ha="left", color="tab:blue")
plt.xscale("log", base=2)
plt.xlabel("KV latent dimension $d_c$")
plt.ylabel("Cache floats per token (one layer)")
plt.title(f"KV cache size, d_model={d_model}, {n_heads} heads")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
""")

nb.md(r"""
## 5. Reconstructed Keys Are Low-Rank

The price of the bottleneck: all keys of a layer are linear functions of a $d_c$-dimensional latent,
so the matrix of keys can have rank at most $d_c$. MHA keys can use the full $d$ dimensions.

We stack the keys of 256 tokens into a matrix and compute its rank.
""")

nb.code(r"""
x_many = torch.randn(1, 256, d_model)

with torch.no_grad():
    keys_mha = layers["MHA"].W_k(x_many)[0]                 # [256, H * head_dim]
    keys_mla = mla.W_UK(mla.W_DKV(x_many))[0]               # [256, H * head_dim]

print(f"Key matrix shape:      {tuple(keys_mha.shape)}")
print(f"Rank of MHA keys:      {torch.linalg.matrix_rank(keys_mha).item()}  (numerical rank; the maximum is {d_model})")
print(f"Rank of MLA keys:      {torch.linalg.matrix_rank(keys_mla).item()}  (latent dim: {mla.kv_latent_dim})")

sv_mha = torch.linalg.svdvals(keys_mha)
sv_mla = torch.linalg.svdvals(keys_mla)

plt.figure(figsize=(7, 3.8))
plt.semilogy(sv_mha / sv_mha[0], label="MHA keys")
plt.semilogy(sv_mla / sv_mla[0], label="MLA keys (reconstructed)")
plt.axvline(mla.kv_latent_dim, color="gray", linestyle=":", label=f"$d_c$ = {mla.kv_latent_dim}")
plt.ylim(1e-8, 2)
plt.xlabel("Singular value index")
plt.ylabel("Singular value (relative)")
plt.title("Spectrum of the key matrix")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
""")

nb.md(r"""
The MLA spectrum drops to numerical zero after index $d_c$. The bet behind MLA is that keys and
values in a trained model do not need the full rank, so this constraint costs little. The
DeepSeek-V2 ablations support this: MLA matched or slightly exceeded MHA, while GQA with a
comparable cache fell below it.
""")

nb.md(r"""
## 6. Decoupled RoPE

RoPE (see the [RoPE notebook](../../05_Papers/02_RoPE.ipynb)) rotates queries and keys by a
position-dependent matrix $R_t$. If we applied it to the reconstructed key, we would get
$k_t = R_t W^{UK} c_t$. The rotation sits between the up-projection and the cache, and it is different
for every position, which breaks the inference trick of the next section (folding $W^{UK}$ into the
query).

MLA's solution is to split each query and key into two parts:

- a **content** part, built through the latent, with no position information
- a small **positional** part of size $d_R$ per head, projected straight from $x_t$ and rotated with RoPE

The two are concatenated before the dot product, so the attention score is the sum of a content
score and a positional score. The positional key is **shared across heads**, which is why it adds
only $d_R$ floats per token to the cache.
""")

nb.code(r"""
cache = {}
mla(x, cache=cache)

print(f"Content latent  c_kv:   {tuple(cache['c_kv'].shape)}   -> {cache['c_kv'].shape[-1]} floats/token")
print(f"Positional key  k_rope: {tuple(cache['k_rope'].shape)}    -> {cache['k_rope'].shape[-1]} floats/token (shared by all {n_heads} heads)")
print(f"Per-head key size used in the dot product: head_dim + rope_head_dim = {mla.head_dim} + {mla.rope_head_dim}")

# Without the positional part, MLA cannot tell token order apart: shuffle the context and
# the last token's output stays the same. With it, the output changes.
mla_no_pos = MultiHeadLatentAttention(d_model, n_heads, kv_latent_dim=32, q_latent_dim=64, rope_head_dim=8)
nn.init.zeros_(mla_no_pos.W_QR.weight)   # switch off the positional score

perm = torch.cat([torch.randperm(seq_len - 1), torch.tensor([seq_len - 1])])  # shuffle all but the last token
for name, layer in [("positional part zeroed", mla_no_pos), ("decoupled RoPE active", mla)]:
    change = (layer(x)[:, -1] - layer(x[:, perm])[:, -1]).abs().max().item()
    print(f"  {name:<24} change in last token after shuffling context: {change:.2e}")
""")

nb.md(r"""
## 7. The Inference Trick: Never Reconstruct the Keys

Our implementation up-projects every cached latent to full keys at each step, which is simple but
does not save compute. The real saving comes from moving $W^{UK}$ to the other side of the dot product.

For one head, the content score between query $q$ and the key of token $t$ is

$q^T k_t = q^T (W^{UK} c_t) = (W^{UK\,T} q)^T c_t$

So instead of expanding every cached latent to a key, we project the **single new query** down into
the latent space and take the dot product with the cached latents directly. The same applies to
values: attend over latents first, then apply $W^{UV}$ once to the result. The full-size keys and
values never need to exist.
""")

nb.code(r"""
H, hd = mla.n_heads, mla.head_dim
N = x.shape[1]

with torch.no_grad():
    c_kv = mla.W_DKV(x)                                                   # [1, N, d_c]  (the cache)
    q = mla.W_UQ(mla.W_DQ(x)).view(1, N, H, hd).transpose(1, 2)           # [1, H, N, hd]

    # (a) Reconstruct keys, then score
    k = mla.W_UK(c_kv).view(1, N, H, hd).transpose(1, 2)                  # [1, H, N, hd]
    scores_reconstruct = q @ k.transpose(-2, -1)

    # (b) Absorb W_UK into the query, then score against the latents directly
    W_UK = mla.W_UK.weight.view(H, hd, -1)                                # [H, hd, d_c]
    q_latent = torch.einsum("bhnd,hdc->bhnc", q, W_UK)                    # [1, H, N, d_c]
    scores_absorbed = q_latent @ c_kv.unsqueeze(1).transpose(-2, -1)

print(f"Reconstructed keys: {tuple(k.shape)}  = {k.numel():,} floats")
print(f"Latents used in (b): {tuple(c_kv.shape)}      = {c_kv.numel():,} floats")
print(f"Max difference in content scores: {(scores_reconstruct - scores_absorbed).abs().max().item():.2e}")
""")

nb.md(r"""
## 8. DeepSeek-V3 Numbers

DeepSeek-V3 uses 128 heads with a content head dimension of 128, a KV latent of 512 and a
positional head dimension of 64. Per token and per layer:
""")

nb.code(r"""
n_heads_v3, head_dim_v3, d_c_v3, d_r_v3, n_layers_v3 = 128, 128, 512, 64, 61

mha_per_tok = 2 * n_heads_v3 * head_dim_v3
mla_per_tok = d_c_v3 + d_r_v3

print(f"MHA-style cache: {mha_per_tok:,} floats per token per layer")
print(f"MLA cache:       {mla_per_tok:,} floats per token per layer")
print(f"Reduction:       {mha_per_tok / mla_per_tok:.1f}x")
print(f"Equivalent GQA:  {mla_per_tok / (2 * head_dim_v3):.2f} K/V heads (out of {n_heads_v3})")

print(f"\nKV cache for the full {n_layers_v3}-layer model (fp16):")
for n in [8_192, 32_768, 131_072]:
    gb = lambda per_tok: per_tok * n_layers_v3 * n * 2 / 1e9
    print(f"  {n:>7,} tokens:  MHA-style {gb(mha_per_tok):>7.1f} GB   MLA {gb(mla_per_tok):>5.2f} GB")
""")

nb.md(r"""
MLA's cache matches what GQA would need with only 2.25 K/V heads, while still giving each of the
128 query heads its own (low-rank) keys and values.

## 9. Key Takeaways

1. **MLA caches a latent, not keys and values.** Each token stores $d_c$ floats (plus a small positional key), and all heads are reconstructed from it.

2. **GQA cuts the number of K/V heads; MLA cuts their rank.** Every query head keeps distinct keys and values, constrained to a $d_c$-dimensional subspace.

3. **RoPE has to be decoupled.** Position is carried by a separate, small, head-shared key so that the content path stays a pure linear function of the cached latent.

4. **At inference the keys are never materialized.** $W^{UK}$ is folded into the query, so scoring happens directly in the latent space.

5. **The trade-off is implementation complexity.** MLA needs more projections and a split query/key, in exchange for a much smaller cache at similar quality.

### Next

Both GQA and MLA shrink what is stored **per token**. The next notebook,
[03_Sliding_Window_and_Sparse](03_Sliding_Window_and_Sparse.ipynb), limits **how many tokens** each
query attends to.

### Further Reading

- DeepSeek-AI (2024). *DeepSeek-V2.* https://arxiv.org/abs/2405.04434
- Related notebooks: [DeepSeek-V3 replication](../../07_Model_Replications/01_DeepSeek_V3.ipynb), [Kimi K2 replication](../../07_Model_Replications/04_Kimi_K2.ipynb), [RoPE](../../05_Papers/02_RoPE.ipynb)
""")

nb.save()
