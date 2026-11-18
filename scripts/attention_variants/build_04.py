from nbbuild import Notebook

nb = Notebook("04_Gated_Attention.ipynb")

nb.md(r"""
# Attention Variants 4: Gated Attention

The previous notebooks changed what attention **stores** ([GQA](01_MHA_to_GQA.ipynb),
[MLA](02_Multi_Head_Latent_Attention.ipynb)) or what it **reads**
([sliding window and sparse attention](03_Sliding_Window_and_Sparse.ipynb)). Gated attention is
different. It is still full (grouped-query) attention, with three changes inside the block aimed at
training stability and expressiveness:

1. an **output gate** that scales the attention result before it re-enters the residual stream
2. **QK-norm** with a zero-centered scale, which bounds the attention logits
3. **partial RoPE**, which rotates only a fraction of each head's dimensions

This is the full-attention block used in Qwen3-Next and Qwen 3.5, where it appears once every
four layers between linear-attention layers (covered in [notebook 5](05_Hybrid_Linear_Attention.ipynb)).

We will implement the block, then isolate and measure each of the three changes.

The implementation lives in `src/models/attention_variants.py`.

**References:**
- Qiu et al. (2025). *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free.* https://arxiv.org/abs/2505.06708
- Henry et al. (2020). *Query-Key Normalization for Transformers.* https://arxiv.org/abs/2010.04245
- Raschka (2026). *A Visual Guide to Attention Variants in Modern LLMs.* https://magazine.sebastianraschka.com/p/visual-attention-variants
""")

nb.setup("""
from src.models.attention_variants import (
    GroupedQueryAttention, GatedAttention, ZeroCenteredRMSNorm,
)
""")

nb.md(r"""
## 1. The Block

`GatedAttention` subclasses the grouped-query attention from notebook 1 and overrides two hooks:
`_prepare_qk` (normalize and rotate queries/keys before the dot product) and `_finalize` (gate the
head outputs before the output projection).
""")

nb.code(r"""
print(inspect.getsource(ZeroCenteredRMSNorm))
print(inspect.getsource(GatedAttention))
""")

nb.code(r"""
d_model, n_heads, n_kv_heads, seq_len = 64, 4, 2, 12

gated = GatedAttention(d_model, n_heads, n_kv_heads=n_kv_heads, rope_fraction=0.25)
plain = GroupedQueryAttention(d_model, n_heads, n_kv_heads=n_kv_heads)
x = torch.randn(1, seq_len, d_model)

print(f"Gated attention: {tuple(x.shape)} -> {tuple(gated(x).shape)}")
print(f"Head dim: {gated.head_dim}, dims rotated by RoPE: {gated.rope_dim}")

n_plain = sum(p.numel() for p in plain.parameters())
n_gated = sum(p.numel() for p in gated.parameters())
print(f"\nParameters, plain GQA:  {n_plain:,}")
print(f"Parameters, gated:      {n_gated:,}  (+{n_gated - n_plain:,})")
for name, p in gated.named_parameters():
    if name not in dict(plain.named_parameters()):
        print(f"  new: {name:<14} {tuple(p.shape)}")
""")

nb.md(r"""
The extra parameters are the gate projection $W_g$ (as large as the query projection) and two tiny
norm scales.

## 2. The Output Gate

Standard attention produces $Y$, the concatenated head outputs, and passes it through the output
projection: $\text{out} = Y W_O$. Gated attention inserts an elementwise gate computed from the layer's
own input $X$:

$Y' = Y \odot \sigma(X W_g)$

$\text{out} = Y' W_O$

Each token decides, per head dimension, how much of what it retrieved to let through. The paper
tested several gate positions and found this one (after the attention output, before $W_O$) the most
effective. It gives three reasons why it helps.

**Non-linearity.** Without the gate, a value passes through two consecutive linear maps, $W_V$ then
$W_O$, which collapse into a single low-rank linear map. The gate puts a non-linearity between them.

**Sparsity.** In trained models the gate values are mostly near zero and depend on the query token,
so the gate filters the retrieved information.

**No attention sink.** Softmax weights must sum to 1, so a token that finds nothing relevant still
has to attend somewhere. Models learn to dump that attention on the first token (the "attention
sink"). With a gate, the token can instead close the gate. The paper reports average attention on
the first token falling from 46.7% to 4.8%.

We can demonstrate the last point. Without a gate, a token's output is always a weighted
**average** of value vectors, so it cannot be made small unless the values themselves are small.
With the gate, the output scale is under the token's control.
""")

nb.code(r"""
with torch.no_grad():
    gate = gated.gate(x)                                   # [B, N, n_heads * head_dim]

print(f"Gate shape: {tuple(gate.shape)}  (one value per token and head dimension)")
print(f"Gate range at initialization: [{gate.min().item():.3f}, {gate.max().item():.3f}], mean {gate.mean().item():.3f}")

# The gate is input-dependent: scaling up the gate pre-activation pushes values to 0 or 1.
# This mimics what training does (the paper finds trained gates concentrated near zero).
fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharey=True)
x_many = torch.randn(64, seq_len, d_model)
for ax, (scale, bias) in zip(axes, [(1, 0.0), (6, 0.0), (6, -4.0)]):
    with torch.no_grad():
        g = torch.sigmoid(scale * gated.W_g(x_many) + bias).flatten()
    ax.hist(g.numpy(), bins=40, color="tab:blue")
    ax.set_title(f"pre-activation x{scale}, shift {bias:+.0f}\nmean gate {g.mean().item():.2f}")
    ax.set_xlabel("Gate value")
axes[0].set_ylabel("Count")
fig.suptitle("Gate value distribution: at init (left), sharper (middle), sparse like a trained model (right)", y=1.08)
plt.show()
""")

nb.code(r"""
# How small can a token make its attention output?
# Plain attention: the output is a convex combination of values, whatever the attention weights are.
# Gated attention: closing the gate shrinks the output towards zero.
with torch.no_grad():
    B, N = x.shape[:2]
    out_plain = plain(x)

    # Pre-projection head outputs Y of the gated layer (gate bypassed), then apply gates of varying openness
    q = gated.W_q(x).view(B, N, n_heads, -1).transpose(1, 2)
    k = gated.W_k(x).view(B, N, n_kv_heads, -1).transpose(1, 2)
    v = gated.W_v(x).view(B, N, n_kv_heads, -1).transpose(1, 2).repeat_interleave(gated.n_rep, dim=1)
    q, k = gated._prepare_qk(q, k, 0)
    scores = q @ k.repeat_interleave(gated.n_rep, dim=1).transpose(-2, -1) / math.sqrt(gated.head_dim)
    scores = scores.masked_fill(~torch.tril(torch.ones(N, N, dtype=torch.bool)), float("-inf"))
    Y = (scores.softmax(-1) @ v).transpose(1, 2).reshape(B, N, -1)

    print(f"{'gate shift':>10} | {'mean gate':>9} | {'output norm (mean over tokens)':>30}")
    print("-" * 56)
    for shift in [4.0, 0.0, -2.0, -4.0, -8.0]:
        g = torch.sigmoid(gated.W_g(x) + shift)
        norm = gated.W_o(Y * g).norm(dim=-1).mean().item()
        print(f"{shift:>+10.0f} | {g.mean().item():>9.3f} | {norm:>30.4f}")

print(f"\nPlain attention output norm: {out_plain.norm(dim=-1).mean().item():.4f} (no way to scale it per token)")
""")

nb.md(r"""
## 3. QK-Norm

The attention logit between a query and a key is their dot product, which grows with the **norms**
of both vectors. If those norms grow during training, the softmax saturates into a one-hot
distribution and gradients vanish.

QK-norm normalizes each head's queries and keys before the dot product:

$\hat{q} = \text{RMSNorm}(q) \qquad \hat{k} = \text{RMSNorm}(k)$

After normalization each vector has norm $\sqrt{d_h}$ (times a learnable scale), so the logit
$\hat{q} \cdot \hat{k} / \sqrt{d_h}$ is bounded by $\sqrt{d_h}$ in magnitude, whatever the input scale. The logit now
depends only on the **angle** between query and key.

Below we scale the layer input up by several orders of magnitude and track the largest logit and
the entropy of the attention distribution.
""")

nb.code(r"""
def logits_and_entropy(layer, x):
    # Largest |logit| and mean attention entropy (last query row) for a layer
    with torch.no_grad():
        B, N = x.shape[:2]
        q = layer.W_q(x).view(B, N, layer.n_heads, -1).transpose(1, 2)
        k = layer.W_k(x).view(B, N, layer.n_kv_heads, -1).transpose(1, 2)
        q, k = layer._prepare_qk(q, k, 0)
        logits = q @ k.repeat_interleave(layer.n_rep, dim=1).transpose(-2, -1) / math.sqrt(layer.head_dim)
        p = logits[:, :, -1].softmax(-1)                       # last token attends to everything
        entropy = abs((p * p.clamp_min(1e-12).log()).sum(-1).mean().item())
        return logits.abs().max().item(), entropy

scales = [0.1, 1, 10, 100, 1000]
results = {"Plain GQA": [], "With QK-norm": []}
for s in scales:
    results["Plain GQA"].append(logits_and_entropy(plain, s * x))
    results["With QK-norm"].append(logits_and_entropy(gated, s * x))

max_entropy = math.log(seq_len)
print(f"Bound with QK-norm: sqrt(head_dim) = {math.sqrt(gated.head_dim):.2f}; max entropy = log({seq_len}) = {max_entropy:.2f}\n")
print(f"{'input scale':>11} | {'max |logit| plain':>17} | {'max |logit| QK-norm':>19} | {'entropy plain':>13} | {'entropy QK-norm':>15}")
print("-" * 88)
for i, s in enumerate(scales):
    (lp, ep), (lq, eq) = results["Plain GQA"][i], results["With QK-norm"][i]
    print(f"{s:>11} | {lp:>17.2f} | {lq:>19.2f} | {ep:>13.3f} | {eq:>15.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for name, vals in results.items():
    axes[0].plot(scales, [v[0] for v in vals], marker="o", label=name)
    axes[1].plot(scales, [v[1] for v in vals], marker="o", label=name)
axes[0].axhline(math.sqrt(gated.head_dim), color="gray", linestyle=":", label="$\\sqrt{d_h}$")
axes[0].set_yscale("log")
axes[0].set_ylabel("Largest |logit|")
axes[0].set_title("Attention logits vs input scale")
axes[1].axhline(max_entropy, color="gray", linestyle=":", label="uniform")
axes[1].set_ylabel("Attention entropy (nats)")
axes[1].set_title("Attention distribution vs input scale")
for ax in axes:
    ax.set_xscale("log")
    ax.set_xlabel("Input scale")
    ax.legend()
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
""")

nb.md(r"""
Without normalization the logits grow with the square of the input scale and the attention
collapses to a single token (entropy near 0). With QK-norm neither changes.

### Why "zero-centered"?

A standard RMSNorm stores its learnable scale $g$ directly, initialized to 1. Weight decay pulls
every parameter towards 0, so it pulls the scale away from its neutral value. The zero-centered
form stores $w = g - 1$ instead, initialized to 0, and applies $(1 + w)$. Weight decay then pulls the
scale towards 1. The Qwen3-Next model card lists "zero-centered and weight-decayed layernorm" among
its stability optimizations, and its implementation uses this same parameterization for the query
and key norms.
""")

nb.code(r"""
# Apply only weight decay (no gradient) to both parameterizations of a scale that has drifted to 3.0
decay, steps = 0.01, 300
standard_g = torch.tensor(3.0)          # scale stored directly
centered_w = torch.tensor(2.0)          # scale stored as 1 + w

trace_std, trace_zc = [], []
for _ in range(steps):
    standard_g = standard_g * (1 - decay)
    centered_w = centered_w * (1 - decay)
    trace_std.append(standard_g.item())
    trace_zc.append(1 + centered_w.item())

print(f"After {steps} decay steps: standard scale {trace_std[-1]:.3f} (heading to 0), zero-centered scale {trace_zc[-1]:.3f} (heading to 1)")

norm = ZeroCenteredRMSNorm(16)
print(f"ZeroCenteredRMSNorm weight at init: all zeros = {bool((norm.weight == 0).all())}  -> effective scale 1")
""")

nb.md(r"""
## 4. Partial RoPE

RoPE (see the [RoPE notebook](../../05_Papers/02_RoPE.ipynb)) rotates pairs of query/key dimensions
by a position-dependent angle, which makes the logit depend on relative position. Standard RoPE
rotates **all** dimensions of each head.

Partial RoPE rotates only the first fraction of them. Qwen3-Next uses a factor of 0.25: with a head
dimension of 256, 64 dimensions are rotated and 192 are left alone. The logit then splits into two
terms:

$\hat{q} \cdot \hat{k} = \underbrace{\hat{q}_{pos} \cdot \hat{k}_{pos}}_{\text{depends on relative position}} + \underbrace{\hat{q}_{content} \cdot \hat{k}_{content}}_{\text{position-free}}$

The unrotated dimensions can match on content alone, at any distance. This is the same separation of
content and position that MLA's decoupled RoPE makes (notebook 2), reached in a simpler way.

To measure it, we shuffle the context and see how much the last token's attention to each (moved)
token changes. With no RoPE the attention just follows the tokens; with RoPE it also depends on
where they sit.
""")

nb.code(r"""
torch.manual_seed(0)
x_ctx = torch.randn(1, seq_len, d_model)
perm = torch.cat([torch.randperm(seq_len - 1), torch.tensor([seq_len - 1])])   # shuffle all but the last token

print(f"{'rope_fraction':>13} | {'dims rotated':>12} | {'change in last-token attention after shuffle':>44}")
print("-" * 76)
changes = {}
for frac in [0.0, 0.25, 0.5, 1.0]:
    torch.manual_seed(1)   # same weights for every fraction
    layer = GatedAttention(d_model, n_heads, n_kv_heads=n_kv_heads, rope_fraction=frac)
    with torch.no_grad():
        w_orig = layer(x_ctx, return_weights=True)[1][0, :, -1]            # [heads, keys]
        w_shuf = layer(x_ctx[:, perm], return_weights=True)[1][0, :, -1]
    # Compare attention on the same tokens: token at position perm[i] moved to position i
    change = (w_shuf - w_orig[:, perm]).abs().sum(-1).mean().item() / 2       # total variation distance
    changes[frac] = change
    print(f"{frac:>13} | {layer.rope_dim:>5} of {layer.head_dim:<3} | {change:>44.4f}")

plt.figure(figsize=(6, 3.5))
plt.bar([str(f) for f in changes], list(changes.values()), color="tab:purple")
plt.xlabel("rope_fraction")
plt.ylabel("Total variation distance")
plt.title("How much attention depends on token position")
plt.grid(axis="y", alpha=0.3)
plt.show()
""")

nb.md(r"""
With `rope_fraction = 0` the attention is exactly position-independent (the change is zero up to
rounding). As more dimensions are rotated, position has a larger say in where the token attends.
Partial RoPE picks a point in between.

One caution when shrinking the model: the fraction does not transfer across head sizes. A quarter
of a 256-dimensional head is 64 dimensions, or 32 rotation frequencies. A quarter of the
16-dimensional head used in this notebook is 4 dimensions, or 2 frequencies.
[Notebook 6](06_Training_Comparison.ipynb) trains small models with both settings and finds the
25% setting clearly worse at that size, for this reason and not because of the gate.

## 5. Where Gated Attention Is Used

In Qwen3-Next and Qwen 3.5 this block is the **full-attention** layer of a hybrid stack: three
linear-attention layers (Gated DeltaNet) followed by one gated attention layer, repeated. The
Qwen3-Next configuration uses 16 query heads and 2 K/V heads, so the block is also grouped-query.

| Component | Purpose |
|---|---|
| Grouped-query K/V sharing | Smaller KV cache (notebook 1) |
| Output gate | Non-linearity, input-dependent sparsity, no attention sink |
| Zero-centered QK-norm | Bounded logits, stable norm scales under weight decay |
| Partial RoPE | Position information in a quarter of the dimensions, content matching in the rest |

## 6. Key Takeaways

1. **Gated attention is full attention with modifications, not a new attention family.** The token-to-token attention matrix is still computed in full.

2. **The output gate multiplies the head outputs by $\sigma(X W_g)$ before the output projection.** It adds a non-linearity between $W_V$ and $W_O$ and lets a token suppress what it retrieved, which removes the need for an attention sink.

3. **QK-norm makes logits depend on angle, not magnitude.** They are bounded by $\sqrt{d_h}$ times the learned scales, so the softmax cannot saturate because activations grew.

4. **Zero-centering the norm scale makes weight decay pull it towards 1.** It is a reparameterization, with no change to what the layer can represent.

5. **Partial RoPE splits each head into positional and position-free dimensions.**

### Next

[05_Hybrid_Linear_Attention](05_Hybrid_Linear_Attention.ipynb) covers the layers that sit between
these full-attention blocks: Gated DeltaNet, Kimi Delta Attention and Lightning Attention.

### Further Reading

- Qiu et al. (2025). *Gated Attention for Large Language Models.* https://arxiv.org/abs/2505.06708
- Related notebooks: [Qwen 3.5 replication](../../07_Model_Replications/03_Qwen3_5.ipynb), [RoPE](../../05_Papers/02_RoPE.ipynb)
""")

nb.save()
