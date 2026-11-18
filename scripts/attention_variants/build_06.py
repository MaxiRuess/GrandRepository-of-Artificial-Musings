import os
from pathlib import Path
from nbbuild import Notebook

RERUN_FLAG = "True" if os.environ.get("NB06_RERUN") else "False"   # only for testing the RERUN cell
RERUN_LIST = '["mha"]' if os.environ.get("NB06_RERUN") else '["mha", "swa_local"]'

HERE = Path(__file__).parent
def text(name):
    """Commentary written after the results exist (kept in separate files)."""
    p = HERE / f"nb06_{name}.md"
    return p.read_text() if p.exists() else f"*({name}: to be written once the results are in)*"

nb = Notebook("06_Training_Comparison.ipynb")

nb.md(r"""
# Attention Variants 6: Training Every Variant

Notebooks 1 to 5 measured what each attention variant **stores and computes**. This notebook
measures what that costs in **model quality**: we train the same small language model with each
variant, changing only the sequence-mixing layer, on two tasks.

- **Character-level language modeling** (Tiny Shakespeare): general quality.
- **Key-value recall** (synthetic): store a list of key-value pairs, then look some of them up.
  This probes the two limits the earlier notebooks predicted: how far back a layer can see, and
  how many associations a fixed-size state can hold.

**How to read the results.** Most of these variants were designed to save memory or compute, with
the aim of *matching* standard attention, not beating it. So the question for each one is "what
does the saving cost?", and a tie with full attention is a good result. The models here are tiny
(4 layers, width 128, under 1M parameters) and the contexts short. Every number is the mean over
3 seeds with its spread (the standard deviation across those three runs), and differences smaller
than that spread should be read as ties.

The notebook has four parts:

1. Results on the two tasks under an identical training budget (Sections 3 and 4)
2. Cases where a simplified or scaled-down implementation trained badly, how the training logs
   exposed them, and what fixed them (Section 5)
3. What changes when the slow learners get three times the budget (Section 6)
4. Summary and limits of these experiments (Section 7)

The training runs take a few hours in total, so this notebook **loads saved results** from
`results/`. Set `RERUN = True` in Section 2 to train a variant yourself.

Code: `src/models/tiny_lm.py` (model), `src/data/text.py` (tasks),
`src/training/variant_experiments.py` (training loop, logging and sweep).
""")

nb.setup("""
import json
from pathlib import Path
import numpy as np
from src.models.tiny_lm import VARIANTS, ABLATIONS, ModelConfig, TinyLM, memory_floats
from src.data.text import RecallTask
from src.training import variant_experiments as exp
""")

nb.md(r"""
## 1. The Setup

Every model is the same decoder-only network: token embedding, 4 pre-norm blocks (sequence mixer,
then MLP), final norm, output head. Only the mixer changes.

Three choices keep the comparison fair:

- **Position information is as equal as the designs allow.** There is no positional embedding.
  Every attention layer gets position from RoPE on all head dimensions (MHA, GQA, sliding window,
  gated attention). MLA and DSA use MLA's decoupled RoPE, whose positional key is half the head
  size as in DeepSeek; Section 5 checks how much that matters. The recurrent mixers are
  order-aware by construction.
- **Same training recipe.** AdamW, the same learning-rate schedule, batch size, number of steps and
  gradient clipping for every variant; 3 seeds each.
- **The sparse-attention indexer is trained as in the paper.** It gets no gradient from the
  language-modeling loss, so its KL alignment loss is added, with dense attention for the first
  25% of training (warm-up) and top-k selection afterwards.
""")

nb.code(r"""
print(inspect.getsource(TinyLM))
""")

nb.code(r"""
MAIN = [name for name in VARIANTS if name not in ABLATIONS]
LABEL = {k: v[0] for k, v in VARIANTS.items()}

cfg = ModelConfig(vocab_size=65)
print(f"Shared configuration: d_model={cfg.d_model}, layers={cfg.n_layers}, heads={cfg.n_heads}, "
      f"GQA K/V heads={cfg.n_kv_heads}, window={cfg.window}, DSA top-k={cfg.top_k}, "
      f"mixer state width={cfg.d_state}, short-conv kernel={cfg.conv_size}\n")

print(f"{'variant':<24}{'layers (4)':<44}{'params':>9}{'floats kept @1024 tokens':>26}")
print("-" * 103)
for name in MAIN:
    model = TinyLM(name, cfg)
    params = sum(p.numel() for p in model.parameters())
    print(f"{LABEL[name]:<24}{' '.join(model.layer_kinds):<44}{params:>9,}{memory_floats(model, 1024):>26,}")
""")

nb.md(r"""
"Floats kept" is what the model must hold to keep decoding after 1,024 tokens: the KV caches of its
attention layers plus the states of its recurrent layers. It is computed from the architecture, not
learned, and it is the saving each variant is buying.

The hybrids follow the published patterns: three linear layers, then one full-attention layer
(gated attention for Gated DeltaNet as in Qwen3-Next, MLA for Kimi Delta Attention and Lightning
Attention).

## 2. Loading the Results
""")

nb.code(r"""
RERUN = __RERUN_FLAG__          # True: also train the variants below now (a few minutes each on a GPU)
RERUN_VARIANTS = __RERUN_LIST__
RESULTS = Path("results")

if RERUN:
    device = exp.pick_device()                # Apple GPU ("mps") if available, then CUDA, then CPU
    print(f"Training on: {device}")
    here = os.getcwd()
    rerun_dir = Path(here) / "results_rerun"  # kept apart from the saved runs that the text refers to
    os.chdir("../../..")                      # the training code expects the repo root (data/ lives there)
    for task in ("lm", "recall"):
        for variant in RERUN_VARIANTS:
            result = exp.run(task, variant, seed=0, device=device, verbose=False)
            out = rerun_dir / task / f"{variant}_s0.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=1))
            final = {k: round(v, 4) for k, v in result["final"].items() if isinstance(v, float)}
            print(f"  {task}/{variant} seed 0: {final}  -> {out.relative_to(here)}")
    os.chdir(here)


def load(task, root=RESULTS):
    # {variant: [result dict per seed]} in the order of VARIANTS
    runs = {name: [] for name in VARIANTS}
    for path in sorted((root / task).glob("*.json")):
        r = json.loads(path.read_text())
        runs[r["variant"]].append(r)
    return {k: sorted(v, key=lambda r: r["seed"]) for k, v in runs.items() if v}

lm, recall = load("lm"), load("recall")
for name, runs in (("lm", lm), ("recall", recall)):
    all_runs = [r for rs in runs.values() for r in rs]
    print(f"{name:<7} {len(runs)} variants, {len(all_runs)} runs, seeds {sorted({r['seed'] for r in all_runs})}, "
          f"{all_runs[0]['config']['steps']} steps each, trained on {sorted({r['device'] for r in all_runs})}, "
          f"status {sorted({r['status'] for r in all_runs})}")

first = lm["mha"][0]["config"]
print(f"\nRecipe: AdamW, peak lr {first['lr']}, {first['warmup_steps']} warm-up steps then cosine decay, "
      f"weight decay {first['weight_decay']}, gradient clipping at {first['grad_clip']}")

FAMILY = {"mha": "tab:gray", "gqa": "tab:blue", "mqa": "tab:blue", "mla": "tab:blue", "mla_wide_rope": "tab:blue",
          "gated_full": "tab:purple", "gated": "tab:purple",
          "swa_local": "tab:orange", "swa_mix": "tab:orange", "dsa": "tab:orange", "dsa_norope": "tab:orange",
          "hybrid_gdn_conv": "tab:green", "hybrid_kda_conv": "tab:green", "hybrid_lightning": "tab:green",
          "hybrid_gdn": "tab:green", "hybrid_kda": "tab:green",
          "gdn_only_conv": "tab:red", "lightning_only": "tab:red", "gdn_only": "tab:red"}
FAMILY_NAMES = {"tab:gray": "baseline", "tab:blue": "smaller cache per token", "tab:purple": "gated block",
                "tab:orange": "fewer tokens attended", "tab:green": "hybrid 3:1", "tab:red": "no attention"}
STYLE = dict(zip(MAIN, ["-", "-", "--", ":", "-", "-", "--", ":", "-", "--", ":", "-", "--"]))

def stats(runs, key):
    vals = np.array([key(r) for r in runs])
    return vals.mean(), vals.std(), vals

val_loss = lambda r: r["final"]["val_loss"]
""")

nb.md(r"""
## 3. Task 1: Character-Level Language Modeling

Each model is trained to predict the next character of Tiny Shakespeare with a context of 128
characters. We report the validation loss (cross-entropy in nats per character, lower is better)
on the same held-out windows for every run.
""")

nb.code(r"""
base_mean, base_std, _ = stats(lm["mha"], val_loss)
base_mem = lm["mha"][0]["memory_floats"]["1024"]

print(f"{'variant':<24}{'val loss (mean ± std)':>22}{'vs MHA':>9}{'params':>10}{'memory vs MHA':>15}")
print("-" * 80)
for name in MAIN:
    mean, std, _ = stats(lm[name], val_loss)
    mem = lm[name][0]["memory_floats"]["1024"] / base_mem
    print(f"{LABEL[name]:<24}{mean:>14.4f} ± {std:.4f}{mean - base_mean:>+9.4f}{lm[name][0]['params']:>10,}{mem:>14.1%}")
print(f"\nSeed-to-seed spread of the MHA baseline: ± {base_std:.4f}")
""")

nb.code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))

# Left: validation loss per variant with individual seeds
for i, name in enumerate(MAIN):
    mean, std, vals = stats(lm[name], val_loss)
    axes[0].bar(i, mean, yerr=std, color=FAMILY[name], alpha=0.75, capsize=3)
    axes[0].scatter([i] * len(vals), vals, color="black", s=10, zorder=3)
axes[0].axhline(base_mean, color="gray", linestyle=":")
axes[0].set_xticks(range(len(MAIN)))
axes[0].set_xticklabels([LABEL[n] for n in MAIN], rotation=40, ha="right")
all_vals = np.concatenate([stats(lm[n], val_loss)[2] for n in MAIN])
axes[0].set_ylim(all_vals.min() - 0.02, all_vals.max() + 0.02)
axes[0].set_ylabel("Validation loss (nats/char)")
axes[0].set_title("Language modeling: final validation loss (dots = seeds, axis truncated)")

# Right: the trade-off, loss against memory
for name in MAIN:
    mean, std, _ = stats(lm[name], val_loss)
    mem = lm[name][0]["memory_floats"]["1024"]
    axes[1].errorbar(mem, mean, yerr=std, fmt="o", color=FAMILY[name], capsize=3)
    offset = {"hybrid_kda_conv": (-98, 6), "hybrid_gdn_conv": (8, 12), "swa_mix": (6, -12),
              "mqa": (-28, 6)}.get(name, (5, 4))          # nudge labels that would overlap
    axes[1].annotate(LABEL[name], (mem, mean), textcoords="offset points", xytext=offset, fontsize=8)
axes[1].set_xscale("log")
axes[1].set_xlabel("Floats kept after 1,024 tokens (log scale)")
axes[1].set_ylabel("Validation loss (nats/char)")
axes[1].set_title("Quality vs memory")
axes[1].grid(alpha=0.3)
handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=l) for c, l in FAMILY_NAMES.items()]
axes[1].legend(handles=handles, fontsize=8)
plt.tight_layout()
plt.show()
""")

nb.code(r"""
def plot_curves(ax, runs_by_name, names, key, styles=None):
    for name in names:
        runs = runs_by_name[name]
        steps = [c["step"] for c in runs[0]["curve"]]
        curve = np.mean([[c[key] for c in r["curve"]] for r in runs], axis=0)
        ax.plot(steps, curve, linestyle=(styles or STYLE).get(name, "-"), color=FAMILY[name], alpha=0.85, label=LABEL[name])
    ax.set_xlabel("Training step")
    ax.grid(alpha=0.3)

fig, ax = plt.subplots(figsize=(8.5, 4.4))
plot_curves(ax, lm, MAIN, "val_loss")
ax.set_ylabel("Validation loss (mean over seeds)")
ax.set_title("Language modeling: validation curves")
ax.set_ylim(1.55, 2.0)
ax.legend(fontsize=7, ncol=2)
plt.show()

last_drop = {name: np.mean([r["curve"][-2]["val_loss"] - r["curve"][-1]["val_loss"] for r in lm[name]]) for name in MAIN}
print("Improvement over the last 150 steps (mean over seeds):")
print("  " + ", ".join(f"{LABEL[n]} {d:.3f}" for n, d in last_drop.items()))
""")

nb.md(text("lm"))

nb.md(r"""
## 4. Task 2: Key-Value Recall

Each sequence lists $P$ key-value pairs, a separator, and then 8 queries. A query is a key that
appeared earlier; the model must output its value. Keys are unique within a sequence, so the only
way to answer is to find the pair in the context.

`k1 v1 k2 v2 ... kP vP SEP q1 a1 q2 a2 ...`

The model is trained on a mix of $P \in \{2, 4, 8, 16, 32\}$ and scored on the answers only. Chance
level is 1/64, about 1.6%. With $P = 32$ the pairs occupy 64 tokens, so an early pair is up to 80
tokens before its query.

One property of the task to keep in mind: queries are drawn with replacement, and earlier queries
stay in the context together with their answers. A query whose key was already asked can be
answered by looking a few tokens back, without reaching the original pair. The cell below prints
how often that happens. It does not change the ranking of the variants, but it means that a
model with a short reach still scores above zero on long contexts.
""")

nb.code(r"""
task = RecallTask(n_keys=6, n_values=6, n_queries=2)          # tiny version for display
x, y, mask = task.batch(n_pairs=3, batch_size=1, generator=torch.Generator().manual_seed(0))
show = lambda t: f"k{t}" if t < 6 else ("SEP" if t == task.sep else f"v{t - 6}")
print("input:  ", " ".join(f"{show(t):>4}" for t in x[0].tolist()))
print("target: ", " ".join(f"{show(t) if m else '.':>4}" for t, m in zip(y[0].tolist(), mask[0].tolist())))
print("\n(only the marked targets are trained and scored)")

# Share of queries whose key was already asked earlier in the same sequence (8 queries, with replacement)
n_q = RecallTask().n_queries
print("\nQueries that repeat an earlier query:  "
      + "   ".join(f"P={p}: {np.mean([1 - (1 - 1 / p) ** j for j in range(n_q)]):.0%}" for p in (2, 4, 8, 16, 32)))
""")

nb.code(r"""
pair_counts = [str(p) for p in recall["mha"][0]["config"]["pair_counts"]]
accuracy = lambda runs: np.array([[r["final"]["accuracy"][p] for p in pair_counts] for r in runs])
acc = {name: accuracy(recall[name]) for name in MAIN}

def print_accuracy_table(acc_by_name):
    print(f"{'accuracy by pairs stored':<30}" + "".join(f"{'P=' + p:>13}" for p in pair_counts))
    print("-" * (30 + 13 * len(pair_counts)))
    for name, a in acc_by_name.items():
        print(f"{LABEL[name]:<30}" + "".join(f"{m:>7.1%} ±{s:>4.0%}" for m, s in zip(a.mean(0), a.std(0))))

print_accuracy_table(acc)
""")

nb.code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.1]})

means = np.array([a.mean(0) for a in acc.values()])
im = axes[0].imshow(means, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
axes[0].set_xticks(range(len(pair_counts)))
axes[0].set_xticklabels(pair_counts)
axes[0].set_yticks(range(len(acc)))
axes[0].set_yticklabels([LABEL[n] for n in acc])
for i in range(means.shape[0]):
    for j in range(means.shape[1]):
        axes[0].text(j, i, f"{means[i, j]:.0%}", ha="center", va="center", fontsize=8)
axes[0].set_xlabel("Pairs stored (P)")
axes[0].set_title("Recall accuracy after 2,000 steps (mean over seeds)")
fig.colorbar(im, ax=axes[0], shrink=0.8)

plot_curves(axes[1], recall, MAIN, "mean_accuracy")
axes[1].set_ylabel("Mean accuracy over all P")
axes[1].set_title("Recall: learning curves (mean over seeds)")
axes[1].legend(fontsize=7, ncol=2)
plt.tight_layout()
plt.show()
""")

nb.md(text("recall"))

nb.md(r"""
## 5. What the Training Logs Caught

The first version of this experiment produced three results that looked like findings about the
mechanisms and were in fact findings about **simplified implementations**. Each was caught by
logging evaluation metrics during training and flagging runs that stalled, and each was traced to
one ingredient of the published design that the small-scale version had dropped or mis-scaled.

They are kept here as ablations, because they show why those ingredients exist. A fourth
comparison checks a setting that was suspected of the same problem.

| Comparison | What differs |
|---|---|
| Delta-rule layers, no conv | The short causal convolution on $q, k, v$ was omitted |
| DSA, indexer without RoPE | The indexer's queries and keys had no position information |
| Gated attention, 25% RoPE | The published fraction was kept, but on a 16-dim head it leaves only 2 rotation frequencies |
| MLA, 16-dim RoPE key | MLA's positional key is half the head size (4 frequencies here); this variant doubles it to 8 |
""")

nb.code(r"""
PAIRS = [("gdn_only", "gdn_only_conv"), ("hybrid_gdn", "hybrid_gdn_conv"), ("hybrid_kda", "hybrid_kda_conv"),
         ("dsa_norope", "dsa"), ("gated", "gated_full"), ("mla", "mla_wide_rope")]

print(f"{'model':<34}{'LM val loss':>18}{'recall P=2':>12}{'P=8':>8}{'P=32':>8}")
print("-" * 80)
for ablated, fixed in PAIRS:
    for name in (ablated, fixed):
        mean, std, _ = stats(lm[name], val_loss)
        a = accuracy(recall[name]).mean(0)
        print(f"{LABEL[name]:<34}{mean:>11.4f} ± {std:.4f}{a[0]:>12.0%}{a[2]:>8.0%}{a[4]:>8.0%}")
    print()
""")

nb.code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

# (a) delta-rule layers with and without the short convolution, on recall
for name, style in [("gdn_only", ":"), ("gdn_only_conv", "-"), ("hybrid_gdn", ":"), ("hybrid_gdn_conv", "-")]:
    steps = [c["step"] for c in recall[name][0]["curve"]]
    axes[0].plot(steps, np.mean([[c["mean_accuracy"] for c in r["curve"]] for r in recall[name]], axis=0),
                 linestyle=style, color=FAMILY[name], label=LABEL[name])
axes[0].set_title("Short convolution (recall accuracy)")
axes[0].set_ylabel("Mean accuracy over all P")

# (b) DSA indexer with and without RoPE, on language modeling
for name, style in [("dsa_norope", ":"), ("dsa", "-"), ("mla", "--")]:
    steps = [c["step"] for c in lm[name][0]["curve"]]
    axes[1].plot(steps, np.mean([[c["val_loss"] for c in r["curve"]] for r in lm[name]], axis=0),
                 linestyle=style, color=FAMILY[name], label=LABEL[name])
axes[1].set_title("Indexer position information (LM val loss)")
axes[1].set_ylabel("Validation loss")
axes[1].set_ylim(1.55, 2.4)

# (c) gated attention with 25% and full RoPE, on language modeling
for name, style in [("gated", ":"), ("gated_full", "-"), ("gqa", "--")]:
    steps = [c["step"] for c in lm[name][0]["curve"]]
    axes[2].plot(steps, np.mean([[c["val_loss"] for c in r["curve"]] for r in lm[name]], axis=0),
                 linestyle=style, color=FAMILY[name], label=LABEL[name])
axes[2].set_title("RoPE fraction in gated attention (LM val loss)")
axes[2].set_ylabel("Validation loss")
axes[2].set_ylim(1.55, 2.4)

for ax in axes:
    ax.set_xlabel("Training step")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
""")

nb.md(r"""
### Reading a plateau from the training loss

The stall of the delta-rule models on recall has a recognizable signature in the per-step log. A
model that has learned "the answer is one of the values in this sequence" but not *which* one picks
among $P$ candidates, so its loss on a batch with $P$ pairs is $\ln P$. The batches mix
$P \in \{2, ..., 32\}$, so the loss jumps between five fixed levels instead of decreasing.
""")

nb.code(r"""
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
levels = [np.log(int(p)) for p in pair_counts]
for ax, name in zip(axes, ("gdn_only", "gdn_only_conv")):
    log = recall[name][0]["train_log"]
    ax.scatter([e["step"] for e in log], [e["loss"] for e in log], s=6, color=FAMILY[name])
    for lv, p in zip(levels, pair_counts):
        ax.axhline(lv, color="gray", linestyle=":", linewidth=0.8)
        ax.text(2010, lv, f"ln {p}", fontsize=7, va="center")
    ax.set_title(f"{LABEL[name]}: training loss every 10 steps (seed 0)")
    ax.set_xlabel("Training step")
axes[0].set_ylabel("Training loss on the batch")
plt.tight_layout()
plt.show()
""")

nb.md(text("lessons"))

nb.md(r"""
## 6. More Training for the Slow Learners

Under the fixed budget of 2,000 steps, some variants were still improving on the recall task when
training stopped, or left the initial plateau late. Their scores in Section 4 therefore mix two
things: what the mechanism can do, and how quickly it learns.

To separate them, the same recall experiment is repeated with **three times the budget** (6,000
steps, with the learning-rate schedule stretched accordingly) for those variants, plus standard
attention as a control.
""")

nb.code(r"""
extended = load("recall", RESULTS / "extended")
print(f"Extended runs: {sum(len(v) for v in extended.values())} "
      f"({extended['mha'][0]['config']['steps']} steps each), variants: {[LABEL[n] for n in extended]}\n")

print(f"{'accuracy by pairs stored':<26}{'steps':>7}" + "".join(f"{'P=' + p:>13}" for p in pair_counts))
print("-" * (33 + 13 * len(pair_counts)))
for name, runs in extended.items():
    for label, a in (("2,000", accuracy(recall[name])), ("6,000", accuracy(runs))):
        print(f"{LABEL[name] if label == '2,000' else '':<26}{label:>7}"
              + "".join(f"{m:>7.1%} ±{s:>4.0%}" for m, s in zip(a.mean(0), a.std(0))))
""")

nb.code(r"""
names = list(extended)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))

for name in names:
    for r in extended[name]:                      # one line per seed: the spread is part of the story
        axes[0].plot([c["step"] for c in r["curve"]], [c["mean_accuracy"] for c in r["curve"]],
                     color=FAMILY[name], linestyle=STYLE.get(name, ":"), alpha=0.7,
                     label=LABEL[name] if r["seed"] == extended[name][0]["seed"] else None)
axes[0].axvline(2000, color="gray", linestyle=":")
axes[0].text(2050, 0.27, "budget of Section 4", fontsize=8, color="gray")
axes[0].set_xlabel("Training step")
axes[0].set_ylabel("Mean accuracy over all P")
axes[0].set_title("Recall with 3x the budget (one line per seed)")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

width = 0.38
for i, name in enumerate(names):
    short, long = accuracy(recall[name])[:, -1], accuracy(extended[name])[:, -1]
    axes[1].bar(i - width / 2, short.mean(), width, yerr=short.std(), color=FAMILY[name], alpha=0.4, capsize=3)
    axes[1].bar(i + width / 2, long.mean(), width, yerr=long.std(), color=FAMILY[name], alpha=0.9, capsize=3)
axes[1].set_xticks(range(len(names)))
axes[1].set_xticklabels([LABEL[n] for n in names], rotation=30, ha="right")
axes[1].set_ylabel("Accuracy at P = 32")
axes[1].set_title("Hardest setting: 2,000 steps (light) vs 6,000 steps (dark)")
axes[1].grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()
""")

nb.md(text("extended"))

nb.md(text("summary"))

for cell in nb.cells:
    cell.source = cell.source.replace("__RERUN_FLAG__", RERUN_FLAG).replace("__RERUN_LIST__", RERUN_LIST)
nb.save()
