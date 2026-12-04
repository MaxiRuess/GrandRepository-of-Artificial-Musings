# Attention Variants notebook generators

The six notebooks in `notebooks/02_Architectures/Attention_Variants/` were written as Python
scripts, one per notebook, and can be regenerated from them.

- `nbbuild.py`: small helper (Colab badge, setup cell, save)
- `build_01.py` ... `build_06.py`: one script per notebook
- `nb06_*.md`: the prose sections of notebook 06, which quote numbers from `results/`

Regenerate and execute one notebook, from this folder:

```bash
python build_05.py
jupyter nbconvert --to notebook --execute --inplace ../../notebooks/02_Architectures/Attention_Variants/05_Hybrid_Linear_Attention.ipynb
```

A build **overwrites** the notebook and drops its outputs, so it has to be executed afterwards.
If a notebook is edited by hand, make the same change in its script, otherwise the next build
undoes it. To check for drift without touching the repo, set `NB_OUT=/some/tmp/dir` and compare.

## Inference benchmark

From the repository root, with the project dependencies installed:

```bash
python -m scripts.attention_variants.benchmark --device cpu --lengths 128 512 1024
python -m scripts.attention_variants.benchmark --device mps --lengths 128 512
python -m scripts.attention_variants.benchmark --device cuda --variants all --json benchmark.json
```

All variants use the same TinyLM dimensions, token inputs and context lengths.
For each trial, prefill starts with empty caches and produces final-token logits.
Decode passes one predetermined token at a time through the populated caches,
excluding sampling, tokenization and training-only losses. **Decode ms** is the
median trial time divided by the number of decode steps; **tokens/s** is aggregate across the batch. Warmup
trials are excluded and GPU work is synchronized around both measurements.
A short cached-vs-full logits check runs before timing each variant. For DSA
the check stays within the top-k budget because tied indexer scores can produce
different selections across tensor shapes. Timed runs use the configured top-k
budget at every context length.

**Cache KiB** counts the live KV tensors, compressed latents, indexer keys and
recurrent state immediately after prefill. **Backing KiB** also captures storage
kept alive by views, such as a sliding-window slice of a larger tensor. Neither
number includes model weights, activations, temporary allocations or allocator
overhead.

These timings describe the repo's eager PyTorch implementations. For example,
the sparse and windowed variants still build dense scores, and the recurrent
mixers prefill with a Python loop. Use the results to compare this code, not to
predict production serving performance.
