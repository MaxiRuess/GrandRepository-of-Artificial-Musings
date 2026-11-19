# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Educational deep learning repository exploring neural network architectures through Jupyter notebooks and PyTorch/JAX. Notebooks focus on explanation and experimentation; reusable code lives in `src/`.

## Setup

```bash
python3.12 -m venv dl_101
source dl_101/bin/activate
pip install -e .
```

For GPU training via Modal:
```bash
pip install -e ".[gpu]"
modal token set
```

The `pyproject.toml` defines all dependencies. Editable install (`-e .`) makes `src/` importable from any notebook location.

## Running Notebooks

```bash
jupyter notebook
# or
jupyter lab
```

Notebooks are the primary artifact. Open and run cells interactively. All GPU-dependent notebooks support two execution modes:
- **Google Colab** — click the "Open in Colab" badge at the top of each notebook. The setup cell auto-clones the repo and installs dependencies.
- **Modal** — for Mac / no-GPU machines, kernel notebooks include a Modal fallback that runs on a remote T4 GPU.

## Architecture

```
src/                            # Importable Python package
├── utils/device.py             # set_device(), set_seed(), get_amp_config()
├── data/loaders.py             # Dataloader builders (CIFAR-10, MNIST, FashionMNIST)
├── training/trainer.py         # train_model(), train_model_amp(), train_model_grad_accum()
├── training/evaluation.py      # evaluate_model() with confusion matrix
├── models/attention.py         # naive_attention(), flash_attention(), pytorch_sdpa()
├── models/attention_variants.py # MHA, GQA, SlidingWindow, MLA, DeepSeekSparse, GatedAttention (nn.Modules with KV cache)
├── models/sequence_mixers.py   # LightningAttention, DeltaNetLayer, GatedDeltaNet, KimiDeltaAttention
├── models/rope.py              # precompute_rope_freqs(), rotate(), apply_rope()
├── models/tiny_lm.py           # TinyLM with swappable mixer, VARIANTS / ABLATIONS registry, memory_floats()
├── data/text.py                # load_tiny_shakespeare(), get_lm_batch(), RecallTask (key-value recall)
├── training/variant_experiments.py # Train every attention variant: run(), sweep CLI, per-step logs, alerts
├── models/resnet.py            # make_resnet18_cifar10(), CheckpointedResNet18
├── models/lora.py              # LoRALinear, LoRAModel (from-scratch LoRA)
├── models/dqn.py               # QNetwork, ReplayBuffer (DQN components)
├── models/ppo.py               # ActorCritic, ContinuousActorCritic, RolloutBuffer
├── models/grpo.py              # compute_group_advantages(), compute_per_token_kl()
├── models/dpo.py               # compute_dpo_loss()
└── infra/modal_runner.py       # Modal GPU runner: run_training(), run_attention_benchmark()

notebooks/
├── 01_Fundamentals/            # Micrograd, MakeMore series, Attention basics
├── 02_Architectures/
│   ├── CNNs/                   # AlexNet, VGG-16, LeNet-5, ResNet-18, MoE
│   ├── RNNs/                   # RNN/LSTM sentiment analysis
│   ├── Transformers/           # GPT-2, Transformers from scratch, ViT, BERT
│   ├── Attention_Variants/     # 01-05: GQA, MLA, sliding window + sparse, gated attention, hybrid linear attention
│   │   │                       # 06: trains every variant (loads saved runs from results/)
│   │   └── results/            # One JSON per (task, variant, seed); results/extended = 3x-budget recall runs
│   └── hugging_face/           # HuggingFace playgrounds (NLP, image detection)
├── 03_Training_Techniques/     # Flash Attention, Mixed Precision, Gradient Accumulation, LoRA/QLoRA
├── 04_Reinforcement_Learning/  # DQN, PPO (discrete + continuous), GRPO, PPO Pendulum
├── 05_Papers/                  # DPO, RoPE, Attention Is All You Need, Mixture of Experts
├── 06_Kernels/                 # Triton GPU kernels (see Kernel Notebooks below)
│   ├── kernels/                # Standalone Triton kernel modules (.py)
│   │   ├── vector_add.py       # Element-wise addition
│   │   ├── softmax.py          # Fused row-wise softmax
│   │   ├── matmul.py           # Tiled matrix multiplication
│   │   ├── layer_norm.py       # Fused LayerNorm + RMSNorm
│   │   └── fused_attention.py  # FlashAttention-style fused attention
│   ├── 01_Vector_Add.ipynb     # Element-wise ops, 1D grid, masking
│   ├── 02_Softmax.ipynb        # Row-wise reduction, fusion (3→1 pass)
│   ├── 03_Matrix_Multiply.ipynb # Tiling, 2D grid, tl.dot, TFLOPS
│   ├── 04_LayerNorm.ipynb      # Fused normalization, learnable params, RMSNorm
│   └── 05_Fused_Attention.ipynb # FlashAttention: online softmax + tiling
├── 07_Model_Replications/      # DeepSeek-V3, Nemotron-3 Super, Qwen 3.5, Kimi K2
└── 08_JAX/                     # JAX ecosystem
    ├── 01_JAX_Fundamentals.ipynb    # jax.grad, jax.jit, jax.vmap, pure functions
    ├── 02_Neural_Net_JAX.ipynb      # MLP on MNIST from scratch (no Flax)
    └── 03_XLA_vs_Triton.ipynb       # Compiler-driven vs hand-written kernels

scripts/attention_variants/     # Generators for the Attention_Variants notebooks (build_0N.py -> notebook; see its README)

data/                           # Auto-downloaded datasets (CIFAR-10, MNIST, FashionMNIST)
```

### Key patterns

- **Notebooks import from `src/`** — each notebook adds the project root to `sys.path` at the top, then imports shared utilities from `src.*`. Colab-aware: auto-clones repo when in Google Colab.
- **New shared code goes in `src/`**, not inline in notebooks. Models → `src/models/`, training utils → `src/training/`, data loading → `src/data/`.
- **Modal for GPU training** — `src/infra/modal_runner.py` provides `run_training()` and `run_attention_benchmark()` that run on remote NVIDIA GPUs. Called via `.remote()` from notebooks.
- **Attention variants live in `src/models/attention_variants.py` (softmax family) and `src/models/sequence_mixers.py` (linear/recurrent family)**. The `Attention_Variants` notebooks and the Model Replications import them and display source per class with `inspect.getsource(ClassName)` (fine for plain `nn.Module`s; the `Path(...).read_text()` rule applies only to Triton kernels). Each module has a `__main__` self-check: `python -m src.models.attention_variants`.
- **Notebooks three levels deep** (e.g. `02_Architectures/Attention_Variants/`) use `sys.path.insert(0, os.path.abspath('../../..'))`.
- **Attention-variant training experiments** run from the repo root: `python -m src.training.variant_experiments --task lm recall --seeds 0 1 2` (add `--shard i/n` to split the job list across processes; existing result files are skipped, so a sweep resumes). Every variant shares one recipe; a change for one variant must be a new entry in `VARIANTS`/`ABLATIONS` in `src/models/tiny_lm.py`, never a silent tweak. Notebook 06 only loads `results/`; it does not train unless `RERUN = True`. The six notebooks are generated by `scripts/attention_variants/build_0N.py`: a hand edit to a notebook must be mirrored in its script.
- **Three tasks**: `lm` (character-level Shakespeare), `recall` (key-value recall, up to 64 pairs, 135 tokens) and `recall_long` (the same 64 keys with 6 filler tokens after each pair, up to 528 tokens). `recall_long` tests finding the right tokens in a long noisy context, not how many pairs a fixed-size state can hold.
- **Apple Silicon training notes** (measured on an M3 Max, PyTorch 2.15): use `mps` in float32; autocast gave no speed-up for these small models and `torch.compile` fails on the recurrent mixers. About 5 processes can share the GPU usefully, 8 made total throughput worse. That holds for the short tasks only: on `recall_long` each process needs 3 to 8 GB, 5 processes thrash a 36 GB machine and even 3 make it unusable for other work, so run it with one process. On battery the Mac sleeps and Low Power Mode throttles: plug in and wrap long sweeps in `caffeinate -i`.
- **Fidelity details that small replicas need** (each was found by a stalled training run, see notebook 06): delta-rule layers need the short causal convolution (`conv_size=4`, the default for `GatedDeltaNet` and `KimiDeltaAttention`; `conv_size=0` gives the bare rule used in notebook 05 and the ablations); the DSA indexer needs RoPE; a RoPE *fraction* tuned for 256-dim heads leaves too few frequencies on 16-dim heads.
- **Model Replications** build scaled-down versions of frontier LLMs (DeepSeek-V3, Nemotron-3, Qwen 3.5, Kimi K2) from scratch, reusing concepts from earlier notebooks.
- **All formulas in notebooks use `$...$`** (single dollar, left-aligned), never `$$...$$` (centered display math).
- **Static comparison tables use markdown**, not pandas DataFrames.
- Device detection prioritizes Apple MPS, then CUDA, then CPU (`src/utils/device.py`).
- Datasets auto-download to `data/` on first run via torchvision.

### Kernel notebook patterns

- **Kernel code lives in `notebooks/06_Kernels/kernels/*.py`** — standalone modules with docstring, `@triton.jit` kernel, Python wrapper, and `__main__` correctness check.
- **Notebooks import kernels** via `from kernels.X import ...`. Source is displayed using `Path("kernels/X.py").read_text()` (not `inspect.getsource` — Triton's `JITFunction` objects break `inspect`).
- **Dual execution: Colab + Modal** — each kernel notebook has a `benchmark_fn()` for direct CUDA execution and a self-contained `@app.function` for Modal. The Modal function **must inline all `@triton.jit` code** because Triton JIT decorators can't survive Modal's pickle serialization.
- **Modal image uses `python_version="3.12"`** to match the local Python version (required for `serialized=True` functions).

### Colab patterns

- **Every GPU-dependent notebook has a Colab badge** at the top (cell 0).
- **Setup cell detects Colab** and clones the repo:
  ```python
  if "google.colab" in str(get_ipython()):
      if not os.path.exists("/content/DeepLearning_101"):
          !git clone --depth 1 https://github.com/MaxiRuess/DeepLearning_101.git /content/DeepLearning_101
      os.chdir("/content/DeepLearning_101/notebooks/<subpath>")
      sys.path.insert(0, "/content/DeepLearning_101")
  ```
- **Triton is installed in Colab** via `!pip install -q triton` in the runtime detection cell.

### JAX notebook patterns

- **Pure JAX only** — no Flax, Equinox, or other high-level frameworks. The point is to show the functional programming approach.
- **Runs on CPU** — no GPU required. JAX notebooks work on any Colab runtime (CPU or GPU/TPU).
- **Uses scikit-learn for data** (not torchvision) to keep JAX notebooks independent of PyTorch.

## Dependencies

Core stack: PyTorch, torchvision, transformers (HuggingFace), pytorch-lightning, torchmetrics, matplotlib, numpy, pandas, tqdm, mlxtend.

Optional: `modal` (for remote GPU training — install with `pip install -e ".[gpu]"`).

Optional: `peft`, `bitsandbytes`, `trl`, `datasets`, `accelerate` (for LLM fine-tuning — install with `pip install -e ".[llm]"`).

Optional: `gymnasium` (for RL notebooks — install with `pip install -e ".[rl]"`).

Optional: `triton` (for GPU kernel notebooks — install with `pip install -e ".[kernels]"`).

Optional: `jax`, `jaxlib` (for JAX notebooks — install with `pip install jax jaxlib`).
