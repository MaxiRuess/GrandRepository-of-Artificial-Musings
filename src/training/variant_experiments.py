"""
Train the same tiny language model with each attention variant and save the results.

Three tasks:
- "lm":          character-level language modeling on Tiny Shakespeare (general quality)
- "recall":      synthetic key-value recall (how far back a variant can retrieve, and
                 how many associations it can hold), up to 32 pairs / 80 tokens
- "recall_long": the same recall task with up to 64 pairs spread over 528 tokens
                 (6 filler tokens after every pair), long enough that context length
                 and state size actually limit the variants

Every variant uses the same width, depth, optimizer, schedule, batch size and
number of steps. One JSON file is written per (task, variant, seed) as soon as
that run finishes, and existing files are skipped, so a sweep can be resumed.

Logging: every run streams a JSON-lines log (loss, indexer loss, gradient norm,
learning rate every 10 steps; evaluation metrics every eval) next to its result
file, and the same records are stored in the result. Lines starting with "ALERT"
are printed when a run diverges (non-finite loss), stalls (no improvement over
several evaluations) or crashes; a crash is recorded and the sweep moves on.

Usage:
    python -m src.training.variant_experiments --task lm --seeds 0 1 2
    python -m src.training.variant_experiments --task recall --variants mha swa_local --seeds 0

    # Full sweep, 5 processes sharing one GPU (each takes every 5th job):
    for i in 0 1 2 3 4; do python -m src.training.variant_experiments --task lm recall --shard $i/5 & done

Device notes (measured on an M3 Max, PyTorch 2.15): the Apple GPU ("mps") in plain
float32 is ~2.8x faster than CPU for the attention variants. Autocast gave no speed-up
at this model size and torch.compile failed on the recurrent mixers, so neither is used.
The models are small enough that several processes can share the GPU; 5 in parallel
gave ~3x the throughput of running one at a time.
"""

import argparse
import json
import math
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.text import load_tiny_shakespeare, get_lm_batch, RecallTask
from src.models.tiny_lm import VARIANTS, ModelConfig, TinyLM, memory_floats

DEFAULT_OUT = "notebooks/02_Architectures/Attention_Variants/results"

TASK_DEFAULTS = {
    #          steps  batch  eval_every
    "lm":     dict(steps=1500, batch_size=32, eval_every=150, block_size=128),
    "recall": dict(steps=2000, batch_size=64, eval_every=200, pair_counts=[2, 4, 8, 16, 32]),
    # 6 fillers after each pair: 64 pairs span 512 tokens. The number of distinct keys stays
    # at 64, because more keys (tried: 128 to 512) keep even MHA on the plateau for thousands
    # of steps. Batch 64 as for "recall": at 32, MHA was still on the plateau after 4,000 steps.
    # Evaluation runs in chunks: one 512-example batch of 528 tokens needs several GB.
    "recall_long": dict(steps=4000, batch_size=64, eval_every=250, pair_counts=[2, 4, 8, 16, 32, 64],
                        gap=6, eval_examples=256, eval_chunk=64),
}
LOG_EVERY = 10               # steps between entries of the per-step training log
# A run is flagged as stalled if its eval metric improves by less than this over 3 evals
PLATEAU_TOLERANCE = {"lm": 0.005, "recall": 0.01, "recall_long": 0.01}
PLATEAU_WINDOW = 3
DSA_WARMUP_FRACTION = 0.25   # share of training with dense attention while the indexer warms up
LR, WARMUP_STEPS, WEIGHT_DECAY, GRAD_CLIP = 1e-3, 100, 0.01, 1.0


def lr_at(step, total):
    """Linear warm-up, then cosine decay to 10% of the peak."""
    if step < WARMUP_STEPS:
        return LR * (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, total - WARMUP_STEPS)
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


# ---------------------------------------------------------------------------
# Tasks: each provides train_batch() -> (x, y, loss_mask or None) and evaluate(model) -> dict
# ---------------------------------------------------------------------------

class LMTask:
    def __init__(self, cfg, seed, device):
        self.train, self.val, vocab = load_tiny_shakespeare()
        self.vocab_size = len(vocab)
        self.block, self.bs, self.device = cfg["block_size"], cfg["batch_size"], device
        self.gen = torch.Generator().manual_seed(seed)
        self.max_len = self.block

    def train_batch(self):
        x, y = get_lm_batch(self.train, self.block, self.bs, self.gen)
        return x.to(self.device), y.to(self.device), None

    @torch.no_grad()
    def evaluate(self, model, n_batches=20):
        gen = torch.Generator().manual_seed(1234)   # same validation windows for every run
        losses = []
        for _ in range(n_batches):
            x, y = get_lm_batch(self.val, self.block, 64, gen)
            logits, _ = model(x.to(self.device))
            losses.append(F.cross_entropy(logits.flatten(0, 1), y.to(self.device).flatten()).item())
        return {"val_loss": sum(losses) / len(losses)}


class RecallExperiment:
    def __init__(self, cfg, seed, device):
        self.task = RecallTask(gap=cfg.get("gap", 0))
        self.n_examples, self.chunk = cfg.get("eval_examples", 512), cfg.get("eval_chunk")
        self.vocab_size = self.task.vocab_size
        self.pair_counts, self.bs, self.device = cfg["pair_counts"], cfg["batch_size"], device
        self.gen = torch.Generator().manual_seed(seed)
        self.max_len = self.task.seq_len(max(self.pair_counts))

    def train_batch(self):
        n_pairs = self.pair_counts[torch.randint(0, len(self.pair_counts), (1,), generator=self.gen).item()]
        x, y, m = self.task.batch(n_pairs, self.bs, self.gen)
        return x.to(self.device), y.to(self.device), m.to(self.device)

    @torch.no_grad()
    def evaluate(self, model):
        gen = torch.Generator().manual_seed(1234)   # same examples for every run
        acc = {}
        for n_pairs in self.pair_counts:
            x, y, m = self.task.batch(n_pairs, self.n_examples, gen)
            chunk = self.chunk or self.n_examples   # long sequences: forward in pieces to bound memory
            pred = torch.cat([model(x[i:i + chunk].to(self.device))[0].argmax(-1).cpu()
                              for i in range(0, self.n_examples, chunk)])
            acc[str(n_pairs)] = (pred == y)[m].float().mean().item()
        return {"accuracy": acc, "mean_accuracy": sum(acc.values()) / len(acc)}


TASKS = {"lm": LMTask, "recall": RecallExperiment, "recall_long": RecallExperiment}


# ---------------------------------------------------------------------------
# One training run
# ---------------------------------------------------------------------------

def score_of(task_name, metrics):
    """Single 'higher is better' number used for plateau detection."""
    return -metrics["val_loss"] if task_name == "lm" else metrics["mean_accuracy"]


def run(task_name, variant, seed, steps=None, device="cpu", verbose=True, log_path=None):
    """
    Train one model. Returns the result dict (see keys at the bottom).

    log_path: optional file that receives one JSON line per logged step / evaluation
        while training is in progress, so a run can be watched live.
    """
    cfg = dict(TASK_DEFAULTS[task_name])
    if steps is not None:
        cfg["steps"] = steps
    steps = cfg["steps"]
    tag = f"[{task_name}/{variant} s{seed}]"

    torch.manual_seed(seed)
    task = TASKS[task_name](cfg, seed, device)
    model_cfg = ModelConfig(vocab_size=task.vocab_size, max_seq_len=max(1024, task.max_len))
    model = TinyLM(variant, model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    log_file = open(log_path, "w") if log_path else None

    def record(store, entry):
        store.append(entry)
        if log_file:
            log_file.write(json.dumps(entry) + "\n")
            log_file.flush()

    train_log, curve, alerts = [], [], []
    status, t0 = "completed", time.perf_counter()
    for step in range(steps):
        # DSA: dense attention first so the indexer can learn, then top-k selection
        model.set_dense_warmup(step < DSA_WARMUP_FRACTION * steps)
        lr = lr_at(step, steps)
        for group in opt.param_groups:
            group["lr"] = lr

        x, y, mask = task.train_batch()
        logits, aux = model(x)
        if mask is None:
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        else:
            loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad()
        (loss + aux).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)  # norm before clipping
        opt.step()

        if not torch.isfinite(loss):
            status = "diverged"
            alerts.append({"step": step + 1, "kind": "diverged"})
            print(f"ALERT {tag} diverged: non-finite loss at step {step + 1}", flush=True)
            break

        if (step + 1) % LOG_EVERY == 0:
            record(train_log, {"step": step + 1, "loss": loss.item(), "aux_loss": aux.item(),
                               "grad_norm": float(grad_norm), "lr": lr})

        if (step + 1) % cfg["eval_every"] == 0 or step + 1 == steps:
            model.eval()
            model.set_dense_warmup(False)   # always evaluate with sparse selection on
            metrics = task.evaluate(model)
            model.train()
            record(curve, {"step": step + 1, "train_loss": loss.item(), **metrics})
            if verbose:
                shown = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()
                         if k != "accuracy"}
                print(f"  {tag} step {step + 1:>5}  train {loss.item():.4f}  grad {float(grad_norm):.2f}  {shown}",
                      flush=True)

            # Stall check: no real improvement over the last few evaluations, while the
            # learning rate is still high enough that progress would be expected
            scores = [score_of(task_name, c) for c in curve]
            stalled = (len(scores) > PLATEAU_WINDOW
                       and max(scores[-PLATEAU_WINDOW:]) - scores[-PLATEAU_WINDOW - 1] < PLATEAU_TOLERANCE[task_name])
            solved = task_name != "lm" and scores[-1] >= 0.99      # flat at the ceiling is not a stall
            if (stalled and not solved and step + 1 <= 0.7 * steps
                    and not any(a["kind"] == "plateau" for a in alerts)):
                alerts.append({"step": step + 1, "kind": "plateau", "score": scores[-1]})
                print(f"ALERT {tag} plateau: eval metric flat since step "
                      f"{curve[-PLATEAU_WINDOW - 1]['step']} (now {shown})", flush=True)

    if log_file:
        log_file.close()

    scores = [score_of(task_name, c) for c in curve]
    still_improving = len(scores) >= 2 and scores[-1] - scores[-2] > 2 * PLATEAU_TOLERANCE[task_name]
    if still_improving:
        print(f"ALERT {tag} still improving when training stopped "
              f"({scores[-2]:.4f} -> {scores[-1]:.4f}); more steps would likely help", flush=True)

    model.eval()
    return {
        "task": task_name, "variant": variant, "label": VARIANTS[variant][0], "seed": seed,
        "status": status, "alerts": alerts, "still_improving": still_improving,
        "layers": model.layer_kinds, "params": sum(p.numel() for p in model.parameters()),
        "memory_floats": {str(n): memory_floats(model, n) for n in (64, 256, 1024)},
        "final": curve[-1] if curve else None, "curve": curve, "train_log": train_log,
        "config": {**cfg, **vars(model_cfg), "lr": LR, "warmup_steps": WARMUP_STEPS,
                   "weight_decay": WEIGHT_DECAY, "grad_clip": GRAD_CLIP},
        # wall-clock is dominated by the per-token Python loop of the recurrent mixers;
        # it says nothing about the mechanisms' real cost
        "train_seconds": time.perf_counter() - t0, "device": device,
    }


def pick_device():
    """Apple GPU if available, then CUDA, then CPU (same priority as src/utils/device.py)."""
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def job_cost(task_name, variant):
    """Rough relative runtime, used only to spread slow jobs evenly across shards."""
    per_layer = {"gdn": 9, "kda": 9, "gdn_conv": 9, "kda_conv": 9, "lightning": 6}
    pattern = VARIANTS[variant][1]
    layers = sum(per_layer.get(kind, 1) for kind in pattern) / len(pattern)
    return layers * {"lm": 1.5, "recall": 1.0, "recall_long": 5.0}[task_name]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", nargs="+", choices=list(TASKS), required=True)
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    parser.add_argument("--shard", default="0/1", help="i/n: run every n-th job starting at i")
    parser.add_argument("--threads", type=int, default=None, help="torch CPU threads for this process")
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device() if args.device == "auto" else args.device
    shard, n_shards = (int(v) for v in args.shard.split("/"))

    jobs = [(t, v, s) for t in args.task for v in args.variants for s in args.seeds]
    jobs.sort(key=lambda j: -job_cost(j[0], j[1]))   # slowest first, then deal out round-robin
    jobs = jobs[shard::n_shards]
    print(f"device={device}, shard {shard}/{n_shards}: {len(jobs)} jobs", flush=True)

    for task_name, variant, seed in jobs:
        out_dir = Path(args.out) / task_name
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{variant}_s{seed}.json"
        if path.exists():
            print(f"skip {task_name}/{path.name} (exists)", flush=True)
            continue
        log_dir = Path(args.out) / "logs" / task_name
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            result = run(task_name, variant, seed, steps=args.steps, device=device,
                         log_path=log_dir / f"{variant}_s{seed}.jsonl")
        except Exception as error:   # record the crash and keep the rest of the sweep alive
            print(f"ALERT [{task_name}/{variant} s{seed}] crashed: {type(error).__name__}: {error}", flush=True)
            traceback.print_exc()
            continue
        path.write_text(json.dumps(result, indent=1))
        print(f"saved {task_name}/{path.name}  ({result['train_seconds']:.0f}s, {result['status']})", flush=True)


if __name__ == "__main__":
    main()
