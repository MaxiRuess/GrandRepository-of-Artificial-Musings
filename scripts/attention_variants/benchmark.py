"""Measure TinyLM inference using the repo's eager reference mixers."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import torch

from src.models.attention_variants import DeepSeekSparseAttention
from src.models.sequence_mixers import StateMixer
from src.models.tiny_lm import ABLATIONS, VARIANTS, ModelConfig, TinyLM


def inference_step(model, tokens, state):
    """Prefill a chunk or decode one token; carry separate state for each layer."""
    x = model.embed(tokens)
    for i, block in enumerate(model.blocks):
        h = block.norm1(x)
        if isinstance(block.mixer, StateMixer):
            out, state[i] = block.mixer(h, state=state[i], return_state=True)
        else:
            if state[i] is None:
                state[i] = {}
            out = block.mixer(h, cache=state[i])
        x = x + out
        x = x + block.mlp(block.norm2(x))
    return model.head(model.norm(x[:, -1:]))  # only next-token logits are needed


def state_tensors(state):
    if isinstance(state, torch.Tensor):
        yield state
    elif isinstance(state, dict):
        yield from state_tensors(tuple(state.values()))
    elif isinstance(state, (tuple, list)):
        for value in state:
            yield from state_tensors(value)


def cache_bytes(state):
    """Return logical bytes and unique backing-storage bytes, excluding metadata."""
    logical = 0
    storages = {}
    for tensor in state_tensors(state):
        logical += tensor.numel() * tensor.element_size()
        storage = tensor.untyped_storage()
        storages[tensor.device, storage.data_ptr()] = storage.nbytes()
    return logical, sum(storages.values())


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    device = torch.device(name)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def verify(model, tokens, prompt_length):
    """Check cached prefill and three decode steps against the full forward path."""
    prefix = min(prompt_length, model.cfg.max_seq_len - 3, 96)
    for block in model.blocks:
        if isinstance(block.mixer, DeepSeekSparseAttention):
            # topk can break cutoff ties differently as the score shape changes.
            # Check cache plumbing where all visible tokens fit the budget.
            prefix = min(prefix, block.mixer.top_k - 3)
    probe = tokens[:, :prefix + 3]
    logits, _ = model(probe)
    state = [None] * len(model.blocks)
    if logits.dtype == torch.float32:
        tolerances = dict(atol=5e-5, rtol=2e-4)
    else:
        tolerances = dict(atol=0.03, rtol=0.03)
    torch.testing.assert_close(
        inference_step(model, probe[:, :prefix], state),
        logits[:, prefix - 1:prefix], **tolerances,
    )
    for t in range(prefix, prefix + 3):
        torch.testing.assert_close(
            inference_step(model, probe[:, t:t + 1], state),
            logits[:, t:t + 1], **tolerances,
        )


def measure(model, tokens, length, args, device):
    prompt = tokens[:, :length]
    # Pre-slice token views so decode timing measures the model, not input preparation.
    decode = tuple(tokens[:, t:t + 1] for t in range(length, length + args.decode_steps))
    prefills, decodes = [], []
    for trial in range(args.warmup + args.repeats):
        state = [None] * len(model.blocks)
        synchronize(device)
        start = perf_counter()
        inference_step(model, prompt, state)
        synchronize(device)
        prefill_s = perf_counter() - start
        if trial == 0:
            logical, backing = cache_bytes(state)

        synchronize(device)
        start = perf_counter()
        for token in decode:
            inference_step(model, token, state)
        synchronize(device)
        decode_s = perf_counter() - start
        if trial >= args.warmup:
            prefills.append(prefill_s)
            decodes.append(decode_s)

    return {
        "variant": model.variant,
        "context_tokens": length,
        "prefill_ms": 1000 * median(prefills),
        "decode_ms_per_step": 1000 * median(decodes) / args.decode_steps,
        "decode_tokens_per_s": args.batch_size * args.decode_steps / median(decodes),
        "cache_logical_bytes": logical,
        "cache_storage_bytes": backing,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS) + ["all"],
                        default=["mha", "gqa", "mla", "swa_local", "dsa", "hybrid_kda_conv"])
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 512, 1024])
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N")
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1, help="PyTorch intra-op CPU threads")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="write raw results and settings to a JSON file")
    args = parser.parse_args()
    if min(*args.lengths, args.batch_size, args.decode_steps, args.repeats, args.threads) < 1:
        parser.error("lengths, batch size, decode steps, repeats and threads must all be positive")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    if "all" in args.variants and args.variants != ["all"]:
        parser.error("use --variants all on its own")
    return args


@torch.inference_mode()
def main():
    args = parse_args()
    device = resolve_device(args.device)
    dtype = getattr(torch, args.dtype)
    torch.set_num_threads(args.threads)
    variants = args.variants if args.variants != ["all"] else [
        variant for variant in VARIANTS if variant not in ABLATIONS
    ]
    max_seq_len = max(args.lengths) + max(3, args.decode_steps)
    cfg = ModelConfig(vocab_size=256, window=64, top_k=64, max_seq_len=max_seq_len)
    rng = torch.Generator(device="cpu").manual_seed(args.seed)
    tokens = torch.randint(cfg.vocab_size, (args.batch_size, max_seq_len), generator=rng).to(device)
    hardware = (torch.cuda.get_device_name(device) if device.type == "cuda"
                else platform.processor() or platform.machine())
    settings = {
        "torch_version": torch.__version__, "device": str(device), "hardware": hardware,
        "platform": platform.platform(), "dtype": args.dtype, "model": asdict(cfg),
        "batch_size": args.batch_size, "decode_steps": args.decode_steps,
        "warmup": args.warmup, "repeats": args.repeats, "threads": args.threads, "seed": args.seed,
    }
    print(f"{hardware} ({device}) | PyTorch {torch.__version__} | {args.dtype} | "
          f"batch {args.batch_size} | median of {args.repeats} trials")
    print(f"{'variant':<20} {'context':>8} {'prefill ms':>11} {'decode ms':>11} "
          f"{'tokens/s':>10} {'cache KiB':>10} {'backing KiB':>12}", flush=True)
    rows = []
    for variant in variants:
        torch.manual_seed(args.seed)
        model = TinyLM(variant, cfg).to(device=device, dtype=dtype).eval()
        try:
            verify(model, tokens, max(args.lengths))
        except AssertionError as exc:
            raise RuntimeError(f"Cached decoding failed its logits check for {variant}") from exc
        for length in args.lengths:
            row = measure(model, tokens, length, args, device)
            rows.append(row)
            print(f"{variant:<20} {length:>8} {row['prefill_ms']:>11.3f} "
                  f"{row['decode_ms_per_step']:>11.3f} {row['decode_tokens_per_s']:>10.1f} "
                  f"{row['cache_logical_bytes'] / 1024:>10.1f} "
                  f"{row['cache_storage_bytes'] / 1024:>12.1f}", flush=True)
        del model
    if args.json:
        args.json.write_text(json.dumps({"settings": settings, "results": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
