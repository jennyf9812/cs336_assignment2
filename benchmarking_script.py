#!/usr/bin/env python
import argparse
import math
import timeit

import torch

import cs336_basics  # just to ensure the package is built
from cs336_basics import model as basics_model  # adjust if your module path is different
from cs336_basics.data import get_batch

# Predefined model configs from Table 1 in the assignment.
MODEL_SIZES = {
    "small":  dict(d_model=768,  d_ff=3072, num_layers=12, num_heads=12),
    "medium": dict(d_model=1024, d_ff=4096, num_layers=24, num_heads=16),
    "large":  dict(d_model=1280, d_ff=5120, num_layers=36, num_heads=20),
    "xl":     dict(d_model=1600, d_ff=6400, num_layers=48, num_heads=25),
    "2.7b":   dict(d_model=2560, d_ff=10240, num_layers=32, num_heads=32),
}


def build_model(args, device):
    cfg = MODEL_SIZES.get(args.model_size.lower(), None)
    if cfg is None:
        cfg = dict(
            d_model=args.d_model,
            d_ff=args.d_ff,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
        )

    vocab_size = args.vocab_size
    max_seq_len = args.context_length

    # TODO: adjust this to match your assignment 1 model constructor.
    # Below is a common pattern; replace with your actual config class / constructor.
    transformer = basics_model.BasicsTransformerLM(
        vocab_size=vocab_size,
        d_model=cfg["d_model"],
        d_ff=cfg["d_ff"],
        n_layers=cfg["num_layers"],
        n_heads=cfg["num_heads"],
        max_seq_len=max_seq_len,
    )

    transformer.to(device=device)
    transformer.train()  # we want dropout etc. enabled when benchmarking training
    return transformer


def make_batch(args, device):
    """
    Create a random batch of token ids (and random targets for loss).
    """
    B = args.batch_size
    T = args.context_length
    V = args.vocab_size

    x = torch.randint(0, V, (B, T), device=device, dtype=torch.long)
    y = torch.randint(0, V, (B, T), device=device, dtype=torch.long)
    return x, y


def run_step(model, batch, mode, loss_fn):
    """
    Run either a forward-only step or a forward+backward step.

    mode: "forward" or "train"
    """
    x, y = batch

    if mode == "forward":
        with torch.no_grad():
            _ = model(x)
        return

    # training step: forward + loss + backward (no optimizer step here)
    logits = model(x)  # expected shape: (B, T, V) or (B*T, V) depending on your model

    # Handle common shape varieties
    if logits.dim() == 3:
        B, T, V = logits.shape
        logits_flat = logits.view(B * T, V)
        targets_flat = y.view(B * T)
    elif logits.dim() == 2:
        logits_flat = logits
        targets_flat = y.view(-1)
    else:
        raise ValueError(f"Unexpected logits shape: {logits.shape}")

    loss = loss_fn(logits_flat, targets_flat)
    loss.backward()


def benchmark(args):
    torch.manual_seed(0)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmarking script.")

    device = torch.device("cuda")

    model = build_model(args, device)
    batch = get_batch(
        dataset=torch.arange(args.vocab_size, dtype=torch.int64).numpy(),
        batch_size=args.batch_size,
        context_length=args.context_length,
        device=str(device),
    )

    if args.mode == "forward":
        # CrossEntropy won't be used, but we can still create it once
        loss_fn = torch.nn.CrossEntropyLoss()
    else:
        loss_fn = torch.nn.CrossEntropyLoss()

    # Warm-up steps
    for _ in range(args.warmup_steps):
        model.zero_grad(set_to_none=True)
        run_step(model, batch, args.mode, loss_fn)
        torch.cuda.synchronize()

    # Measurement
    times = []
    for _ in range(args.measure_steps):
        model.zero_grad(set_to_none=True)

        torch.cuda.synchronize()
        start = timeit.default_timer()

        run_step(model, batch, args.mode, loss_fn)

        torch.cuda.synchronize()
        end = timeit.default_timer()

        times.append(end - start)

    avg = sum(times) / len(times)
    var = sum((t - avg) ** 2 for t in times) / len(times)
    std = math.sqrt(var)

    print("=== Benchmark results ===")
    print(f"Mode: {args.mode}")
    print(f"Model size: {args.model_size}")
    print(f"Batch size: {args.batch_size}, Context length: {args.context_length}")
    print(f"Warmup steps: {args.warmup_steps}, Measured steps: {args.measure_steps}")
    print(f"Average step time: {avg * 1000:.3f} ms")
    print(f"Std dev: {std * 1000:.3f} ms")
    print(f"All measurements (s): {times}")


def parse_args():
    p = argparse.ArgumentParser(
        description="End-to-end benchmarking of cs336 basics Transformer forward/backward passes."
    )
    # High-level model choice
    p.add_argument(
        "--model-size",
        type=str,
        default="small",
        choices=["small", "medium", "large", "xl", "2.7b", "custom"],
        help="Predefined model size from the assignment table, or 'custom'.",
    )
    # Custom hyperparams (only used if model_size == custom)
    p.add_argument("--d-model", type=int, default=768)
    p.add_argument("--d-ff", type=int, default=3072)
    p.add_argument("--num-layers", type=int, default=12)
    p.add_argument("--num-heads", type=int, default=12)

    # Data / training config
    p.add_argument("--vocab-size", type=int, default=10_000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--context-length", type=int, default=1024)

    # Benchmark config
    p.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["forward", "train"],
        help="'forward' = forward only; 'train' = forward + backward.",
    )
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--measure-steps", type=int, default=10)

    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    benchmark(args)