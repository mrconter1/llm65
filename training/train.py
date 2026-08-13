"""Train the executor.

    python -m training.train --tier 0 --steps 20000
    python -m training.train --tier 0 --overfit 64     # sanity: memorise 64

Data is generated in worker processes from the reference emulator, so there
is no dataset and no epochs - every batch is fresh. The eval that matters is
not loss but **exact match**: the fraction of steps where all 17 fields are
simultaneously right, which is the same bar the frontier models are held to.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset

from . import runs
from .encode import HEADS
from .gendata import batch
from .model import Config, Executor


class Stream(IterableDataset):
    """Endless batches; each worker fuzzes with its own seed."""

    def __init__(self, batch_size: int, seed: int = 0):
        self.batch_size = batch_size
        self.seed = seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed + (info.id if info else 0) * 9973)
        while True:
            tokens, pages, offsets, kinds, labels = batch(self.batch_size, rng)
            yield (torch.from_numpy(tokens.astype(np.int64)),
                   torch.from_numpy(pages.astype(np.int64)),
                   torch.from_numpy(offsets.astype(np.int64)),
                   torch.from_numpy(kinds.astype(np.int64)),
                   torch.from_numpy(labels.astype(np.int64)))


def to_device(chunk, device):
    return [part.to(device, non_blocking=True) for part in chunk]


def evaluate(model, device, rng_seed: int = 1234, batches: int = 8,
             batch_size: int = 64):
    """Held-out exact match, plus the per-head breakdown."""
    model.eval()
    rng = random.Random(rng_seed)
    exact, head_hits, seen = 0.0, None, 0
    with torch.no_grad():
        for _ in range(batches):
            chunk = batch(batch_size, rng)
            tensors = [torch.from_numpy(a.astype(np.int64)).to(device)
                       for a in chunk]
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=(device.type == "cuda")):
                logits = model(*tensors[:4])
                _, accuracy, per_head = model.loss(logits, tensors[4])
            exact += accuracy.item()
            head_hits = per_head if head_hits is None else head_hits + per_head
            seen += 1
    model.train()
    return exact / seen, (head_hits / seen).tolist()


def main() -> int:
    parser = argparse.ArgumentParser(prog="training.train")
    parser.add_argument("--tier", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--overfit", type=int, default=0,
                        help="train on N fixed examples - pipeline sanity check")
    parser.add_argument("--no-tie", action="store_true",
                        help="ablation: untie address and value embeddings")
    parser.add_argument("--no-bits", action="store_true",
                        help="ablation: drop bit-decomposition features")
    parser.add_argument("--compile", action="store_true",
                        help="torch.compile the model (max-autotune)")
    parser.add_argument("--name", default=None,
                        help="run name; creates runs/<name>/ with manifest, "
                             "metrics and weights")
    parser.add_argument("--notes", default="",
                        help="free text recorded in the run manifest")
    parser.add_argument("--out", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(args.device or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    config = Config.tier(args.tier)
    config.tie_addresses = not args.no_tie
    config.bit_features = not args.no_bits
    model = Executor(config).to(device)
    print(f"tier {args.tier}: {model.parameter_count()/1e6:.2f}M params "
          f"on {device}, tied={config.tie_addresses}, "
          f"bits={config.bit_features}", flush=True)
    if args.compile:
        model = torch.compile(model, mode="max-autotune-no-cudagraphs")
        print("torch.compile: max-autotune-no-cudagraphs", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=0.01, betas=(0.9, 0.95))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, (step + 1) / args.warmup) *
        (0.5 * (1 + np.cos(np.pi * min(1.0, step / args.steps)))))

    if args.overfit:
        fixed = batch(args.overfit, random.Random(0))
        fixed = [torch.from_numpy(a.astype(np.int64)).to(device) for a in fixed]
        loader = iter(lambda: fixed, None)
    else:
        stream = Stream(args.batch_size)
        loader = iter(DataLoader(stream, batch_size=None,
                                 num_workers=args.workers,
                                 pin_memory=(device.type == "cuda"),
                                 persistent_workers=args.workers > 0))

    if args.name:
        args.out = runs.start(args.name, config, args, model.parameter_count())
    args.out.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out / "metrics.jsonl"
    metrics = metrics_path.open("a", encoding="utf-8")
    best = 0.0
    started = time.perf_counter()

    for step in range(args.steps):
        chunk = next(loader)
        if not args.overfit:
            chunk = to_device(chunk, device)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=(device.type == "cuda")):
            logits = model(*chunk[:4])
            loss, accuracy, _ = model.loss(logits, chunk[4])

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()

        if step % 50 == 0:
            elapsed = time.perf_counter() - started
            print(f"step {step:6d}  loss {loss.item():7.3f}  "
                  f"train_exact {accuracy.item():.3f}  "
                  f"{(step + 1) * args.batch_size / elapsed:7.0f} ex/s",
                  flush=True)

        if step and step % args.eval_every == 0 and not args.overfit:
            exact, per_head = evaluate(model, device)
            worst = sorted(zip((name for name, _ in HEADS), per_head),
                           key=lambda pair: pair[1])[:3]
            print(f"  eval exact_match {exact:.4f}  worst heads: " +
                  ", ".join(f"{n}={v:.3f}" for n, v in worst), flush=True)
            metrics.write(json.dumps({"step": step, "exact": exact,
                                      "per_head": per_head}) + "\n")
            metrics.flush()
            if exact > best:
                best = exact
                torch.save({"config": config.__dict__,
                            "model": model.state_dict(),
                            "step": step, "exact": exact},
                           args.out / ("model.pt" if args.name
                                       else f"tier{args.tier}.pt"))
            if args.name:
                manifest = runs.read_manifest(args.out)
                manifest.update({"best_exact": best, "steps_done": step})
                runs.write_manifest(args.out, manifest)

    if args.overfit:
        exact = accuracy.item()
        print(f"\noverfit {args.overfit} examples -> train exact match "
              f"{exact:.3f} ({'PASS' if exact > 0.99 else 'FAIL'})")
    else:
        if args.name:
            elapsed = time.perf_counter() - started
            runs.finish(args.out, best, args.steps,
                        args.steps * args.batch_size / elapsed)
        else:
            torch.save({"config": config.__dict__, "model": model.state_dict(),
                        "step": args.steps, "exact": best},
                       args.out / f"tier{args.tier}-final.pt")
        print(f"\nbest held-out exact match: {best:.4f}")
    metrics.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
