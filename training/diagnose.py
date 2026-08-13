"""Per-opcode accuracy for a trained checkpoint.

    python -m training.diagnose checkpoints/tier0.pt

The per-head eval aliases every instruction together; this is the same
diagnostic we use on the frontier models - which instructions actually fail -
so the specialist and Claude are debugged with the same table.
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from isa import CANONICAL

from .encode import encode_delta, encode_state
from .gendata import place, random_machine, writes_of, pages_seen
from .model import Config, Executor


def examples_for(opcode: int, count: int, rng: random.Random):
    batch = []
    while len(batch) < count:
        machine = random_machine(rng)
        place(machine, opcode, rng)
        before = machine.copy()
        try:
            machine.step()
            labels = encode_delta(before, machine)
        except Exception:
            continue
        tokens, pages, offsets, kinds = encode_state(before)
        if any(addr >> 8 not in pages_seen(pages, kinds)
               for addr, _ in writes_of(before, machine)):
            continue
        batch.append((tokens, pages, offsets, kinds, labels))
    return [np.stack(part) for part in zip(*batch)]


def main() -> int:
    parser = argparse.ArgumentParser(prog="training.diagnose")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--per-opcode", type=int, default=64)
    parser.add_argument("--save", type=Path, default=None,
                        help="write the table as JSON for the dashboard")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(args.device or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    blob = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = Executor(Config(**blob["config"])).to(device).eval()
    # torch.compile wraps the model, prefixing state-dict keys with _orig_mod.
    state = {k.replace("_orig_mod.", ""): v for k, v in blob["model"].items()}
    model.load_state_dict(state)
    print(f"checkpoint from step {blob.get('step')}, "
          f"eval exact {blob.get('exact'):.4f}\n")

    rng = random.Random(99)
    rows = []
    by_mnemonic = defaultdict(list)
    for opcode in sorted(CANONICAL.table):
        if opcode == 0x00:
            continue
        mnemonic, mode = CANONICAL.table[opcode]
        arrays = examples_for(opcode, args.per_opcode, rng)
        tensors = [torch.from_numpy(a.astype(np.int64)).to(device)
                   for a in arrays]
        with torch.no_grad(), torch.autocast(
                "cuda", dtype=torch.bfloat16,
                enabled=(device.type == "cuda")):
            predictions = model.predict(*tensors[:4])
        exact = (predictions == tensors[4]).all(dim=1).float().mean().item()
        label = f"{mnemonic} {mode.notation}".strip()
        rows.append((label, exact))
        by_mnemonic[mnemonic].append(exact)

    print(f"{'instruction':16} exact")
    for label, exact in sorted(rows, key=lambda r: r[1]):
        print(f"{label:16} {exact:5.2f}")

    if args.save:
        import json
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(
            [{"instruction": label, "exact": exact} for label, exact in rows],
            indent=1), encoding="utf-8")
        print(f"\nwrote {args.save}")

    print("\nbest/worst mnemonics (mean over modes):")
    means = sorted((sum(v) / len(v), k) for k, v in by_mnemonic.items())
    for value, key in means[:6]:
        print(f"  {key:6} {value:.2f}")
    print("  ...")
    for value, key in means[-6:]:
        print(f"  {key:6} {value:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
