"""What does the model actually answer for a zero-page load?

    python -m training.probe_zp runs/gptD-40M/model.pt

LDA zp is the simplest possible memory read - one operand byte, and page zero
is always in the window - yet it is the group the model fails hardest. This
prints the address it should have read, the true byte, the byte it produced,
and where in the state that byte really lives, which separates "cannot find
the page" from "off by one" from "ignored memory entirely".
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import torch

from isa import CANONICAL

from . import gpt
from .gendata import place, random_machine


def main() -> int:
    parser = argparse.ArgumentParser(prog="training.probe_zp")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = gpt.GPT(args.layers, args.d_model, 8).to(device).eval()
    model.load_state_dict({k.replace("_orig_mod.", ""): v
                           for k, v in blob["model"].items()})

    opcode = [b for b, (mn, md) in CANONICAL.table.items()
              if mn == "LDA" and md.notation == "zp"][0]

    rng = random.Random(11)
    rows = []
    while len(rows) < args.count:
        machine = random_machine(rng)
        place(machine, opcode, rng)
        before = machine.copy()
        machine.step()
        state = gpt.flat_state(before)
        state += [gpt.PAD] * (gpt.SEQ_LEN - len(state))
        rows.append((before, machine, state))

    predictions = []
    for start in range(0, len(rows), 32):
        chunk = torch.tensor([r[2] for r in rows[start:start + 32]],
                             dtype=torch.long).to(device)
        with torch.no_grad(), torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            predictions += model.generate(chunk).cpu().tolist()

    print(f"{'zp_addr':>8}{'true_a':>8}{'pred_a':>8}   source of the predicted byte")
    tally = Counter()
    for (before, after, _), predicted in zip(rows, predictions):
        address = before.mem.read(before.pc + 1)
        true_a, pred_a = after.a, predicted[2]
        sources = []
        if pred_a == true_a:
            sources.append("correct")
            tally["correct"] += 1
        else:
            for delta in (-2, -1, 1, 2):
                if before.mem.read((address + delta) & 0xFF) == pred_a:
                    sources.append(f"zp[addr{delta:+d}]")
                    tally["off-by-one"] += 1
                    break
            if pred_a == before.a:
                sources.append("old A, unchanged")
                tally["copied old A"] += 1
            if pred_a == before.mem.read(before.pc + 2):
                sources.append("next code byte")
                tally["read the code"] += 1
            if not sources:
                tally["unexplained"] += 1
        if len(tally) and len(sources):
            pass
        if before.pc + 1 and len(predictions) and True:
            pass
        print(f"{address:8d}{true_a:8d}{pred_a:8d}   "
              f"{', '.join(sources) or '(no simple source)'}")

    print("\nsummary:", dict(tally))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
