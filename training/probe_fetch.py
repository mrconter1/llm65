"""Where does the dereference go wrong - the offset, or the page?

    python -m training.probe_fetch runs/gptG-scratch/model.pt --addr-tokens --compact

Memory bytes are labelled with their offset but not their page, so the bytes
at $0037, $0137 and $0637 all carry the same label. If that ambiguity is what
caps the fetch, the model should often produce the byte at the *right offset
in the wrong page*. This reads the emitted trace and says which.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import torch

from isa import CANONICAL

from . import gendata, gpt
from .gendata import place, random_machine


def main() -> int:
    parser = argparse.ArgumentParser(prog="training.probe_fetch")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--addr-tokens", action="store_true")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()

    if args.compact:
        gendata.use_compact_machine()
    gpt.configure(pages=3 if args.compact else 5,
                  addr_tokens=args.addr_tokens, scratch=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = gpt.GPT(args.layers, args.d_model, 8).to(device).eval()
    model.load_state_dict({k.replace("_orig_mod.", ""): v
                           for k, v in blob["model"].items()})
    print(f"checkpoint step {blob.get('step')}, "
          f"eval exact {blob.get('exact', 0):.4f}\n")

    # only instructions that actually read a byte
    reading = [b for b, (mn, md) in CANONICAL.table.items()
               if md.notation in ("zp", "zp,X", "abs", "abs,X", "abs,Y",
                                  "(zp),Y")]
    rng = random.Random(21)
    rows = []
    while len(rows) < args.count:
        machine = random_machine(rng)
        place(machine, rng.choice(reading), rng)
        before = machine.copy()
        try:
            machine.step()
        except Exception:
            continue
        state = gpt.flat_state(before)
        state += [gpt.PAD] * (gpt.SEQ_LEN - len(state))
        rows.append((before, gpt.flat_scratch(before), state))

    predicted = []
    for start in range(0, len(rows), 32):
        chunk = torch.tensor([r[2] for r in rows[start:start + 32]],
                             dtype=torch.long).to(device)
        with torch.no_grad(), torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            predicted += model.generate(chunk).cpu().tolist()

    tally = Counter()
    for (before, truth, _), out in zip(rows, predicted):
        want_hi, want_lo, want_val = truth[8], truth[9], truth[10]
        got_hi, got_lo, got_val = out[8], out[9], out[10]
        address_right = (got_hi, got_lo) == (want_hi, want_lo)
        if got_val == want_val:
            tally["fetched correctly"] += 1
            continue
        if not address_right:
            tally["resolved the wrong address"] += 1
            continue
        # address right, byte wrong: did it read the right offset elsewhere?
        elsewhere = [page for page in gpt.pages_of(before)[:gpt.N_PAGES]
                     if page >= 0 and page != want_hi
                     and before.mem.read((page << 8) | want_lo) == got_val]
        if elsewhere:
            tally[f"right offset, WRONG page {elsewhere}"] += 1
        else:
            tally["address right, byte unexplained"] += 1

    total = sum(tally.values())
    print(f"{'outcome':44}{'share':>8}")
    for label, count in tally.most_common():
        print(f"{label:44}{count/total:8.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
