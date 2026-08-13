"""Where does the difficulty live: arithmetic, addressing, or both?

    python -m training.probe_groups runs/gptD-40M/model.pt --layers 12 --d-model 512

The per-head eval says "the accumulator is wrong 17% of the time" but not why.
This groups instructions by what they demand - compute with the operand inline,
compute behind an address, addressing with no compute - so the two candidate
difficulties can be told apart. If ALU-immediate is as bad as ALU-absolute the
problem is arithmetic; if only the addressed forms fail it is operand search.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch

from isa import CANONICAL

from . import gpt
from . import gendata
from .gendata import place, random_machine


def probe(model, opcodes, count, device):
    rng = random.Random(7)
    states, targets = [], []
    while len(states) < count:
        machine = random_machine(rng)
        place(machine, rng.choice(opcodes), rng)
        before = machine.copy()
        try:
            machine.step()
        except Exception:
            continue
        # generate() fills the output slots itself, so pad the state out to
        # the full window it expects
        state = gpt.flat_state(before)
        state = state + [gpt.PAD] * (gpt.SEQ_LEN - len(state))
        states.append(state)
        targets.append(gpt.flat_target(before, machine))
    tokens = torch.tensor(states, dtype=torch.long).to(device)
    labels = torch.tensor(targets, dtype=torch.long).to(device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                         enabled=(device.type == "cuda")):
        predicted = model.generate(tokens)
    hits = predicted == labels
    return hits.all(1).float().mean().item(), hits[:, 2].float().mean().item()


def ops(match):
    return [byte for byte, (mnemonic, mode) in CANONICAL.table.items()
            if match(mnemonic, mode.notation)]


GROUPS = [
    # ALU with the operand inline: arithmetic, no operand search
    ("ADC/SBC imm   (ALU, operand inline)",
     lambda m, n: m in ("ADC", "SBC") and n == "imm"),
    ("AND/ORA/EOR imm (logic, inline)",
     lambda m, n: m in ("AND", "ORA", "EOR") and n == "imm"),
    # the same ALU work, but the operand must be found first
    ("ADC/SBC zp    (ALU + 1-byte address)",
     lambda m, n: m in ("ADC", "SBC") and n == "zp"),
    ("ADC/SBC abs   (ALU + 2-byte address)",
     lambda m, n: m in ("ADC", "SBC") and n == "abs"),
    # no ALU at all, only operand search
    ("LDA imm       (no compute, no search)",
     lambda m, n: m == "LDA" and n == "imm"),
    ("LDA zp        (search, 1-byte address)",
     lambda m, n: m == "LDA" and n == "zp"),
    ("LDA abs       (search, 2-byte address)",
     lambda m, n: m == "LDA" and n == "abs"),
    ("LDA abs,X     (search + index add)",
     lambda m, n: m == "LDA" and n in ("abs,X", "abs,Y")),
    ("LDA (zp),Y    (search through a pointer)",
     lambda m, n: m == "LDA" and n == "(zp),Y"),
    # arithmetic on registers, nothing to find
    ("INX/DEX/INY/DEY (+/-1 on X or Y)",
     lambda m, n: m in ("INX", "INY", "DEX", "DEY")),
    ("shifts on A   (ALU, no operand)",
     lambda m, n: m in ("ASL", "LSR", "ROL", "ROR") and n == "A"),
    ("branches      (PC arithmetic)",
     lambda m, n: n == "rel"),
]


def main() -> int:
    parser = argparse.ArgumentParser(prog="training.probe_groups")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--count", type=int, default=192)
    parser.add_argument("--device", default=None)
    parser.add_argument("--addr-tokens", action="store_true")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()

    # the probe must build states the same way the run was trained
    if args.compact:
        gendata.use_compact_machine()
    gpt.configure(pages=3 if args.compact else 5,
                  addr_tokens=args.addr_tokens)

    device = torch.device(args.device or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    blob = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = gpt.GPT(args.layers, args.d_model, args.heads).to(device).eval()
    model.load_state_dict({key.replace("_orig_mod.", ""): value
                           for key, value in blob["model"].items()})
    print(f"checkpoint step {blob.get('step')}, "
          f"eval exact {blob.get('exact', 0):.4f}\n")

    print(f"{'group':40}{'exact':>7}{'a':>6}")
    for label, match in GROUPS:
        opcodes = ops(match)
        if not opcodes:
            print(f"{label:40}{'-':>7}{'-':>6}")
            continue
        exact, accumulator = probe(model, opcodes, args.count, device)
        print(f"{label:40}{exact:7.2f}{accumulator:6.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
