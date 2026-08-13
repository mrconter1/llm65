"""The spec's flag annotations, checked against the machine.

The `flags` string on each Op is prose the model reads; the functions set
the flags themselves. The py65 differential verifies the *machine*, but a
wrong annotation would mislead the model while every other test stays green.
This closes that one hand-maintained agreement, in both directions:

  soundness: no opcode ever changes a flag its annotation does not declare
  liveness:  every declared flag is seen to change at least once under fuzz,
             so the annotation carries no dead weight

Self-contained: no py65, no API.

    python tests/test_flags_doc.py
"""

from __future__ import annotations

import random

from emulator import Machine, Memory
from isa import CANONICAL, OPS

TRIALS = 300
SEED = 0xF1A65

CODE = 0x0600


def declared_flags(mnemonic: str) -> set[str]:
    text = OPS[mnemonic].flags
    if text == "-":
        return set()
    return {flag.strip().lower() for flag in text.split(",")}


def fuzz_step(rng: random.Random, opcode: int) -> tuple[set[str], set[str]]:
    """One random step. Returns (changed flags, declared flags)."""
    memory = {addr: rng.randrange(256) for addr in range(0x0000, 0x0200)}
    memory.update({addr: rng.randrange(256)
                   for addr in range(0x1000, 0x1200)})
    memory[CODE] = opcode
    memory[CODE + 1] = rng.randrange(256)
    memory[CODE + 2] = rng.randrange(256)

    m = Machine(Memory(memory), pc=CODE,
                a=rng.randrange(256), x=rng.randrange(256),
                y=rng.randrange(256), sp=rng.randrange(256),
                n=rng.randrange(2), z=rng.randrange(2),
                c=rng.randrange(2), v=rng.randrange(2))
    before = (m.n, m.z, m.c, m.v)
    m.step()
    after = (m.n, m.z, m.c, m.v)
    return {name for name, b, a in zip("nzcv", before, after) if b != a}


def main() -> int:
    rng = random.Random(SEED)
    failures = []

    for opcode in sorted(CANONICAL.table):
        mnemonic, mode = CANONICAL.table[opcode]
        declared = declared_flags(mnemonic)
        observed: set[str] = set()

        for _ in range(TRIALS):
            changed = fuzz_step(rng, opcode)
            extra = changed - declared
            if extra:
                failures.append(
                    f"{mnemonic} {mode.notation or 'impl'} ({opcode:#04x}): "
                    f"changed undeclared flag(s) {sorted(extra)}")
                break
            observed |= changed
        else:
            missing = declared - observed
            if missing:
                failures.append(
                    f"{mnemonic} {mode.notation or 'impl'} ({opcode:#04x}): "
                    f"declared {sorted(missing)} never changed "
                    f"in {TRIALS} trials")

    total = len(CANONICAL.table)
    if failures:
        print(f"{len(failures)} annotation failure(s):")
        for line in failures:
            print("  ", line)
        return 1
    print(f"flag annotations agree with the machine: "
          f"{total} opcodes x {TRIALS} trials")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
