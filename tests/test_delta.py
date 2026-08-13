"""The delta contract, checked against the machine.

apply_delta(delta_between(before, after)) must reproduce `after` exactly -
registers, flags, memory AND the output stream. The stream is the subtle
part: a write to the output port appends even when the byte's value is
unchanged, which is invisible to a changed-bytes-only delta. delta_between
always lists the port write and diff() compares streams, so the round trip
is faithful and the rule is gradeable; this test is what keeps it that way.

Self-contained: no py65, no API.

    python tests/test_delta.py
"""

from __future__ import annotations

import random

from emulator import Machine, Memory
from isa import CANONICAL
from runner.schema import apply_delta, delta_between, diff

TRIALS = 3000
SEED = 0xDE17A

CODE = 0x0600


def random_machine(rng: random.Random) -> Machine:
    data = {addr: rng.randrange(256) for addr in range(0x0000, 0x0200)}
    data.update({addr: rng.randrange(256)
                 for addr in range(0x1000, 0x1200)})
    m = Machine(Memory(data), pc=CODE,
                a=rng.randrange(256), x=rng.randrange(256),
                y=rng.randrange(256), sp=rng.randrange(256),
                n=rng.randrange(2), z=rng.randrange(2),
                c=rng.randrange(2), v=rng.randrange(2))
    return m


def test_round_trip() -> list[str]:
    """Fuzzed steps: the delta must reproduce the stepped machine exactly."""
    rng = random.Random(SEED)
    opcodes = [byte for byte in sorted(CANONICAL.table) if byte != 0x00]
    failures = []

    for trial in range(TRIALS):
        m = random_machine(rng)
        m.mem.write(CODE, rng.choice(opcodes))
        m.mem.write(CODE + 1, rng.randrange(256))
        m.mem.write(CODE + 2, rng.randrange(256))

        after = m.copy()
        after.step()
        claimed = apply_delta(m, delta_between(m, after))

        problems = diff(claimed, after)
        if problems:
            mnemonic, mode = CANONICAL.table[m.mem.read(CODE)]
            failures.append(f"{mnemonic} {mode.notation or 'impl'} "
                            f"trial {trial}: {'; '.join(problems[:3])}")
    return failures


def test_output_port() -> list[str]:
    """Storing the same byte to 0xF001 twice must replay as two appends."""
    m = Machine(Memory.from_json({"0x0600": "A9 41 8D 01 F0 8D 01 F0 00"}))
    replayed = m.copy()
    m.run()

    for _ in range(4):
        after = replayed.copy()
        after.step()
        replayed = apply_delta(replayed, delta_between(replayed, after))

    if m.mem.text_output() != "AA":
        return [f"emulator printed {m.mem.text_output()!r}, expected 'AA'"]
    if replayed.mem.text_output() != "AA":
        return [f"delta replay printed {replayed.mem.text_output()!r}, "
                f"the port write was lost"]
    return []


def main() -> int:
    failures = test_round_trip() + test_output_port()
    if failures:
        print(f"{len(failures)} failure(s):")
        for line in failures[:10]:
            print("  ", line)
        return 1
    print(f"delta contract exact on {TRIALS} fuzzed steps "
          f"+ the duplicate-output edge")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
