"""Differential test: our reference machine against py65.

py65 is a mature, independently written 6502 emulator. Agreeing with it on the
canonical encoding is what makes `emulator/` trustworthy enough to grade a
model on ISA variants py65 has never seen.

Two layers:

  1. Per-opcode fuzzing. Every opcode in the table, executed from many random
     CPU states and random memory, one step at a time. This is where flag
     bugs, wrapping bugs and overflow bugs surface.
  2. Whole programs run in lockstep, which additionally covers control flow.

Known deviations, deliberate and documented in the spec, are skipped here:
BRK halts for us and vectors for py65, and we have no decimal mode.

    python tests/test_vs_py65.py
"""

from __future__ import annotations

import random

try:
    from py65.devices.mpu6502 import MPU
except ImportError:
    raise SystemExit("py65 is not installed - pip install -e '.[dev]'")

from emulator import Machine, Memory
from isa import (ABS, ABSX, ABSY, ACC, CANONICAL, IMM, IMP, IND, INDX, INDY,
                 REL, ZP, ZPX)
from programs import all_programs

TRIALS_PER_OPCODE = 60
SEED = 0xC0FFEE

CODE = 0x0600          # where the instruction under test is placed
DATA = 0x1000          # absolute operands point here; +X/+Y stays under 0x1200

#: Addresses compared after each fuzz step: zero page, the stack, the
#: instruction itself, and everything a constrained operand can reach.
WATCHED_FUZZ = (list(range(0x0000, 0x0200))
                + list(range(CODE, CODE + 0x10))
                + list(range(DATA, DATA + 0x200)))

#: Programs roam further, so they get a wider net.
WATCHED_PROGRAM = (list(range(0x0000, 0x0800))
                   + list(range(0x1000, 0x1200))
                   + list(range(0x2000, 0x2010))
                   + [0xF001])

SKIP = {0x00}          # BRK: we halt, py65 vectors


def make_py65(memory: dict[int, int], state: dict) -> MPU:
    mpu = MPU()
    for addr, value in memory.items():
        mpu.memory[addr] = value
    mpu.pc, mpu.a, mpu.x, mpu.y, mpu.sp = (
        state["pc"], state["a"], state["x"], state["y"], state["sp"])
    p = MPU.UNUSED | MPU.BREAK          # DECIMAL and INTERRUPT stay clear
    if state["n"]:
        p |= MPU.NEGATIVE
    if state["v"]:
        p |= MPU.OVERFLOW
    if state["z"]:
        p |= MPU.ZERO
    if state["c"]:
        p |= MPU.CARRY
    mpu.p = p
    return mpu


def make_ours(memory: dict[int, int], state: dict) -> Machine:
    return Machine(Memory(memory), pc=state["pc"], a=state["a"], x=state["x"],
                   y=state["y"], sp=state["sp"], n=state["n"], z=state["z"],
                   c=state["c"], v=state["v"])


def diff(ours: Machine, mpu: MPU, watched=WATCHED_FUZZ) -> list[str]:
    """Every field where the two machines disagree."""
    out = []
    for name, mine, theirs in [
        ("pc", ours.pc, mpu.pc), ("a", ours.a, mpu.a), ("x", ours.x, mpu.x),
        ("y", ours.y, mpu.y), ("sp", ours.sp, mpu.sp),
        ("n", ours.n, 1 if mpu.p & MPU.NEGATIVE else 0),
        ("v", ours.v, 1 if mpu.p & MPU.OVERFLOW else 0),
        ("z", ours.z, 1 if mpu.p & MPU.ZERO else 0),
        ("c", ours.c, 1 if mpu.p & MPU.CARRY else 0),
    ]:
        if mine != theirs:
            out.append(f"{name}: ours={mine:#x} py65={theirs:#x}")
    for addr in watched:
        mine, theirs = ours.mem.read(addr), mpu.memory[addr]
        if mine != theirs:
            out.append(f"mem[{addr:#06x}]: ours={mine:#04x} py65={theirs:#04x}")
    return out


def random_state(rng: random.Random) -> dict:
    return {
        "pc": CODE,
        "a": rng.randrange(256), "x": rng.randrange(256),
        "y": rng.randrange(256), "sp": rng.randrange(256),
        "n": rng.randrange(2), "z": rng.randrange(2),
        "c": rng.randrange(2), "v": rng.randrange(2),
    }


def random_memory(rng: random.Random) -> dict[int, int]:
    """Random zero page, stack and data page, so operands find real values."""
    memory = {addr: rng.randrange(256) for addr in range(0x0000, 0x0200)}
    memory.update({addr: rng.randrange(256)
                   for addr in range(DATA, DATA + 0x200)})
    return memory


def place(memory: dict[int, int], opcode: int, mode, rng: random.Random,
          state: dict) -> None:
    """Write the instruction at CODE, with an operand that stays in range."""
    memory[CODE] = opcode

    if mode in (IMP, ACC):
        return

    if mode in (ABS, ABSX, ABSY, IND):
        # Land on the last byte of the page often, so abs,X page crossing and
        # the JMP (abs) high-byte bug both get hammered rather than sampled.
        offset = 0xFF if rng.random() < 0.4 else rng.randrange(0x100)
        target = DATA + offset
        memory[CODE + 1] = target & 0xFF
        memory[CODE + 2] = target >> 8
        return

    if mode is INDY:
        # Point the zero-page pointer into the data page. A zp of 0xFF makes
        # the high byte come from 0x0000, which is the wrap we want tested.
        zp = rng.randrange(0x100)
        memory[CODE + 1] = zp
        memory[zp] = rng.randrange(0x100)
        memory[(zp + 1) & 0xFF] = DATA >> 8
        return

    if mode is INDX:
        # The pointer cell is at (operand + X) AND 0xFF, so the operand is
        # picked to land it wherever the rng likes; the pointer itself goes
        # into the data page so writes stay on watched addresses.
        pointer = rng.randrange(0x100)
        memory[CODE + 1] = (pointer - state["x"]) & 0xFF
        memory[pointer] = rng.randrange(0x100)
        memory[(pointer + 1) & 0xFF] = DATA >> 8
        return

    # imm, zp, zp,X, zp,Y and rel all take one unconstrained byte
    memory[CODE + 1] = rng.randrange(256)


def test_every_opcode() -> list[str]:
    rng = random.Random(SEED)
    failures = []

    for opcode in sorted(CANONICAL.table):
        if opcode in SKIP:
            continue
        mnemonic, mode = CANONICAL.table[opcode]

        for trial in range(TRIALS_PER_OPCODE):
            memory = random_memory(rng)
            state = random_state(rng)
            place(memory, opcode, mode, rng, state)

            ours = make_ours(memory, state)
            mpu = make_py65(memory, state)
            ours.step()
            mpu.step()

            problems = diff(ours, mpu)
            if problems:
                failures.append(
                    f"{mnemonic} {mode.notation or 'impl'} "
                    f"({opcode:#04x}) trial {trial}: {'; '.join(problems[:4])}")
                break  # one report per opcode is enough

    return failures


COLD = {"pc": 0x0600, "a": 0, "x": 0, "y": 0, "sp": 0xFF,
        "n": 0, "z": 0, "c": 0, "v": 0}


def test_programs() -> list[str]:
    """Every program in programs/, run against py65 one instruction at a time."""
    failures = []

    for name, program in all_programs().items():
        memory = Memory.from_json(program["image"]).items()
        ours = make_ours(memory, dict(COLD))
        mpu = make_py65(memory, dict(COLD))

        for step in range(5000):
            if ours.mem.read(ours.pc) in SKIP:
                break            # stop before BRK, where we diverge on purpose
            ours.step()
            mpu.step()
            problems = diff(ours, mpu, WATCHED_PROGRAM)
            if problems:
                failures.append(f"{name} step {step}: {'; '.join(problems[:4])}")
                break
        else:
            failures.append(f"{name}: never reached BRK in 5000 steps")

    return failures




def main() -> int:
    opcode_count = len(CANONICAL.table) - len(SKIP)
    print(f"fuzzing {opcode_count} opcodes x {TRIALS_PER_OPCODE} trials "
          f"against py65 ...")
    failures = test_every_opcode()
    print(f"  {'FAIL' if failures else 'ok'}  per-opcode")

    programs = all_programs()
    print(f"running {len(programs)} programs in lockstep ...")
    program_failures = test_programs()
    print(f"  {'FAIL' if program_failures else 'ok'}  programs")

    failures += program_failures
    if failures:
        print(f"\n{len(failures)} failure(s):")
        for line in failures:
            print("  ", line)
        return 1

    print(f"\nall agree: {opcode_count * TRIALS_PER_OPCODE} single steps "
          f"+ {len(programs)} programs ({', '.join(programs)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
