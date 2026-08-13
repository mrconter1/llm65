"""Infinite training data, generated from the reference emulator.

There is no dataset file. The emulator is a perfect label oracle running at
hundreds of thousands of steps per second, so examples are fuzzed on demand:
no epochs, no disk, and memorising the training set is structurally
impossible.

The mixture matters more than the volume:

  fuzz         uniform opcode coverage from random states - the bulk
  trace        states sampled from real program runs, where stacks are
               coherent and pc sits inside code
  adversarial  the cases that actually break models: page crossings, zp,X
               wraps, borrow boundaries, and the salience trap that caught
               Opus (A's value already present in memory *near* the store
               target, so a content-similarity read says "already there")

Programs in `programs/` are held out entirely - they are the benchmark.
"""

from __future__ import annotations

import random

import numpy as np

from emulator import Machine, Memory
from isa import (ABS, ABSX, ABSY, ACC, CANONICAL, IMM, IMP, IND, INDX, INDY,
                 REL, ZP, ZPX, ZPY)

from .encode import (MAX_WRITES, N_HEADS, STATE_TOKENS, encode_delta,
                     encode_state, pages_of)

CODE_PAGE = 0x06
DATA_PAGE = 0x10

#: How often an absolute address is forced to the last byte of its page.
#: This covers the abs,X page-crossing case and the JMP (abs) bug, but at the
#: original 0.35 it also made one address ($10FF) so common that a model could
#: score 0.39 on LDA abs by memorising that single address and answering a
#: constant everywhere else - which is exactly what gptD did.
EDGE_BIAS = 0.10


def use_compact_machine() -> None:
    """Put the data where the model can always see it, and only the data.

    The full machine spreads data at $10xx, needing a five-page window that a
    read can still miss. Folding data into page zero leaves three pages (zero
    page, stack, code) that hold everything an instruction can reach.

    Code deliberately keeps its own page: fold it into page zero too and the
    instruction sits in randomly filled memory instead of an otherwise empty
    page, which makes *decoding* harder at the same moment addressing gets
    easier - two variables moving at once (measured: pc_lo 0.93 -> 0.57).
    """
    global DATA_PAGE
    DATA_PAGE = 0x00

#: BRK is excluded from fuzzing: it only halts, so it teaches nothing after
#: the first few hundred examples and would skew the opcode balance.
FUZZABLE = [byte for byte in sorted(CANONICAL.table) if byte != 0x00]


def random_machine(rng: random.Random) -> Machine:
    """A plausible machine: random registers, random zero page/stack/data.

    Byte fill goes through numpy: at ~1000 randrange() calls per machine it
    was 43% of all generation time, and the dataloader is what feeds the GPU.
    """
    noise = np.random.default_rng(rng.getrandbits(63))
    values = noise.integers(0, 256, size=0x400, dtype=np.uint8).tolist()
    data = {addr: values[i] for i, addr in enumerate(range(0x0000, 0x0200))}
    data.update({addr: values[0x200 + i] for i, addr
                 in enumerate(range(DATA_PAGE << 8, (DATA_PAGE << 8) + 0x200))})
    machine = Machine(Memory(data))
    machine.pc = (CODE_PAGE << 8) | rng.randrange(0x00, 0xF0)
    machine.a, machine.x = rng.randrange(256), rng.randrange(256)
    machine.y, machine.sp = rng.randrange(256), rng.randrange(256)
    machine.n, machine.z = rng.randrange(2), rng.randrange(2)
    machine.c, machine.v = rng.randrange(2), rng.randrange(2)
    return machine


def place(machine: Machine, opcode: int, rng: random.Random,
          adversarial: bool = False) -> None:
    """Write one instruction at pc, with operands that reach real data."""
    _, mode = CANONICAL.table[opcode]
    pc = machine.pc
    machine.mem.write(pc, opcode)

    if mode in (IMP, ACC):
        return

    if mode in (ABS, ABSX, ABSY, IND):
        # bias hard toward the last byte of a page: that is where abs,X
        # carries into the next page and where the JMP (abs) bug lives
        offset = (0xFF if (adversarial or rng.random() < EDGE_BIAS)
                  else rng.randrange(0x100))
        target = (DATA_PAGE << 8) | offset
        machine.mem.write(pc + 1, target & 0xFF)
        machine.mem.write(pc + 2, target >> 8)
        return

    if mode is INDY:
        zp = 0xFF if adversarial else rng.randrange(0x100)
        machine.mem.write(pc + 1, zp)
        machine.mem.write(zp, rng.randrange(0x100))
        machine.mem.write((zp + 1) & 0xFF, DATA_PAGE)
        return

    if mode is INDX:
        # the pointer cell is at (operand + X) AND 0xFF; pick the operand so
        # the cell lands wherever the rng likes, then aim it at the data page.
        # adversarial pins the cell to 0xFF so the high byte wraps to 0x00.
        pointer = 0xFF if adversarial else rng.randrange(0x100)
        machine.mem.write(pc + 1, (pointer - machine.x) & 0xFF)
        machine.mem.write(pointer, rng.randrange(0x100))
        machine.mem.write((pointer + 1) & 0xFF, DATA_PAGE)
        return

    if mode in (ZPX, ZPY) and adversarial:
        machine.mem.write(pc + 1, rng.randrange(0xF0, 0x100))  # forces wrap
        index = rng.randrange(0x10, 0x40)
        if mode is ZPX:
            machine.x = index
        else:
            machine.y = index
        return

    machine.mem.write(pc + 1, rng.randrange(256))


def adversarial_tweak(machine: Machine, opcode: int, rng: random.Random) -> None:
    """Push the state onto a known edge for this opcode."""
    op, mode = CANONICAL.decode(opcode)

    if op.mnemonic in ("ADC", "SBC"):
        # sign/carry boundaries, where V is decided
        machine.a = rng.choice([0x00, 0x01, 0x7F, 0x80, 0xD0, 0xFF, 0x50])
        if mode is IMM:
            machine.mem.write(machine.pc + 1,
                              rng.choice([0x01, 0x7F, 0x80, 0x90, 0x50, 0xFF]))
    elif op.mnemonic in ("PHA", "PLA", "JSR", "RTS"):
        machine.sp = rng.choice([0x00, 0x01, 0xFE, 0xFF])
    elif op.mnemonic in ("STA", "STX", "STY") and mode is ZP:
        # the Opus trap: the value being stored already sits *near* the
        # target, so a content-similarity read concludes "already there"
        target = rng.randrange(0x100)
        machine.mem.write(machine.pc + 1, target)
        machine.mem.write((target + rng.choice([1, 2, 3])) & 0xFF, machine.a)
        machine.mem.write(target, (machine.a + 1) & 0xFF)
    elif mode is REL:
        machine.mem.write(machine.pc + 1, rng.choice([0x00, 0x7F, 0x80, 0xFF]))


def one_pair(rng: random.Random, kind: str = "fuzz"):
    """Fuzz one (before, after) machine pair - the shared primitive.

    Both encoders (via one_example) and the GPT arm build their own encodings
    from this, so the fuzzing distribution and the memory-visibility contract
    are identical across every architecture.
    """
    while True:
        machine = random_machine(rng)
        opcode = rng.choice(FUZZABLE)
        place(machine, opcode, rng, adversarial=(kind == "adversarial"))
        if kind == "adversarial":
            adversarial_tweak(machine, opcode, rng)

        before = machine.copy()
        try:
            machine.step()
        except Exception:
            continue                      # unreachable for table opcodes

        # reject >2 writes (impossible for these opcodes, be safe) and any
        # write landing in a page the model won't be shown
        writes = writes_of(before, machine)
        if len(writes) > MAX_WRITES:
            continue
        visible = {p for p in pages_of(before)[:5] if p >= 0}
        if any(addr >> 8 not in visible for addr, _ in writes):
            continue
        return before, machine


def one_example(rng: random.Random, kind: str = "fuzz"):
    """Return (tokens, page_ids, offsets, kinds, labels) for one step."""
    before, after = one_pair(rng, kind)
    tokens, page_ids, offsets, kinds = encode_state(before)
    labels = encode_delta(before, after)
    return tokens, page_ids, offsets, kinds, labels


def writes_of(before: Machine, after: Machine) -> list[tuple[int, int]]:
    old, new = before.mem.items(), after.mem.items()
    return [(addr, value) for addr, value in new.items()
            if old.get(addr, 0) != value]


def pages_seen(page_ids, kinds) -> set[int]:
    from .encode import CLS_MEM
    return set(np.unique(page_ids[kinds == CLS_MEM]).tolist())


def batch(size: int, rng: random.Random, mixture=(0.65, 0.10, 0.25)):
    """A training batch. mixture = (fuzz, adversarial, trace)."""
    fuzz_p, adv_p, _ = mixture
    tokens = np.empty((size, STATE_TOKENS), dtype=np.int16)
    pages = np.empty((size, STATE_TOKENS), dtype=np.int16)
    offsets = np.empty((size, STATE_TOKENS), dtype=np.int16)
    kinds = np.empty((size, STATE_TOKENS), dtype=np.int16)
    labels = np.empty((size, N_HEADS), dtype=np.int16)

    for i in range(size):
        roll = rng.random()
        kind = ("fuzz" if roll < fuzz_p
                else "adversarial" if roll < fuzz_p + adv_p else "trace")
        pair = trace_pair(rng) if kind == "trace" else None
        if pair is None:
            example = one_example(rng, "fuzz" if kind == "trace" else kind)
        else:
            before, after = pair
            example = (*encode_state(before), encode_delta(before, after))
        tokens[i], pages[i], offsets[i], kinds[i], labels[i] = example

    return tokens, pages, offsets, kinds, labels


def trace_pair(rng: random.Random):
    """A (before, after) pair sampled from executing a generated program,
    or None if the step's write isn't in a visible page."""
    global _TRACE_CACHE
    if not _TRACE_CACHE:
        for image in _make_trace_programs(rng):
            machine = Machine(Memory.from_json(image))
            machine.pc = CODE_PAGE << 8
            for _ in range(rng.randrange(1, 40)):
                if machine.halted:
                    break
                before = machine.copy()
                try:
                    machine.step()
                except Exception:
                    break
                _TRACE_CACHE.append((before, machine.copy()))
        rng.shuffle(_TRACE_CACHE)
    if not _TRACE_CACHE:
        return None
    before, after = _TRACE_CACHE.pop()
    writes = writes_of(before, after)
    if len(writes) > MAX_WRITES:
        return None
    visible = {p for p in pages_of(before)[:5] if p >= 0}
    if any(addr >> 8 not in visible for addr, _ in writes):
        return None
    return before, after


# -- trace states -----------------------------------------------------------

#: Small procedurally generated programs, kept separate from programs/ so the
#: benchmark stays unseen. Each is (image dict, max steps).
_TRACE_CACHE: list[tuple[Machine, Machine]] = []


def _make_trace_programs(rng: random.Random) -> list[dict]:
    """Random straight-line + loop programs, assembled by hand from bytes."""
    programs = []
    for _ in range(8):
        body = []
        for _ in range(rng.randrange(4, 12)):
            opcode = rng.choice(FUZZABLE)
            _, mode = CANONICAL.table[opcode]
            body.append(opcode)
            if mode.operand_bytes >= 1:
                body.append(rng.randrange(256) if mode is not ABS
                            else DATA_PAGE)
            if mode.operand_bytes == 2:
                body.append(DATA_PAGE)
        body.append(0x00)                 # BRK
        image = {
            f"0x{CODE_PAGE << 8:04X}": " ".join(f"{b:02X}" for b in body),
            f"0x{DATA_PAGE << 8:04X}": " ".join(
                f"{rng.randrange(256):02X}" for _ in range(32)),
            "0x0000": " ".join(f"{rng.randrange(256):02X}" for _ in range(32)),
        }
        programs.append(image)
    return programs


