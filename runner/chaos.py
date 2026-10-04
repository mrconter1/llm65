"""Chaos mode: random self-modifying code, graded on the exact state at step X.

The whole-program templates all had a loop at their heart, and a strong
model reads the loop once and then computes one line per iteration - it
solved 1,500-step self-modifying programs that way. Chaos programs have no
loop worth understanding and no purpose: random instructions over every
addressing mode, stores aimed at the code ahead of the pc, branches decided
by whatever the data happens to be. The only way to the answer is to execute
every instruction, in order, exactly.

The model is asked for the complete machine state after exactly X steps
(and after X/2, as built-in partial credit), not at a halt. So only the
first X steps have to be well-behaved; what the code would do afterwards
never matters, which is what makes long chaotic programs generable at all.

Generation is rejection sampling. A random code area is laid out and run
in the emulator, and a candidate is kept only if, within its first X steps:

  * it never hits an unknown opcode, halts or runs outside its code area
  * no instruction address runs more than MAX_VISITS times (no loop to
    abstract; a few short revisits are allowed)
  * it really modifies itself: enough executed instructions had their
    opcode or operand bytes rewritten earlier in the run
  * it is sensitive: flipping one bit of the state early changes the state
    at step X, so a mistake cannot be overwritten and forgiven
  * it changes enough memory that the answer cannot be guessed

The model gets the spec, the memory image, the start state and the step
counts - no hint of what the code does - and answers each snapshot with the
CPU state, every memory byte that differs from the start (rewritten code
included), and the address and instruction executed as that step. Solved
means the state at X is exactly right; the last instruction separates a
step-counting slip from an execution error.

    python -m runner.chaos --backend oracle                       # self-test
    python -m runner.chaos --backend openrouter --model openai/gpt-6-astra --effort high
    python -m runner.chaos --rungs 50,100,250,500,1000 --per-rung 2 --seed 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from emulator import Machine, Memory
from isa import (ABS, ABSX, ABSY, ACC, CANONICAL, IMM, IMP, IND, INDX, INDY,
                 ISA, REL, ZP, ZPX, ZPY, UnknownOpcode, make_variant)

from .schema import Cpu, Write

# -- layout -----------------------------------------------------------------

WORK = 0x0000            # zero page the program churns: scratch, then pointers
DATA = 0x0200            # random data pages, read and written


@dataclass(frozen=True)
class Profile:
    """Difficulty knobs. The defaults are the original chaos programs: same
    seed, same programs, so every knob left at its default draws no extra
    random numbers. "hard" (see PROFILES) turns them up together.

    scratch      zero-page bytes instructions address directly; the 8
                 pointer pairs follow right after
    data_pages   256-byte pages of random data from DATA on: more memory to
                 keep straight, most of it decoy

    selfmod_rate  extra share of instruction slots that become stores aimed
                  at the code ahead (on top of the stores drawn at random)
    opcode_hit    share of aimed stores that try to rewrite an opcode into
                  another valid instruction of the same length, rather than
                  an operand
    min_rewritten filter: at least this share of the X executed instructions
                  must have had their opcode or operand rewritten first
    long_range    share of plain zp/abs reads aimed at a byte last written at
                  least long_gap steps earlier, so old values keep mattering
    fold_bias     share of ordinary instruction slots drawn from the ops that
                  fold a value into the running state (ADC, SBC, EOR, ROL,
                  ROR) instead of overwriting it, so information survives
    max_dead      filter: of dead_samples writes from the first half of the
                  run, at most this share may be "dead" - flipping a bit of
                  the written byte right after the write changes nothing in
                  the final state beyond that byte. None: no check
    """

    name: str = "normal"
    scratch: int = 0x10
    data_pages: int = 1
    selfmod_rate: float = 0.0
    opcode_hit: float = 0.40
    min_rewritten: float = 0.0
    long_range: float = 0.0
    long_gap: int = 50
    fold_bias: float = 0.0
    max_dead: float | None = None
    dead_samples: int = 12

    @property
    def pointers(self) -> int:
        return WORK + self.scratch

    @property
    def work_size(self) -> int:
        return self.scratch + 16

    @property
    def data_size(self) -> int:
        return 256 * self.data_pages


NORMAL = Profile()
CODE = 0x0600
CODE_LIMIT = 0x4000      # code never runs at or past this (~13 kB: room for 3,000+ steps)

MAX_VISITS = 3           # times any one instruction address may execute
MAX_TRIES = 20_000

#: Instructions the generator never draws at random: BRK, JMP (abs) and RTS
#: (would send the pc anywhere) and JSR (an unmatched return is the same
#: problem). Control flow comes from branches and forward JMPs, generated
#: separately. Named by mnemonic, so the same rule holds in any variant.
EXCLUDED = {"BRK", "RTS", "JSR", "JMP"}
STORES = {"STA", "STX", "STY", "INC", "DEC", "ASL", "LSR", "ROL", "ROR"}
SELF_MOD = "self-mod"     # _operand's marker for a store aimed at code
BACKWARD = 0.0            # share of branches that jump back. 0: a taken backward
                          # branch nearly always loops forever in random code, so
                          # long programs were impossible; execution is forward-only


# -- generation ---------------------------------------------------------------
#
# Code is laid down just ahead of execution. The reference machine runs while
# a contiguous stream of random instructions is generated in chunks a little
# ahead of its pc, so execution always meets fresh, valid code - pure
# rejection sampling of a fixed random layout dies exponentially with length.
# Each self-modifying store gets its target chosen the first time it runs,
# when the value it will write is known: it either rewrites an operand byte,
# or rewrites an opcode into another valid instruction of the same length.
# The result is an ordinary fixed memory image; make_item re-runs it from
# scratch through every filter, so nothing about this process leaks into
# what the model sees or into the answer key.

CHUNK = 24               # instructions laid down per chunk
LOOKAHEAD = 96           # bytes of code kept generated ahead of the pc
#: Modes an instruction may have and still be a safe self-modification
#: target: rewriting its operand or (same-length) opcode keeps every access
#: inside the zero page, so it cannot redirect a store into the code.
CONTAINED = (IMM, ZP, ZPX, ZPY, IMP, ACC)


class Encoding:
    """The byte-level facts the generator needs, for one ISA (the canonical
    6502 or a scrambled variant): which bytes to draw, which are branches,
    where JMP abs lives, which bytes are safe self-modification results."""

    def __init__(self, isa: ISA):
        self.isa = isa
        table = isa.table
        self.pool = sorted(b for b, (m, mode) in table.items()
                           if m not in EXCLUDED and mode is not REL)
        self.branches = sorted(b for b, (_, mode) in table.items() if mode is REL)
        self.jmp_abs = next(b for b, (m, mode) in table.items()
                            if m == "JMP" and mode is ABS)
        self.safe_results = {b for b in self.pool if table[b][1] in CONTAINED}
        self.code_stores = sorted(b for b, (m, mode) in table.items()
                                  if m in STORES and mode is ABS)
        self.fold_ops = sorted(b for b in self.pool
                               if table[b][0] in ("ADC", "SBC", "EOR", "ROL", "ROR"))


ENCODINGS: dict[str, Encoding] = {}


def encoding(isa: ISA) -> Encoding:
    if isa.name not in ENCODINGS:
        ENCODINGS[isa.name] = Encoding(isa)
    return ENCODINGS[isa.name]


def _data_image(rng: random.Random, prof: Profile) -> dict[int, int]:
    image: dict[int, int] = {}
    for i in range(prof.work_size):
        image[WORK + i] = rng.randrange(256)
    for p in range(8):                       # pointers into the data pages
        target = DATA + rng.randrange(prof.data_size)
        image[prof.pointers + 2 * p] = target & 0xFF
        image[prof.pointers + 2 * p + 1] = target >> 8
    for i in range(prof.data_size):
        image[DATA + i] = rng.randrange(256)
    return image


def _operand(rng: random.Random, mode, mnemonic: str, code_end: int,
             prof: Profile = NORMAL):
    """Operand bytes, or SELF_MOD for a store whose target is chosen later."""
    if mode in (IMP, ACC):
        return []
    if mode is IMM:
        return [rng.randrange(256)]
    if mode in (ZP, ZPX, ZPY):
        return [rng.randrange(prof.scratch)]
    if mode in (INDX, INDY):
        return [prof.pointers + 2 * rng.randrange(8)]
    roll = rng.random()
    if mnemonic in STORES and mode is ABS and roll < 0.45:
        return SELF_MOD
    if roll < 0.65 or (mnemonic in STORES and roll >= 0.85):
        target = DATA + rng.randrange(prof.data_size)
    elif roll < 0.85:
        target = WORK + rng.randrange(prof.scratch)
    else:
        target = rng.randrange(CODE, code_end)   # reads may inspect code
    return [target & 0xFF, target >> 8]


class _Stream:
    """The code laid down so far, with what the self-mod chooser needs."""

    def __init__(self, rng: random.Random, image: dict[int, int], enc: Encoding,
                 prof: Profile = NORMAL):
        self.rng, self.image, self.enc, self.prof = rng, image, enc, prof
        self.end = CODE
        self.starts: list[int] = []
        self.size: dict[int, int] = {}       # start -> length
        self.contained: set[int] = set()     # starts safe to rewrite
        self.pending_stores: set[int] = set()
        self.history: dict[int, int] = {}    # data addr -> step last written
        self.unread: set[int] = set()        # written, not read since
        self.now = 0                         # steps executed so far

    def long_ago(self, mode) -> int | None:
        """A byte written at least long_gap steps ago that this mode can reach
        without an index - preferably one nothing has read since, so the read
        picks up a write that would otherwise die - or None."""
        cutoff = self.now - self.prof.long_gap
        reach = (lambda a: a < self.prof.scratch) if mode is ZP else (lambda a: True)
        old = [a for a, t in self.history.items() if t <= cutoff and reach(a)]
        fresh = [a for a in old if a in self.unread]
        pool = fresh or old
        if not pool:
            return None
        choice = self.rng.choice(sorted(pool))
        self.unread.discard(choice)          # claimed: later reads look elsewhere
        return choice

    def extend(self) -> tuple[int, int]:
        """Lay down one chunk. Branches and JMPs only go forward inside the
        chunk or to its end (the next chunk's first instruction), apart
        from the occasional short backward branch."""
        rng, image, enc = self.rng, self.image, self.enc
        first, base = self.end, len(self.starts)
        local: list[int] = []
        pending: list[tuple[int, int, bool]] = []
        pc = first
        for i in range(CHUNK):
            local.append(pc)
            if self.prof.selfmod_rate and rng.random() < self.prof.selfmod_rate:
                image[pc] = rng.choice(enc.code_stores)
                image[pc + 1], image[pc + 2] = 0, 0  # aimed on first execution
                self.pending_stores.add(pc)
                self.size[pc] = 3
                pc += 3
                continue
            roll = rng.random()
            if roll < 0.12:
                image[pc] = rng.choice(enc.branches)
                if rng.random() < BACKWARD and base + i > 3:
                    back = rng.randrange(max(0, base + i - 8), base + i)
                    pending.append((pc + 1, -1 - back, False))
                else:
                    pending.append((pc + 1, i + rng.randrange(2, 8), False))
                size = 2
            elif roll < 0.15:
                image[pc] = enc.jmp_abs          # JMP abs, forward
                pending.append((pc + 1, i + rng.randrange(2, 10), True))
                size = 3
            else:
                if self.prof.fold_bias and rng.random() < self.prof.fold_bias:
                    opcode = rng.choice(enc.fold_ops)
                else:
                    opcode = rng.choice(enc.pool)
                mnemonic, mode = enc.isa.table[opcode]
                image[pc] = opcode
                operand = _operand(rng, mode, mnemonic, max(CODE + 1, pc),
                                   self.prof)
                if (self.prof.long_range and operand is not SELF_MOD
                        and mnemonic not in STORES and mode in (ZP, ABS)
                        and rng.random() < self.prof.long_range):
                    old = self.long_ago(mode)
                    if old is not None:
                        operand = ([old] if mode is ZP
                                   else [old & 0xFF, old >> 8])
                if operand is SELF_MOD:
                    self.pending_stores.add(pc)
                    operand = [0, 0]
                for k, byte in enumerate(operand):
                    image[pc + 1 + k] = byte
                size = 1 + mode.operand_bytes
                if mode in CONTAINED:
                    self.contained.add(pc)
            self.size[pc] = size
            pc += size
        self.end = pc
        everything = self.starts + local
        for where, target, absolute in pending:
            if target < 0:                       # backward: a global index
                dest = everything[-1 - target]
            else:
                dest = local[target] if target < len(local) else self.end
            if absolute:
                image[where], image[where + 1] = dest & 0xFF, dest >> 8
            else:
                offset = dest - (where + 1)
                image[where] = (offset if -128 <= offset <= 127 else 0) & 0xFF
        self.starts += local
        return first, self.end

    def aim(self, store_pc: int, m: Machine, executed: set[int]) -> int:
        """Choose the target of the self-mod store about to run at store_pc,
        knowing the value it will write."""
        rng, table = self.rng, self.enc.isa.table
        mnemonic, _ = table[m.mem.read(store_pc)]
        ahead = [s for s in self.starts
                 if store_pc + 3 < s < self.end and s in self.contained
                 and s not in executed and s not in self.pending_stores]
        rng.shuffle(ahead)
        if rng.random() < self.prof.opcode_hit:
            for s in ahead:
                result = _rmw_result(mnemonic, m, m.mem.read(s))
                if (result in self.enc.safe_results and result != m.mem.read(s)
                        and 1 + table[result][1].operand_bytes == self.size[s]):
                    return s                     # rewrite the opcode itself
        for s in ahead:
            if self.size[s] > 1:
                return s + 1                     # rewrite its operand
        return DATA + rng.randrange(self.prof.data_size)   # nothing suitable ahead


def _rmw_result(mnemonic: str, m: Machine, value: int) -> int:
    """The byte a store or read-modify-write would leave at its target."""
    if mnemonic == "STA":
        return m.a
    if mnemonic == "STX":
        return m.x
    if mnemonic == "STY":
        return m.y
    if mnemonic == "INC":
        return (value + 1) & 0xFF
    if mnemonic == "DEC":
        return (value - 1) & 0xFF
    if mnemonic == "ASL":
        return (value << 1) & 0xFF
    if mnemonic == "LSR":
        return value >> 1
    if mnemonic == "ROL":
        return ((value << 1) | m.c) & 0xFF
    if mnemonic == "ROR":
        return (value >> 1) | (m.c << 7)
    raise ValueError(mnemonic)


def generate(rng: random.Random, steps: int, isa: ISA = CANONICAL,
             prof: Profile = NORMAL) -> dict[int, int] | None:
    """Lay down code ahead of a running machine for `steps` instructions.
    Returns the start image, or None if the run went wrong on the way."""
    image = _data_image(rng, prof)
    stream = _Stream(rng, image, encoding(isa), prof)
    stream.extend()                          # first chunk, before the copy
    m = Machine(_History(dict(image), stream))
    executed: set[int] = set()

    def sync(first: int, last: int) -> None:
        for addr in range(first, last):
            if addr in image:
                m.mem.write(addr, image[addr])

    for _ in range(steps + 1):
        while m.pc + LOOKAHEAD >= stream.end:
            if stream.end + 64 >= CODE_LIMIT:
                return None
            sync(*stream.extend())
        pc = m.pc
        if pc in stream.pending_stores:
            entry = isa.table.get(m.mem.read(pc))
            if entry is None or entry[0] not in STORES:
                return None                  # the store itself was rewritten
            target = stream.aim(pc, m, executed)
            stream.pending_stores.discard(pc)
            for k, byte in enumerate((target & 0xFF, target >> 8)):
                image[pc + 1 + k] = byte
                m.mem.write(pc + 1 + k, byte)
        try:
            isa.decode(m.mem.read(pc), pc)
        except UnknownOpcode:
            return None
        executed.add(pc)
        stream.now += 1
        m.step(isa)
        if m.halted:
            return None
    for pc in list(stream.pending_stores):       # never ran: aim at data
        target = DATA + rng.randrange(prof.data_size)
        image[pc + 1], image[pc + 2] = target & 0xFF, target >> 8
    return image


class _Watched(Memory):
    """Memory that remembers which code bytes have been rewritten, and logs
    every data write with the step it happened in."""

    def __init__(self, data):
        super().__init__(data)
        self.rewritten: set[int] = set()
        self.writes: list[tuple[int, int]] = []    # (step, addr), data only
        self.step = 0

    def write(self, addr: int, value: int) -> None:
        addr &= 0xFFFF
        if CODE <= addr < CODE_LIMIT:
            if self.read(addr) != (value & 0xFF):
                self.rewritten.add(addr)
        else:
            self.writes.append((self.step, addr))
        super().write(addr, value)


class _History(Memory):
    """The generator's live memory: tells the stream when data was written."""

    def __init__(self, data, stream):
        super().__init__(data)
        self._stream = stream

    def write(self, addr: int, value: int) -> None:
        addr &= 0xFFFF
        if not CODE <= addr < CODE_LIMIT:
            self._stream.history[addr] = self._stream.now
            self._stream.unread.add(addr)
        super().write(addr, value)

    def read(self, addr: int) -> int:
        addr &= 0xFFFF
        if addr in self._stream.unread and not CODE <= addr < CODE_LIMIT:
            self._stream.unread.discard(addr)
        return super().read(addr)


def changed_bytes(start: dict[int, int], m: Machine) -> dict[int, int]:
    """Every address whose current value differs from its start value."""
    final = m.mem.items()
    out = {}
    for addr in set(start) | set(final):
        a, b = start.get(addr, 0), final.get(addr, 0)
        if a != b:
            out[addr] = b
    return out


def describe(m: Machine, isa: ISA = CANONICAL) -> str:
    """The instruction at pc, in the ISA's own names."""
    op, mode = isa.decode(m.mem.read(m.pc), m.pc)
    return f"{isa.display(op.mnemonic)} {mode.notation}".strip()


@dataclass
class Snapshot:
    """The machine after exactly `step` instructions."""

    step: int
    cpu: dict
    memory: dict[int, int]       # bytes that differ from the start
    last_pc: int                 # address of the instruction that was step N
    last_instruction: str


@dataclass
class Trial:
    ok: bool
    reason: str = ""
    snapshots: list[Snapshot] | None = None
    self_mod_executed: int = 0
    max_visits: int = 0
    writes: list | None = None


def trial(image: dict[int, int], checkpoints: list[int],
          flip_at: int | None = None, flip=None,
          isa: ISA = CANONICAL) -> Trial:
    """Run exactly max(checkpoints) instructions under the filters' watch,
    snapshotting at each checkpoint. Nothing after the last one matters."""
    mem = _Watched(image)
    m = Machine(mem)
    visits: Counter = Counter()
    self_mod, snapshots = 0, []
    wanted = sorted(set(checkpoints))
    for step in range(1, wanted[-1] + 1):
        if flip_at is not None and step == flip_at:
            flip(m)
        if m.halted:
            return Trial(False, "halted early")
        pc = m.pc
        if not CODE <= pc < CODE_LIMIT:
            return Trial(False, "ran outside the code area")
        visits[pc] += 1
        if visits[pc] > MAX_VISITS:
            return Trial(False, "loops")
        try:
            text = describe(m, isa)
            _, mode = isa.decode(mem.read(pc), pc)
        except UnknownOpcode:
            return Trial(False, "unknown opcode")
        if any(a in mem.rewritten for a in range(pc, pc + 1 + mode.operand_bytes)):
            self_mod += 1
        mem.step = step
        m.step(isa)
        if step in wanted:
            snapshots.append(Snapshot(step, m.state(), changed_bytes(image, m),
                                      pc, text))
    return Trial(True, snapshots=snapshots, self_mod_executed=self_mod,
                 max_visits=max(visits.values(), default=0), writes=mem.writes)


def _sensitive(image: dict[int, int], checkpoints: list[int],
               final: Snapshot, rng: random.Random,
               isa: ISA = CANONICAL, prof: Profile = NORMAL) -> bool:
    """Flip one bit early (in A or a work byte); the state at the last
    checkpoint must change in at least two of three trials."""
    steps = max(checkpoints)
    changed = 0
    for _ in range(3):
        at = rng.randrange(2, max(3, steps // 5))
        if rng.random() < 0.5:
            bit = 1 << rng.randrange(8)
            def flip(m, bit=bit): m.a ^= bit
        else:
            addr, bit = WORK + rng.randrange(prof.scratch), 1 << rng.randrange(8)
            def flip(m, addr=addr, bit=bit):
                m.mem.write(addr, m.mem.read(addr) ^ bit)
        t = trial(image, checkpoints, flip_at=at, flip=flip, isa=isa)
        if not t.ok:
            changed += 1                 # diverged into a crash: changed
            continue
        end = t.snapshots[-1]
        if (end.cpu, end.memory) != (final.cpu, final.memory):
            changed += 1
    return changed >= 2


def _dead_share(image: dict[int, int], checkpoints: list[int], t: Trial,
                rng: random.Random, isa: ISA, prof: Profile) -> float:
    """Share of sampled first-half writes whose corruption stays local: flip
    one bit of the written byte right after the write, run to X, and see
    whether anything but that byte ends up different."""
    final = t.snapshots[-1]
    half = max(checkpoints) // 2
    candidates = sorted({(step, addr) for step, addr in t.writes if step <= half})
    if not candidates:
        return 1.0
    sample = rng.sample(candidates, min(prof.dead_samples, len(candidates)))
    dead = 0
    for step, addr in sample:
        bit = 1 << rng.randrange(8)
        def flip(m, addr=addr, bit=bit):
            m.mem.write(addr, m.mem.read(addr) ^ bit)
        u = trial(image, checkpoints, flip_at=step + 1, flip=flip, isa=isa)
        if not u.ok:
            continue                     # crashed: it certainly propagated
        end = u.snapshots[-1]
        others = {a: v for a, v in end.memory.items() if a != addr}
        final_others = {a: v for a, v in final.memory.items() if a != addr}
        if end.cpu == final.cpu and others == final_others:
            dead += 1
    return dead / len(sample)


@dataclass
class Item:
    id: str
    rung: int                    # X: the state is asked for after X steps
    checkpoints: list[int]       # [X // 2, X]
    image: dict[int, int]
    start: Machine
    keys: list[Snapshot]
    self_mod_executed: int
    max_visits: int
    tries: int
    isa: ISA = CANONICAL
    profile: Profile = NORMAL


def make_item(rng: random.Random, rung: int, index: int,
              isa: ISA = CANONICAL, prof: Profile = NORMAL) -> Item:
    checkpoints = [rung // 2, rung]
    # short programs (no-scratchpad rungs) cannot rewrite themselves much or
    # change many bytes in a handful of steps; the bar scales down with them
    min_self_mod = 0 if rung < 20 else max(2, rung // 50)
    min_changed = min(40, max(1 if rung < 20 else 6, rung // 8))
    for tries in range(1, MAX_TRIES + 1):
        image = generate(rng, rung, isa, prof)
        if image is None:
            continue
        t = trial(image, checkpoints, isa=isa)   # the real check, from the image
        if not t.ok:
            continue
        if t.self_mod_executed < min_self_mod:
            continue
        if t.self_mod_executed < prof.min_rewritten * rung:
            continue
        if len(t.snapshots[-1].memory) < min_changed:
            continue
        if not _sensitive(image, checkpoints, t.snapshots[-1], rng, isa, prof):
            continue
        if prof.max_dead is not None and \
                _dead_share(image, checkpoints, t, rng, isa, prof) > prof.max_dead:
            continue
        return Item(id=f"chaos-{rung}-{index}", rung=rung,
                    checkpoints=checkpoints, image=image,
                    start=Machine(Memory(image)), keys=t.snapshots,
                    self_mod_executed=t.self_mod_executed,
                    max_visits=t.max_visits, tries=tries, isa=isa,
                    profile=prof)
    raise RuntimeError(f"no chaos program for rung {rung} in {MAX_TRIES} tries")


def make_items(rungs: list[int], per_rung: int, seed: int,
               isa: ISA = CANONICAL, prof: Profile = NORMAL) -> list[Item]:
    rng = random.Random(seed)
    return [make_item(rng, rung, i, isa, prof) for rung in rungs
            for i in range(per_rung)]


# -- the ask ------------------------------------------------------------------

TASK = """
## The ask

Execute the program from the current state, one instruction after another,
and report the complete machine state at the step counts listed in
`report_after_steps`. "After N steps" means after exactly N instructions
have executed, counting the instruction at the starting pc as step 1.

Keep track of every register, flag and memory byte yourself as you go; you
only see the starting state. The program may overwrite its own code, so
always decode the byte that is in memory at pc at the moment it executes.

Answer with one snapshot per requested step count, in the same order:

- `step`: the step count this snapshot is for.
- `cpu`: the complete CPU state after that many instructions, every field.
- `memory`: every memory byte whose value at that point differs from its
  value in the starting state, each as {"addr": "0xHHHH", "value": "HH"}.
  A byte written but holding its starting value again is not listed.
- `last_pc` and `last_instruction`: the address and the instruction, as
  mnemonic and addressing mode from the instruction table, that was
  executed as that step.
"""


class SnapshotAnswer(BaseModel):
    step: int
    cpu: Cpu
    memory: list[Write]
    last_pc: str
    last_instruction: str


class ChaosAnswer(BaseModel):
    snapshots: list[SnapshotAnswer]


def _grade_snapshot(key: Snapshot, answer: SnapshotAnswer | None) -> dict:
    if answer is None:
        return {"exact": False, "cpu_ok": False, "memory_ok": False,
                "bytes_right": 0, "bytes_total": len(key.memory),
                "bytes_extra": 0, "last_pc_ok": False}
    claimed: dict[int, int] = {}
    malformed = 0
    for w in answer.memory:
        try:
            addr = int(str(w.addr), 16)
            value = int(str(w.value).removeprefix("0x"), 16)
        except ValueError:
            malformed += 1
            continue
        if 0 <= addr <= 0xFFFF and 0 <= value <= 0xFF:
            claimed[addr] = value
        else:
            malformed += 1
    cpu_state = None
    try:
        probe = Machine(Memory())
        probe.load_state(answer.cpu.model_dump())
        cpu_state = probe.state()
    except (ValueError, KeyError):
        pass
    try:
        last_pc_ok = int(str(answer.last_pc), 16) == key.last_pc
    except ValueError:
        last_pc_ok = False
    cpu_ok = cpu_state == key.cpu
    memory_ok = claimed == key.memory and not malformed
    return {
        "exact": cpu_ok and memory_ok,
        "cpu_ok": cpu_ok,
        "memory_ok": memory_ok,
        "bytes_right": sum(1 for a, v in key.memory.items() if claimed.get(a) == v),
        "bytes_total": len(key.memory),
        "bytes_extra": sum(1 for a in claimed if a not in key.memory),
        "last_pc_ok": last_pc_ok,
        "claimed_cpu": cpu_state,
        "claimed_last": f"{answer.last_pc} {answer.last_instruction}",
    }


def grade(item: Item, answer: ChaosAnswer) -> dict:
    """Solved = the state at X is exactly right. The halfway snapshot is
    graded too, as built-in partial credit."""
    by_step = {s.step: s for s in answer.snapshots}
    half = _grade_snapshot(item.keys[0], by_step.get(item.checkpoints[0]))
    end = _grade_snapshot(item.keys[-1], by_step.get(item.checkpoints[-1]))
    return {"solved": end["exact"], "half_exact": half["exact"],
            "bytes_right": end["bytes_right"], "bytes_total": end["bytes_total"],
            "cpu_ok": end["cpu_ok"], "last_pc_ok": end["last_pc_ok"],
            "half": half, "end": end}


# -- offline backends ---------------------------------------------------------

def _snapshot_answers(machine: Machine, steps: list[int],
                      isa: ISA = CANONICAL) -> ChaosAnswer:
    start = machine.mem.items()
    m = machine.copy()
    out, done = [], 0
    for target in steps:
        while done < target:
            pc, text = m.pc, describe(m, isa)
            m.step(isa)
            done += 1
        out.append(SnapshotAnswer(
            step=target, cpu=Cpu(**m.state()),
            memory=[Write(addr=f"0x{a:04X}", value=f"{v:02X}")
                    for a, v in sorted(changed_bytes(start, m).items())],
            last_pc=f"0x{pc:04X}", last_instruction=text))
    return ChaosAnswer(snapshots=out)


class OracleChaos:
    name = "oracle"

    def __init__(self, isa: ISA = CANONICAL):
        self.isa = isa

    def step(self, machine: Machine, extra: dict | None = None):
        from .backends import StepResult
        return StepResult(delta=_snapshot_answers(
            machine, extra["report_after_steps"], self.isa))


class FlakyChaos:
    name = "flaky"

    def __init__(self, error_rate: float = 0.5, seed: int = 0,
                 isa: ISA = CANONICAL):
        self.error_rate, self._rng, self.isa = error_rate, random.Random(seed), isa

    def step(self, machine: Machine, extra: dict | None = None):
        result = OracleChaos(self.isa).step(machine, extra)
        if self._rng.random() < self.error_rate:
            end = result.delta.snapshots[-1]
            if end.memory and self._rng.random() < 0.7:
                w = self._rng.choice(end.memory)
                w.value = f"{int(w.value, 16) ^ 1:02X}"
            else:
                end.cpu.flags.c ^= 1
        return result


# -- the run ------------------------------------------------------------------

def _provenance(isa: ISA = CANONICAL) -> dict:
    from spec.render import render
    prompt = render(isa) + TASK
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parent.parent
                                ).stdout.strip() or None
    except OSError:
        commit = None
    return {"commit": commit,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16]}


def _key_json(s: Snapshot) -> dict:
    return {"step": s.step, "cpu": s.cpu,
            "memory": {f"0x{a:04X}": f"{v:02X}" for a, v in sorted(s.memory.items())},
            "last": f"0x{s.last_pc:04X} {s.last_instruction}"}


def ask(backend, item: Item, retries: int = 3) -> dict:
    record = {"id": item.id, "rung": item.rung, "checkpoints": item.checkpoints,
              "self_mod_executed": item.self_mod_executed,
              "max_visits": item.max_visits,
              "keys": [_key_json(k) for k in item.keys]}
    extra = {"report_after_steps": item.checkpoints}
    t0 = time.perf_counter()
    result, usage, cost = None, {}, 0.0
    for attempt in range(retries):
        result = backend.step(item.start, extra)
        for k, v in (result.usage or {}).items():
            if k == "cost":
                cost += v or 0
            else:
                usage[k] = usage.get(k, 0) + (v or 0)
        if result.delta is not None:
            break
        record[f"error_{attempt}"] = result.error
        if attempt + 1 < retries:
            time.sleep(min(30, 5 * (attempt + 1)))
    record["ms"] = int((time.perf_counter() - t0) * 1000)
    if usage:
        record["usage"] = usage
    if cost:
        record["cost"] = cost
    if result is None or result.delta is None:
        record.update({"answered": False, "solved": False, "half_exact": False,
                       "bytes_right": 0, "bytes_total": len(item.keys[-1].memory)})
        return record
    record["answered"] = True
    record.update(grade(item, result.delta))
    return record


def run(backend, rungs: list[int], per_rung: int, seed: int, out_dir: Path,
        concurrency: int = 2, isa: ISA = CANONICAL) -> dict:
    t0 = time.perf_counter()
    items = make_items(rungs, per_rung, seed, isa)
    print(f"chaos exam ({isa.name} ISA): {len(items)} programs, "
          f"state asked after {rungs} steps "
          f"(generated in {time.perf_counter() - t0:.1f}s), {backend.name}",
          flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"mode": "chaos", "backend": backend.name, "isa": isa.name,
            "rungs": rungs, "per_rung": per_rung, "seed": seed,
            **_provenance(isa),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    records = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool, \
            (out_dir / "items.jsonl").open("w", encoding="utf-8") as log:
        futures = [pool.submit(ask, backend, item) for item in items]
        for item, future in zip(items, futures):
            r = future.result()
            records.append(r)
            log.write(json.dumps(r) + "\n")
            log.flush()
            if r["solved"]:
                verdict = "SOLVED"
            elif not r["answered"]:
                verdict = "no answer"
            else:
                verdict = (f"wrong: {r['bytes_right']}/{r['bytes_total']} bytes"
                           f"{', cpu wrong' if not r['cpu_ok'] else ''}"
                           f"{', step count off' if not r['last_pc_ok'] else ''}")
            half = "half ok" if r.get("half_exact") else "half wrong"
            thought = (r.get("usage") or {}).get("reasoning")
            if thought is not None:
                half += f"  think {thought}tok"
            print(f"  {item.id:16} {len(item.keys[-1].memory):3} bytes changed  "
                  f"{verdict:42} {half:10} {r['ms'] / 1000:5.0f}s", flush=True)

    per_rung = {}
    for rung in rungs:
        rs = [r for r in records if r["rung"] == rung]
        per_rung[str(rung)] = {
            "items": len(rs),
            "solved": sum(r["solved"] for r in rs),
            "half_exact": sum(r.get("half_exact", False) for r in rs),
            "mean_bytes_right": round(sum(r["bytes_right"] / max(1, r["bytes_total"])
                                          for r in rs) / len(rs), 3),
        }
    report = {**meta, "per_rung": per_rung,
              "solved": sum(r["solved"] for r in records), "items": len(records),
              "cost": round(sum(r.get("cost", 0) for r in records), 4) or None}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def table(report: dict) -> str:
    lines = [f"{'steps':>6} {'solved':>8} {'half ok':>8} {'bytes right':>12}"]
    for rung, s in report["per_rung"].items():
        lines.append(f"{rung:>6} {s['solved']:>3}/{s['items']:<4} "
                     f"{s['half_exact']:>3}/{s['items']:<4} "
                     f"{s['mean_bytes_right'] * 100:11.0f}%")
    lines.append(f"total solved {report['solved']}/{report['items']}"
                 + (f"   cost ${report['cost']:.2f}" if report.get("cost") else ""))
    return "\n".join(lines)


def main() -> int:
    from spec.render import render

    from .backends import ClaudeBackend, OpenRouterBackend
    from .env import load_env

    load_env()
    parser = argparse.ArgumentParser(prog="runner.chaos")
    parser.add_argument("--backend", default="oracle",
                        choices=["oracle", "flaky", "claude", "openrouter"])
    parser.add_argument("--model", default="claude-opus-5")
    parser.add_argument("--effort", default=None,
                        choices=["none", "minimal", "low", "medium", "high", "xhigh",
                                 "max"])
    parser.add_argument("--rungs", default="50,100,250",
                        help="X: the state is asked for after X steps (and X/2)")
    parser.add_argument("--per-rung", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=64000)
    parser.add_argument("--variant", type=int, default=None, metavar="SEED",
                        help="run in a scrambled instruction set: every opcode "
                             "byte and mnemonic permuted (isa/variant.py)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    isa = CANONICAL if args.variant is None else make_variant(args.variant)
    rungs = [int(r) for r in args.rungs.split(",")]
    if any(not 2 <= r <= 3000 for r in rungs):
        parser.error("rungs must be 2..3000 steps")
    common = dict(task=TASK, schema=ChaosAnswer, max_tokens=args.max_tokens,
                  timeout=3600.0)
    if args.backend == "oracle":
        backend = OracleChaos(isa)
    elif args.backend == "flaky":
        backend = FlakyChaos(seed=args.seed, isa=isa)
    elif args.backend == "openrouter":
        if "/" not in args.model:
            parser.error("--backend openrouter needs a full slug")
        backend = OpenRouterBackend(render(isa), model=args.model,
                                    effort=args.effort, **common)
    else:
        backend = ClaudeBackend(render(isa), model=args.model,
                                effort=args.effort, **common)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = "" if args.variant is None else f"-v{args.variant}"
    out_dir = args.out or Path("results") / f"{stamp}-chaos{tag}-{backend.name}"
    report = run(backend, rungs, args.per_rung, args.seed, out_dir,
                 concurrency=args.concurrency, isa=isa)
    print(f"logs: {out_dir}\n\n{table(report)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
