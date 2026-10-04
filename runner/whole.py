"""Whole-program mode: one prompt, the model executes the entire program.

The single-step modes keep the state on disk and ask for one instruction at
a time. Here the model gets the spec, the memory image and the start state
once, and has to run the program to BRK in its own head, then report only
the result: every byte written to the output port, the final CPU state, and
how many instructions it executed. That tests long-horizon state tracking,
which single-stepping deliberately removes.

Two things keep the final answer honest without grading a trace:

  * The programs cannot be recognised. Each is generated from a seed with
    fresh random data, so the output cannot be known without executing
    (unlike pi, whose 355/113 a model can spot and answer from memory).
  * The answer cannot be guessed: one output byte per iteration.

Templates, from easy to hard to shortcut (see TEMPLATES):

  cksum  rolling checksum - collapses to a one-line formula, the baseline
  carry  carry chained across iterations + a data-dependent branch
  stack  JSR per byte, results piled on the stack, printed back reversed
  chase  pointer chasing through a random 32-node table in memory
  mix    carry, stack and chase in rotation (the default)
  selfmod1-3  the program rewrites its own loop body every iteration; see
         the self-modifying section below. selfmod rotates the three.

The emulator runs every program first, so the answer key and the exact step
count are fixed before the model sees anything. Programs are grouped into
rungs by length; the score is the share solved per rung, which shows where
a model's in-context execution breaks down. The reported `steps` is not
scored, but a count far below the real one flags a model that guessed.

    python -m runner.whole --backend oracle                      # self-test
    python -m runner.whole --backend openrouter --model openai/gpt-6-astra --effort high
    python -m runner.whole --program stack --rungs 4,8,16 --per-rung 3 --seed 7 ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from emulator import Machine, Memory

from .schema import Cpu

# -- the programs -----------------------------------------------------------
#
# Each template turns (rng, n) into a memory image and its listing. n is the
# iteration count - the length knob; the emulator, not a formula, decides the
# exact step count. Every template is hand-assembled below, byte by byte, and
# tests/test_whole.py runs each in lockstep against py65.

CODE = 0x0600
DATA = 0x0200


def _image(code: dict[int, list[int]], data: dict[int, list[int]]) -> dict[int, int]:
    image = {}
    for base, block in {**code, **data}.items():
        image.update({base + i: b for i, b in enumerate(block)})
    return image


def cksum(rng: random.Random, n: int) -> tuple[dict[int, int], str]:
    """Rolling checksum over random bytes. The easy one: the loop collapses
    to A = ((A XOR d) * 2 + d) mod 256, so a model can compute it without
    executing - kept as the baseline rung."""
    seed = rng.randrange(256)
    data = [rng.randrange(256) for _ in range(n)]
    code = [0xA2, 0x00,              # 0600 LDX #$00
            0xA9, seed,              # 0602 LDA #seed
            0x5D, 0x00, 0x02,        # 0604 loop: EOR $0200,X
            0x2A,                    # 0607 ROL A
            0x18,                    # 0608 CLC
            0x7D, 0x00, 0x02,        # 0609 ADC $0200,X
            0x8D, 0x01, 0xF0,        # 060C STA $F001
            0xE8,                    # 060F INX
            0xE0, n,                 # 0610 CPX #n
            0xD0, 0xF0,              # 0612 BNE loop (-16)
            0x00]                    # 0614 BRK
    source = f"""\
        LDX #$00
        LDA #${seed:02X}
loop:   EOR $0200,X
        ROL A
        CLC
        ADC $0200,X
        STA $F001
        INX
        CPX #${n:02X}
        BNE loop
        BRK"""
    return _image({CODE: code}, {DATA: data}), source


def carry(rng: random.Random, n: int) -> tuple[dict[int, int], str]:
    """Carry chain plus a data-dependent path. No CLC inside the loop, so
    the carry left by LSR or ROL flows into the next ADC, and BMI on the
    sum picks the path, so there is no single closed-form step. Y counts
    down with DEY, which leaves C alone (a CPX would clobber it)."""
    seed, mask = rng.randrange(256), rng.randrange(256)
    data = [rng.randrange(256) for _ in range(n)]
    code = [0xA2, 0x00,              # 0600 LDX #$00
            0xA0, n,                 # 0602 LDY #n
            0xA9, seed,              # 0604 LDA #seed
            0x18,                    # 0606 CLC
            0x7D, 0x00, 0x02,        # 0607 loop: ADC $0200,X
            0x30, 0x04,              # 060A BMI neg (+4 -> 0610)
            0x4A,                    # 060C LSR A        bit 0 -> C
            0x4C, 0x13, 0x06,        # 060D JMP join
            0x2A,                    # 0610 neg: ROL A    C in, bit 7 -> C
            0x49, mask,              # 0611 EOR #mask
            0x8D, 0x01, 0xF0,        # 0613 join: STA $F001
            0xE8,                    # 0616 INX
            0x88,                    # 0617 DEY
            0xD0, 0xED,              # 0618 BNE loop (-19)
            0x00]                    # 061A BRK
    source = f"""\
        LDX #$00
        LDY #${n:02X}
        LDA #${seed:02X}
        CLC
loop:   ADC $0200,X     ; carry comes in from the previous iteration
        BMI neg
        LSR A           ; positive: bit 0 -> C
        JMP join
neg:    ROL A           ; negative: C -> bit 0, bit 7 -> C
        EOR #${mask:02X}
join:   STA $F001
        INX
        DEY
        BNE loop
        BRK"""
    return _image({CODE: code}, {DATA: data}), source


def stack(rng: random.Random, n: int) -> tuple[dict[int, int], str]:
    """A subroutine per byte, every result kept on the stack, then printed
    back in reverse. The model has to hold n stacked bytes (interleaved with
    JSR return addresses that later pushes overwrite) and a zero-page
    accumulator; ASL hands its bit 7 to the following ADC."""
    seed = rng.randrange(256)
    data = [rng.randrange(256) for _ in range(n)]
    code = [0xA2, 0x00,              # 0600 LDX #$00
            0xA9, seed,              # 0602 LDA #seed
            0x85, 0x10,              # 0604 STA $10
            0x20, 0x20, 0x06,        # 0606 loop: JSR mix
            0x48,                    # 0609 PHA
            0xE8,                    # 060A INX
            0xE0, n,                 # 060B CPX #n
            0xD0, 0xF7,              # 060D BNE loop (-9)
            0xA0, n,                 # 060F LDY #n
            0x68,                    # 0611 out: PLA
            0x8D, 0x01, 0xF0,        # 0612 STA $F001
            0x88,                    # 0615 DEY
            0xD0, 0xF9,              # 0616 BNE out (-7)
            0x00]                    # 0618 BRK
    mix = [0xA5, 0x10,               # 0620 mix: LDA $10
           0x5D, 0x00, 0x02,         # 0622 EOR $0200,X
           0x0A,                     # 0625 ASL A        bit 7 -> C
           0x65, 0x10,               # 0626 ADC $10      + old value + C
           0x85, 0x10,               # 0628 STA $10
           0x60]                     # 062A RTS
    source = f"""\
        LDX #$00
        LDA #${seed:02X}
        STA $10
loop:   JSR mix
        PHA             ; keep every result on the stack
        INX
        CPX #${n:02X}
        BNE loop
        LDY #${n:02X}
out:    PLA             ; and print them back, last first
        STA $F001
        DEY
        BNE out
        BRK
        .org $0620
mix:    LDA $10
        EOR $0200,X
        ASL A
        ADC $10
        STA $10
        RTS"""
    return _image({CODE: code, 0x0620: mix}, {DATA: data}), source


CHASE_NODES = 32           # minimum table size; grows to n for longer runs
MAX_TRIES = 1000           # regeneration bound in make_item
NEXT, VALUE = 0x0300, 0x0400


def chase(rng: random.Random, n: int) -> tuple[dict[int, int], str]:
    """Pointer chasing through a random table of max(32, n) nodes: print
    each node's value plus its link (carry chained), then jump to the node
    the link names. Every step reads memory at an address only known from
    the previous one, so the whole table has to be consulted correctly.

    The links form ONE cycle through every node, in random order, so a run
    of n <= nodes iterations never revisits a node. Independent random
    links fall into a cycle of about three nodes within a few steps, which
    turned a long run into a short repeating pattern (a model solved a
    704-step chase in 23 s that way)."""
    nodes = max(CHASE_NODES, n)
    order = list(range(nodes))
    rng.shuffle(order)
    links = [0] * nodes
    for here, there in zip(order, order[1:] + order[:1]):
        links[here] = there
    start = order[0]
    values = [rng.randrange(256) for _ in range(nodes)]
    code = [0xA2, start,             # 0600 LDX #start
            0xA0, n,                 # 0602 LDY #n
            0x18,                    # 0604 CLC
            0xBD, 0x00, 0x04,        # 0605 loop: LDA $0400,X   value
            0x7D, 0x00, 0x03,        # 0608 ADC $0300,X         + link + C
            0x8D, 0x01, 0xF0,        # 060B STA $F001
            0xBD, 0x00, 0x03,        # 060E LDA $0300,X         the link
            0xAA,                    # 0611 TAX                 follow it
            0x88,                    # 0612 DEY
            0xD0, 0xF0,              # 0613 BNE loop (-16)
            0x00]                    # 0615 BRK
    source = f"""\
        LDX #${start:02X}       ; start node
        LDY #${n:02X}
        CLC
loop:   LDA $0400,X     ; this node's value
        ADC $0300,X     ; plus its link, carry from the last ADC
        STA $F001
        LDA $0300,X     ; follow the link
        TAX
        DEY
        BNE loop
        BRK
        ; $0300: next node for each of {nodes} nodes; $0400: values"""
    return _image({CODE: code}, {NEXT: links, VALUE: values}), source



# -- self-modifying code ------------------------------------------------------
#
# Every iteration the program writes an instruction into its own loop body and
# then executes it. The opcode is looked up from a random table with three
# bits of the current value, so which instruction runs is decided by the data
# at run time - the listing shows NOP NOP where something different executes
# every time, and one wrong bit means a different instruction from there on.
#
#   selfmod1  one slot; the table holds 2-byte immediate ops only
#   selfmod2  one slot; the table mixes in 1-byte accumulator ops, so the
#             byte written as the "operand" is then EXECUTED as the next
#             instruction - data doubling as code, instruction length decided
#             at run time
#   selfmod3  two slots per iteration; the first slot's result picks the
#             second slot's opcode from a second table, both variable-length
#
# The carry is never cleared inside the loop (DEC on a zero-page counter
# leaves it alone), so it flows from one written instruction to the next.

OPTABLE = 0x0300
IMM_OPS = [0x69, 0xE9, 0x49, 0x09, 0x29, 0xC9]   # ADC SBC EOR ORA AND CMP #imm
ACC_OPS = [0x2A, 0x6A, 0x0A, 0x4A]               # ROL ROR ASL LSR A
#: Data bytes at levels 2-3. Each is harmless as an immediate operand AND as a
#: 1-byte instruction (ROL/ROR/ASL/LSR A, CLC, SEC, NOP, DEY, INY, TYA, TAY),
#: because after a 1-byte op the operand byte is executed. X and the zero-page
#: counter are never touched, so the loop always terminates.
CODE_SAFE_DATA = [0x2A, 0x6A, 0x0A, 0x4A, 0x18, 0x38, 0xEA,
                  0x88, 0xC8, 0x98, 0xA8]


def _optable(rng: random.Random, mixed: bool) -> list[int]:
    if not mixed:
        return [rng.choice(IMM_OPS) for _ in range(8)]
    while True:
        table = [rng.choice(IMM_OPS + ACC_OPS) for _ in range(8)]
        one_byte = sum(op in ACC_OPS for op in table)
        if 2 <= one_byte <= 5:       # both lengths really occur
            return table


def _selfmod_one_slot(rng: random.Random, n: int, mixed: bool):
    seed = rng.randrange(256)
    table = _optable(rng, mixed)
    data = ([rng.choice(CODE_SAFE_DATA) for _ in range(n)] if mixed
            else [rng.randrange(256) for _ in range(n)])
    code = [0xA2, 0x00,              # 0600 LDX #$00
            0xA9, n,                 # 0602 LDA #n
            0x85, 0x11,              # 0604 STA $11       iterations left
            0xA9, seed,              # 0606 LDA #seed
            0x85, 0x10,              # 0608 STA $10       the running value
            0x18,                    # 060A CLC
            0xA5, 0x10,              # 060B loop: LDA $10
            0x29, 0x07,              # 060D AND #$07      3 bits pick the op
            0xA8,                    # 060F TAY
            0xB9, 0x00, 0x03,        # 0610 LDA $0300,Y
            0x8D, 0x1E, 0x06,        # 0613 STA slot      write the opcode
            0xBD, 0x00, 0x02,        # 0616 LDA $0200,X
            0x8D, 0x1F, 0x06,        # 0619 STA slot+1    and the next byte
            0xA5, 0x10,              # 061C LDA $10
            0xEA, 0xEA,              # 061E slot: NOP NOP (rewritten)
            0x85, 0x10,              # 0620 STA $10
            0x8D, 0x01, 0xF0,        # 0622 STA $F001
            0xE8,                    # 0625 INX
            0xC6, 0x11,              # 0626 DEC $11
            0xD0, 0xE1,              # 0628 BNE loop (-31)
            0x00]                    # 062A BRK
    ops = " ".join(f"{b:02X}" for b in table)
    source = f"""\
        LDX #$00
        LDA #${n:02X}
        STA $11         ; iterations left
        LDA #${seed:02X}
        STA $10         ; the running value
        CLC
loop:   LDA $10
        AND #$07        ; 3 bits of the value pick an opcode
        TAY
        LDA $0300,Y
        STA slot        ; write it into the code below
        LDA $0200,X
        STA slot+1      ; and the byte after it
        LDA $10
slot:   NOP             ; rewritten every iteration
        NOP
        STA $10
        STA $F001
        INX
        DEC $11
        BNE loop
        BRK
        ; $0300: opcode table {ops}; $0200: data"""
    return _image({CODE: code}, {OPTABLE: table, DATA: data}), source


def selfmod1(rng: random.Random, n: int):
    """One rewritten slot, 2-byte immediate ops: the instruction executed
    each iteration is chosen by the data."""
    return _selfmod_one_slot(rng, n, mixed=False)


def selfmod2(rng: random.Random, n: int):
    """As selfmod1, but 1-byte ops in the table make the next byte execute
    as an instruction: length and meaning of the code decided at run time."""
    return _selfmod_one_slot(rng, n, mixed=True)


DATA2 = 0x0280


def selfmod3(rng: random.Random, n: int):
    """Two rewritten slots per iteration, the second's opcode picked by the
    first's result from a second table; both variable-length."""
    seed = rng.randrange(256)
    table1, table2 = _optable(rng, True), _optable(rng, True)
    data1 = [rng.choice(CODE_SAFE_DATA) for _ in range(n)]
    data2 = [rng.choice(CODE_SAFE_DATA) for _ in range(n)]
    code = [0xA2, 0x00,              # 0600 LDX #$00
            0xA9, n,                 # 0602 LDA #n
            0x85, 0x11,              # 0604 STA $11
            0xA9, seed,              # 0606 LDA #seed
            0x85, 0x10,              # 0608 STA $10
            0x18,                    # 060A CLC
            0xA5, 0x10,              # 060B loop: LDA $10
            0x29, 0x07,              # 060D AND #$07
            0xA8,                    # 060F TAY
            0xB9, 0x00, 0x03,        # 0610 LDA $0300,Y   table 1
            0x8D, 0x1E, 0x06,        # 0613 STA slot1
            0xBD, 0x00, 0x02,        # 0616 LDA $0200,X
            0x8D, 0x1F, 0x06,        # 0619 STA slot1+1
            0xA5, 0x10,              # 061C LDA $10
            0xEA, 0xEA,              # 061E slot1: NOP NOP (rewritten)
            0x85, 0x10,              # 0620 STA $10
            0x29, 0x07,              # 0622 AND #$07      slot1's result...
            0xA8,                    # 0624 TAY
            0xB9, 0x08, 0x03,        # 0625 LDA $0308,Y   ...picks from table 2
            0x8D, 0x33, 0x06,        # 0628 STA slot2
            0xBD, 0x80, 0x02,        # 062B LDA $0280,X
            0x8D, 0x34, 0x06,        # 062E STA slot2+1
            0xA5, 0x10,              # 0631 LDA $10
            0xEA, 0xEA,              # 0633 slot2: NOP NOP (rewritten)
            0x85, 0x10,              # 0635 STA $10
            0x8D, 0x01, 0xF0,        # 0637 STA $F001
            0xE8,                    # 063A INX
            0xC6, 0x11,              # 063B DEC $11
            0xD0, 0xCC,              # 063D BNE loop (-52)
            0x00]                    # 063F BRK
    ops1 = " ".join(f"{b:02X}" for b in table1)
    ops2 = " ".join(f"{b:02X}" for b in table2)
    source = f"""\
        LDX #$00
        LDA #${n:02X}
        STA $11
        LDA #${seed:02X}
        STA $10
        CLC
loop:   LDA $10
        AND #$07
        TAY
        LDA $0300,Y     ; table 1
        STA slot1
        LDA $0200,X
        STA slot1+1
        LDA $10
slot1:  NOP             ; rewritten every iteration
        NOP
        STA $10
        AND #$07        ; slot1's result picks slot2's opcode
        TAY
        LDA $0308,Y     ; table 2
        STA slot2
        LDA $0280,X
        STA slot2+1
        LDA $10
slot2:  NOP             ; rewritten every iteration
        NOP
        STA $10
        STA $F001
        INX
        DEC $11
        BNE loop
        BRK
        ; $0300: table 1 {ops1}; $0308: table 2 {ops2}
        ; $0200: data 1; $0280: data 2"""
    return _image({CODE: code}, {OPTABLE: table1 + table2,
                                 DATA: data1, DATA2: data2}), source


TEMPLATES = {"cksum": cksum, "carry": carry, "stack": stack, "chase": chase,
             "selfmod1": selfmod1, "selfmod2": selfmod2, "selfmod3": selfmod3}
#: --program values that rotate through several templates
GROUPS = {"mix": ["carry", "stack", "chase"],
          "selfmod": ["selfmod1", "selfmod2", "selfmod3"]}
MIX = GROUPS["mix"]


@dataclass
class Item:
    """One generated program plus its answer key."""

    id: str
    template: str
    rung: int                    # iterations; the length knob
    source: str
    start: Machine
    key_output: list[int] = field(default_factory=list)
    key_cpu: dict = field(default_factory=dict)
    key_steps: int = 0


def make_item(rng: random.Random, template: str, rung: int, index: int) -> Item:
    """Generate one program and run it in the emulator for the answer key.

    Degenerate outputs (a few values repeated, as when an AND-heavy opcode
    table pins the value) would be guessable and are regenerated.
    """
    for _ in range(MAX_TRIES):
        image, source = TEMPLATES[template](rng, rung)
        start = Machine(Memory(image))
        m = start.copy()
        steps = m.run(max_steps=100_000)
        assert m.halted, f"{template} n={rung} did not halt"
        output = list(m.mem.output)
        if len(set(output)) >= min(len(output), max(2, len(output) // 4)):
            break
    else:
        raise RuntimeError(f"{template} n={rung}: no non-degenerate program "
                           f"in {MAX_TRIES} tries")
    return Item(id=f"{template}-{rung}-{index}", template=template, rung=rung,
                source=source, start=start, key_output=output,
                key_cpu=m.state(), key_steps=steps)


def make_items(rungs: list[int], per_rung: int, seed: int,
               program: str = "mix") -> list[Item]:
    rng = random.Random(seed)
    items = []
    for rung in rungs:
        for i in range(per_rung):
            group = GROUPS.get(program)
            template = group[i % len(group)] if group else program
            items.append(make_item(rng, template, rung, i))
    return items


# -- the ask ----------------------------------------------------------------

TASK = """
## The ask

Execute the program, starting from the current state, instruction after
instruction until a BRK halts the machine. Keep track of every register,
flag and memory byte yourself as you go; you only see the starting state.

Then report the result:

- `output`: every byte written to 0xF001, in the order written, each as
  "HH". Every write counts, including repeats of the same value.
- `cpu`: the complete CPU state after the BRK, every field.
- `steps`: how many instructions you executed, counting the BRK.
"""


class WholeAnswer(BaseModel):
    output: list[str]
    cpu: Cpu
    steps: int


# -- grading ----------------------------------------------------------------

def _byte(text: str) -> int | None:
    try:
        value = int(str(text).strip().removeprefix("0x"), 16)
    except ValueError:
        return None
    return value if 0 <= value <= 0xFF else None


def grade(item: Item, answer: WholeAnswer) -> dict:
    """Exact output and exact final state; plus a partial-credit prefix.

    `output_prefix` counts how many leading output bytes are right - the
    iteration where the model's execution first went wrong, more or less,
    since each byte is the checksum after one more data byte.
    """
    got = [_byte(b) for b in answer.output]
    want = item.key_output
    prefix = 0
    for mine, theirs in zip(got, want):
        if mine != theirs:
            break
        prefix += 1

    claimed = Machine(Memory())
    cpu_ok = True
    try:
        claimed.load_state(answer.cpu.model_dump())
        claimed_state = claimed.state()
    except (ValueError, KeyError):
        cpu_ok = False
        claimed_state = None
    if cpu_ok:
        cpu_ok = claimed_state == item.key_cpu

    output_ok = got == want
    return {
        "solved": output_ok and cpu_ok,
        "output_ok": output_ok,
        "cpu_ok": cpu_ok,
        "output_prefix": prefix,
        "output_len": len(want),
        "steps_claimed": answer.steps,
        "steps_true": item.key_steps,
        "claimed_output": [f"{b:02X}" if b is not None else str(t)
                           for b, t in zip(got, answer.output)],
        "claimed_cpu": claimed_state,
    }


# -- backends that need no API ----------------------------------------------

class OracleWhole:
    """The emulator answering: must solve every item."""

    name = "oracle"

    def step(self, machine: Machine):
        from .backends import StepResult
        m = machine.copy()
        steps = m.run(max_steps=100_000)
        return StepResult(delta=WholeAnswer(
            output=[f"{b:02X}" for b in m.mem.output],
            cpu=Cpu(**m.state()), steps=steps))


class FlakyWhole:
    """The oracle with one output byte or one flag corrupted at random."""

    name = "flaky"

    def __init__(self, error_rate: float = 0.5, seed: int = 0):
        self.error_rate = error_rate
        self._rng = random.Random(seed)

    def step(self, machine: Machine):
        result = OracleWhole().step(machine)
        if self._rng.random() < self.error_rate:
            answer = result.delta
            if answer.output and self._rng.random() < 0.5:
                i = self._rng.randrange(len(answer.output))
                answer.output[i] = f"{(int(answer.output[i], 16) ^ 1):02X}"
            else:
                answer.cpu.flags.c ^= 1
        return result


# -- the run ----------------------------------------------------------------

def _provenance() -> dict:
    """What produced this run, so results from different code never mix."""
    from spec.render import render
    prompt = render() + TASK
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parent.parent
                                ).stdout.strip() or None
    except OSError:
        commit = None
    return {"commit": commit,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16]}


def ask(backend, item: Item, retries: int = 3) -> dict:
    record = {"id": item.id, "template": item.template, "rung": item.rung,
              "steps_true": item.key_steps, "source": item.source,
              "key_output": " ".join(f"{b:02X}" for b in item.key_output)}
    t0 = time.perf_counter()
    result, usage_total, cost = None, {}, 0.0
    for attempt in range(retries):
        result = backend.step(item.start)
        for key, value in (result.usage or {}).items():
            if key == "cost":
                cost += value or 0
            else:
                usage_total[key] = usage_total.get(key, 0) + (value or 0)
        if result.delta is not None:
            break
        record[f"error_{attempt}"] = result.error
        if attempt + 1 < retries:
            time.sleep(min(30, 5 * (attempt + 1)))   # rate limits, provider hiccups
    record["ms"] = int((time.perf_counter() - t0) * 1000)
    if usage_total:
        record["usage"] = usage_total
    if cost:
        record["cost"] = cost
    if result is None or result.delta is None:
        record.update({"answered": False, "solved": False, "output_prefix": 0,
                       "output_len": len(item.key_output)})
        return record
    record["answered"] = True
    record.update(grade(item, result.delta))
    return record


def summarise(records: list[dict], rungs: list[int]) -> dict:
    per_rung = {}
    for rung in rungs:
        rs = [r for r in records if r["rung"] == rung]
        if not rs:
            continue
        per_rung[str(rung)] = {
            "items": len(rs),
            "steps": round(sum(r["steps_true"] for r in rs) / len(rs)),
            "solved": sum(r["solved"] for r in rs),
            "unanswered": sum(not r["answered"] for r in rs),
            "mean_output_prefix": round(
                sum(r["output_prefix"] / r["output_len"] for r in rs) / len(rs), 3),
        }
    return per_rung


def run(backend, rungs: list[int], per_rung: int, seed: int, out_dir: Path,
        concurrency: int = 2, program: str = "mix") -> dict:
    items = make_items(rungs, per_rung, seed, program)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"mode": "whole", "backend": backend.name, "program": program,
            "rungs": rungs, "per_rung": per_rung, "seed": seed,
            **_provenance(), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2),
                                       encoding="utf-8")
    print(f"whole-program exam: {len(items)} programs ({program}), "
          f"rungs {rungs} iterations, {backend.name}", flush=True)

    records = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool, \
            (out_dir / "items.jsonl").open("w", encoding="utf-8") as log:
        futures = [pool.submit(ask, backend, item) for item in items]
        for item, future in zip(items, futures):
            record = future.result()
            records.append(record)
            log.write(json.dumps(record) + "\n")
            log.flush()
            verdict = ("SOLVED" if record["solved"]
                       else "no answer" if not record["answered"]
                       else f"wrong ({record['output_prefix']}/"
                            f"{record['output_len']} bytes right"
                            f"{', cpu wrong' if not record.get('cpu_ok') else ''})")
            took = f"{record['ms'] / 1000:.0f}s"
            thought = (record.get("usage") or {}).get("reasoning")
            if thought is not None:
                took += f" think {thought}tok"
            print(f"  {item.id:14} {item.key_steps:4} steps  {verdict:32} "
                  f"{took:>5}  claimed {record.get('steps_claimed', '-')} steps",
                  flush=True)

    per_template = {}
    for name in sorted({r["template"] for r in records}):
        rs = [r for r in records if r["template"] == name]
        per_template[name] = {"items": len(rs),
                              "solved": sum(r["solved"] for r in rs)}
    report = {**meta, "per_rung": summarise(records, rungs),
              "per_template": per_template,
              "solved": sum(r["solved"] for r in records),
              "items": len(records),
              "cost": round(sum(r.get("cost", 0) for r in records), 4) or None}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2),
                                         encoding="utf-8")
    return report


def table(report: dict) -> str:
    lines = [f"{'iters':>5} {'steps':>6} {'solved':>8} {'avg bytes right':>16}"]
    for rung, s in report["per_rung"].items():
        lines.append(f"{rung:>5} {s['steps']:6} {s['solved']:>3}/{s['items']:<4} "
                     f"{s['mean_output_prefix'] * 100:15.0f}%")
    if len(report.get("per_template", {})) > 1:
        lines.append("by template: " + ", ".join(
            f"{name} {t['solved']}/{t['items']}"
            for name, t in report["per_template"].items()))
    lines.append(f"total solved {report['solved']}/{report['items']}"
                 + (f"   cost ${report['cost']:.2f}" if report.get("cost") else ""))
    return "\n".join(lines)


def main() -> int:
    from spec.render import render

    from .backends import ClaudeBackend, OpenRouterBackend
    from .env import load_env

    load_env()
    parser = argparse.ArgumentParser(prog="runner.whole")
    parser.add_argument("--backend", default="oracle",
                        choices=["oracle", "flaky", "claude", "openrouter"])
    parser.add_argument("--model", default="claude-opus-5")
    parser.add_argument("--effort", default=None,
                        choices=["none", "minimal", "low", "medium", "high", "xhigh",
                                 "max"])
    parser.add_argument("--program", default="mix",
                        choices=[*GROUPS, *TEMPLATES],
                        help="template; mix rotates carry, stack and chase; "
                             "selfmod rotates selfmod1-3")
    parser.add_argument("--rungs", default="2,4,8,16",
                        help="iterations per program (the length knob)")
    parser.add_argument("--per-rung", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1,
                        help="same seed = same programs; change it for fresh ones")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=32000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    rungs = [int(r) for r in args.rungs.split(",")]
    if any(not 1 <= r <= 100 for r in rungs):
        parser.error("rungs must be 1..100 iterations (the stack template "
                     "keeps one byte per iteration on a 256-byte stack)")

    common = dict(task=TASK, schema=WholeAnswer, max_tokens=args.max_tokens,
                  timeout=1800.0)
    if args.backend == "oracle":
        backend = OracleWhole()
    elif args.backend == "flaky":
        backend = FlakyWhole(seed=args.seed)
    elif args.backend == "openrouter":
        if "/" not in args.model:
            parser.error("--backend openrouter needs a full slug, "
                         "e.g. --model openai/gpt-6-astra")
        backend = OpenRouterBackend(render(), model=args.model,
                                    effort=args.effort, **common)
    else:
        backend = ClaudeBackend(render(), model=args.model,
                                effort=args.effort, **common)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = args.out or Path("results") / f"{stamp}-whole-{backend.name}"
    report = run(backend, rungs, args.per_rung, args.seed, out_dir,
                 concurrency=args.concurrency, program=args.program)
    print(f"logs: {out_dir}\n\n{table(report)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
