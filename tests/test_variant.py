"""Scrambled instruction sets (isa/variant.py), checked without an API.

py65 only knows the canonical 6502, so it cannot vouch for a variant. This
is the variant's own correctness story: every scrambled opcode, executed
from random states, must do exactly what its canonical twin does - same
registers, flags and memory. Beyond that: the permutation is a reproducible
derangement with BRK kept at 0x00, the names are unique and never a real
mnemonic, the rendered spec names no canonical mnemonic anywhere, and chaos
mode generates and grades natively in a variant.

    python tests/test_variant.py
"""

from __future__ import annotations

import random
import re

from emulator import Machine, Memory
from isa import CANONICAL, IMP, ACC, IMM, REL, ABS, IND, effective_address
from isa.variant import REAL_MNEMONICS, make_variant
from runner.chaos import OracleChaos, ask, make_items
from spec.render import render

CODE = 0x0600
DATA = 0x1000
TRIALS = 150


def test_permutation() -> None:
    for seed in range(20):
        v = make_variant(seed)
        assert len(v.table) == len(CANONICAL.table) == 144
        assert v.table[0x00] == CANONICAL.table[0x00]          # BRK stays put
        canonical_byte = {entry: b for b, entry in CANONICAL.table.items()}
        for byte, entry in v.table.items():
            if byte != 0x00:
                assert canonical_byte[entry] != byte, f"{entry} kept its byte"
        assert sorted(v.table.values(), key=str) == \
            sorted(CANONICAL.table.values(), key=str)        # same instructions
        names = list(v.names.values())
        assert len(names) == len(set(names)) == 49
        assert not set(names) & REAL_MNEMONICS
        assert all(re.fullmatch(r"[A-Z]{3}", n) for n in names)
    assert make_variant(3).table == make_variant(3).table
    assert make_variant(3).table != make_variant(4).table


def _operands(rng: random.Random, mode) -> list[int]:
    if mode in (IMP, ACC):
        return []
    if mode is IMM or mode is REL or mode.operand_bytes == 1:
        return [rng.randrange(256)]
    base = DATA + rng.randrange(0x100)                      # abs, abs,X/Y, (abs)
    return [base & 0xFF, base >> 8]


def test_equivalence() -> int:
    """Each variant opcode against its canonical twin from random states."""
    checked = 0
    for seed in (1, 2, 3):
        v = make_variant(seed)
        canonical_byte = {entry: b for b, entry in CANONICAL.table.items()}
        rng = random.Random(seed)
        for vbyte, entry in sorted(v.table.items()):
            cbyte = canonical_byte[entry]
            _, mode = entry
            for _ in range(TRIALS):
                memory = {a: rng.randrange(256) for a in range(0x0000, 0x0200)}
                memory.update({a: rng.randrange(256) for a in range(DATA, DATA + 0x200)})
                operands = _operands(rng, mode)
                regs = dict(pc=CODE, a=rng.randrange(256), x=rng.randrange(256),
                            y=rng.randrange(256), sp=rng.randrange(256),
                            n=rng.randrange(2), z=rng.randrange(2),
                            c=rng.randrange(2), v=rng.randrange(2))
                mv = Machine(Memory({**memory, CODE: vbyte,
                                     **{CODE + 1 + i: b for i, b in enumerate(operands)}}), **regs)
                mc = Machine(Memory({**memory, CODE: cbyte,
                                     **{CODE + 1 + i: b for i, b in enumerate(operands)}}), **regs)
                # an access to the opcode byte itself would differ by design
                if mode not in (IMP, ACC, IMM, REL) and mode is not ABS:
                    operand = operands[0] | (operands[1] << 8 if len(operands) > 1 else 0)
                    try:
                        if effective_address(mode, operand, mc) == CODE:
                            continue
                    except ValueError:
                        pass
                if mode is ABS and (operands[0] | operands[1] << 8) == CODE:
                    continue
                mv.step(v)
                mc.step(CANONICAL)
                assert mv.state() == mc.state(), (v.name, hex(vbyte), entry)
                vm, cm = mv.mem.items(), mc.mem.items()
                vm.pop(CODE), cm.pop(CODE)
                assert vm == cm, (v.name, hex(vbyte), entry)
                assert mv.mem.output == mc.mem.output
                checked += 1
    return checked


def test_spec_names_nothing_canonical() -> None:
    canonical_names = {m for m, _ in CANONICAL.table.values()}
    for seed in range(10):
        v = make_variant(seed)
        text = render(v)
        # "AND" also appears as the boolean operator in the docs and rules
        leaks = [m for m in canonical_names - {"AND"}
                 if re.search(r"\b" + m + r"\b", text)]
        assert not leaks, (v.name, leaks)
        for name in v.names.values():
            assert re.search(r"^" + name + r"\b", text, re.M), name
        for byte in v.table:
            assert f"{byte:02X}" in text
    assert "LDA" in render(CANONICAL) and "JSR:" in render(CANONICAL)


def test_chaos_in_a_variant() -> None:
    v = make_variant(1)
    items = make_items([30, 120], per_rung=3, seed=4, isa=v)
    for item in items:
        record = ask(OracleChaos(v), item)
        assert record["solved"] and record["half_exact"], record["id"]
        # under the canonical decoder the same image goes wrong quickly:
        # the program really is written in the variant's encoding
        m = Machine(Memory(item.image))
        diverged = False
        mv = Machine(Memory(item.image))
        for _ in range(item.rung):
            try:
                m.step(CANONICAL)
            except Exception:
                diverged = True
                break
            mv.step(v)
            if m.state() != mv.state():
                diverged = True
                break
        assert diverged, item.id
        assert item.keys[-1].last_instruction.split()[0] in v.names.values()


if __name__ == "__main__":
    test_permutation()
    n = test_equivalence()
    print(f"every variant opcode matches its canonical twin ({n} random-state steps, 3 variants)")
    test_spec_names_nothing_canonical()
    test_chaos_in_a_variant()
    print("variants: permutation, equivalence, spec and chaos generation check out")
