"""Permuted ISA variants: the same machine with a scrambled encoding.

A variant keeps every instruction's semantics, addressing modes and flag
behaviour, but moves every opcode to a different byte and renames every
mnemonic. A model executing the canonical 6502 can lean on what it has
memorised; under a variant only the instruction table in the spec is any
help. The accuracy gap between the two is the memorisation measurement.

Rules of the permutation, all seeded so a variant is reproducible:

  * BRK stays at 0x00, so unwritten memory (which reads 0x00) still halts
    the machine instead of executing something arbitrary. Its name is
    scrambled like every other.
  * No other opcode keeps its canonical byte.
  * Names are three capital letters, unique, and never a real 6502
    mnemonic (official or not commonly used), so no name points back to
    its canonical meaning or to another instruction's.

This module only permutes. Re-encoding a hand-written canonical program into
a variant is a separate job (opcode bytes and data bytes are indistinguishable
without executing), and generators such as runner.chaos simply generate
natively in the variant instead.
"""

from __future__ import annotations

import random
import string

from .table import CANONICAL, ISA

#: Every 6502 mnemonic, official and the common undocumented ones, so a
#: scrambled name can never be mistaken for a real instruction.
REAL_MNEMONICS = {
    "ADC", "AND", "ASL", "BCC", "BCS", "BEQ", "BIT", "BMI", "BNE", "BPL",
    "BRK", "BVC", "BVS", "CLC", "CLD", "CLI", "CLV", "CMP", "CPX", "CPY",
    "DEC", "DEX", "DEY", "EOR", "INC", "INX", "INY", "JMP", "JSR", "LDA",
    "LDX", "LDY", "LSR", "NOP", "ORA", "PHA", "PHP", "PLA", "PLP", "ROL",
    "ROR", "RTI", "RTS", "SBC", "SEC", "SED", "SEI", "STA", "STX", "STY",
    "TAX", "TAY", "TSX", "TXA", "TXS", "TYA",
    # common undocumented opcodes
    "ALR", "ANC", "ARR", "AXS", "DCP", "ISC", "LAS", "LAX", "RLA", "RRA",
    "SAX", "SLO", "SRE", "SHX", "SHY", "TAS", "XAA", "KIL", "JAM", "SBX",
    "DCM", "INS", "ASO", "LSE", "AXA", "SAY", "XAS",
}


def make_variant(seed: int) -> ISA:
    """A reproducible scrambled ISA. Same seed, same variant."""
    rng = random.Random(f"llm65-variant-{seed}")
    canonical = CANONICAL.table
    opcodes = sorted(b for b in canonical if b != 0x00)

    # a derangement into 0x01..0xFF: every opcode moves
    while True:
        new = rng.sample(range(0x01, 0x100), len(opcodes))
        if all(n != o for n, o in zip(new, opcodes)):
            break
    table = {0x00: canonical[0x00]}
    table.update({n: canonical[o] for n, o in zip(new, opcodes)})

    mnemonics = sorted({m for m, _ in canonical.values()})
    names: dict[str, str] = {}
    used: set[str] = set()
    for mnemonic in mnemonics:
        while True:
            name = "".join(rng.choice(string.ascii_uppercase) for _ in range(3))
            if name not in REAL_MNEMONICS and name not in used:
                break
        names[mnemonic] = name
        used.add(name)
    return ISA(name=f"variant-{seed}", table=table, names=names)
