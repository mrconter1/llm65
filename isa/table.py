"""The opcode table, and the ISA object that everything else consumes.

The bytes below are the real MOS 6502 encodings. That is deliberate: the
canonical variant has to be the one the model has memorised, because the
whole memorisation experiment is a comparison against a permuted variant.
Novelty comes from variant.py, never from here.

An ISA variant is just another `ISA` instance with a different `table` and
different display names, so both the emulator and the spec renderer work on
variants for free.
"""

from dataclasses import dataclass, field

from .modes import (ABS, ABSX, ABSY, ACC, ALL as ALL_MODES, IMM, IMP, IND,
                    INDX, INDY, REL, ZP, ZPX, ZPY, Mode)
from .ops import OPS, Op

#: Display order for addressing modes within one mnemonic's row.
MODE_ORDER = {mode.name: index for index, mode in enumerate(ALL_MODES)}

#: byte -> (canonical mnemonic, mode)
CANONICAL_TABLE: dict[int, tuple[str, Mode]] = {
    # loads
    0xA9: ("LDA", IMM),  0xA5: ("LDA", ZP),   0xB5: ("LDA", ZPX),
    0xAD: ("LDA", ABS),  0xBD: ("LDA", ABSX), 0xB9: ("LDA", ABSY),
    0xA1: ("LDA", INDX), 0xB1: ("LDA", INDY),
    0xA2: ("LDX", IMM),  0xA6: ("LDX", ZP),   0xB6: ("LDX", ZPY),
    0xAE: ("LDX", ABS),  0xBE: ("LDX", ABSY),
    0xA0: ("LDY", IMM),  0xA4: ("LDY", ZP),   0xB4: ("LDY", ZPX),
    0xAC: ("LDY", ABS),  0xBC: ("LDY", ABSX),

    # stores
    0x85: ("STA", ZP),   0x95: ("STA", ZPX),  0x8D: ("STA", ABS),
    0x9D: ("STA", ABSX), 0x99: ("STA", ABSY),
    0x81: ("STA", INDX), 0x91: ("STA", INDY),
    0x86: ("STX", ZP),   0x96: ("STX", ZPY),  0x8E: ("STX", ABS),
    0x84: ("STY", ZP),   0x94: ("STY", ZPX),  0x8C: ("STY", ABS),

    # arithmetic
    0x69: ("ADC", IMM),  0x65: ("ADC", ZP),   0x75: ("ADC", ZPX),
    0x6D: ("ADC", ABS),  0x7D: ("ADC", ABSX), 0x79: ("ADC", ABSY),
    0x61: ("ADC", INDX), 0x71: ("ADC", INDY),
    0xE9: ("SBC", IMM),  0xE5: ("SBC", ZP),   0xF5: ("SBC", ZPX),
    0xED: ("SBC", ABS),  0xFD: ("SBC", ABSX), 0xF9: ("SBC", ABSY),
    0xE1: ("SBC", INDX), 0xF1: ("SBC", INDY),
    0xC9: ("CMP", IMM),  0xC5: ("CMP", ZP),   0xD5: ("CMP", ZPX),
    0xCD: ("CMP", ABS),  0xDD: ("CMP", ABSX), 0xD9: ("CMP", ABSY),
    0xC1: ("CMP", INDX), 0xD1: ("CMP", INDY),
    0xE0: ("CPX", IMM),  0xE4: ("CPX", ZP),   0xEC: ("CPX", ABS),
    0xC0: ("CPY", IMM),  0xC4: ("CPY", ZP),   0xCC: ("CPY", ABS),

    # logic
    0x29: ("AND", IMM),  0x25: ("AND", ZP),   0x35: ("AND", ZPX),
    0x2D: ("AND", ABS),  0x3D: ("AND", ABSX), 0x39: ("AND", ABSY),
    0x21: ("AND", INDX), 0x31: ("AND", INDY),
    0x09: ("ORA", IMM),  0x05: ("ORA", ZP),   0x15: ("ORA", ZPX),
    0x0D: ("ORA", ABS),  0x1D: ("ORA", ABSX), 0x19: ("ORA", ABSY),
    0x01: ("ORA", INDX), 0x11: ("ORA", INDY),
    0x49: ("EOR", IMM),  0x45: ("EOR", ZP),   0x55: ("EOR", ZPX),
    0x4D: ("EOR", ABS),  0x5D: ("EOR", ABSX), 0x59: ("EOR", ABSY),
    0x41: ("EOR", INDX), 0x51: ("EOR", INDY),
    0x24: ("BIT", ZP),   0x2C: ("BIT", ABS),

    # read-modify-write
    0xE6: ("INC", ZP),   0xF6: ("INC", ZPX),
    0xEE: ("INC", ABS),  0xFE: ("INC", ABSX),
    0xC6: ("DEC", ZP),   0xD6: ("DEC", ZPX),
    0xCE: ("DEC", ABS),  0xDE: ("DEC", ABSX),
    0x0A: ("ASL", ACC),  0x06: ("ASL", ZP),   0x16: ("ASL", ZPX),
    0x0E: ("ASL", ABS),  0x1E: ("ASL", ABSX),
    0x4A: ("LSR", ACC),  0x46: ("LSR", ZP),   0x56: ("LSR", ZPX),
    0x4E: ("LSR", ABS),  0x5E: ("LSR", ABSX),
    0x2A: ("ROL", ACC),  0x26: ("ROL", ZP),   0x36: ("ROL", ZPX),
    0x2E: ("ROL", ABS),  0x3E: ("ROL", ABSX),
    0x6A: ("ROR", ACC),  0x66: ("ROR", ZP),   0x76: ("ROR", ZPX),
    0x6E: ("ROR", ABS),  0x7E: ("ROR", ABSX),

    # register inc/dec and transfers
    0xE8: ("INX", IMP),  0xC8: ("INY", IMP),
    0xCA: ("DEX", IMP),  0x88: ("DEY", IMP),
    0xAA: ("TAX", IMP),  0xA8: ("TAY", IMP),
    0x8A: ("TXA", IMP),  0x98: ("TYA", IMP),
    0xBA: ("TSX", IMP),  0x9A: ("TXS", IMP),

    # branches
    0xF0: ("BEQ", REL),  0xD0: ("BNE", REL),
    0x90: ("BCC", REL),  0xB0: ("BCS", REL),
    0x30: ("BMI", REL),  0x10: ("BPL", REL),
    0x50: ("BVC", REL),  0x70: ("BVS", REL),

    # control and stack
    0x4C: ("JMP", ABS),  0x6C: ("JMP", IND),
    0x20: ("JSR", ABS),  0x60: ("RTS", IMP),
    0x00: ("BRK", IMP),  0xEA: ("NOP", IMP),
    0x48: ("PHA", IMP),  0x68: ("PLA", IMP),
    0x18: ("CLC", IMP),  0x38: ("SEC", IMP),  0xB8: ("CLV", IMP),
}

#: Print order for the instruction table. Keyed on canonical mnemonics so a
#: renamed variant still groups sensibly.
GROUPS: list[tuple[str, list[str]]] = [
    ("loads and stores", ["LDA", "LDX", "LDY", "STA", "STX", "STY"]),
    ("registers", ["INX", "INY", "DEX", "DEY", "TAX", "TAY", "TXA", "TYA",
                   "TSX", "TXS"]),
    ("arithmetic", ["ADC", "SBC", "CMP", "CPX", "CPY"]),
    ("logic", ["AND", "ORA", "EOR", "BIT"]),
    ("shift and rotate", ["ASL", "LSR", "ROL", "ROR", "INC", "DEC"]),
    ("branches", ["BEQ", "BNE", "BCC", "BCS", "BMI", "BPL", "BVC", "BVS"]),
    ("control and stack", ["JMP", "JSR", "RTS", "BRK", "NOP", "PHA", "PLA",
                           "CLC", "SEC", "CLV"]),
]


class UnknownOpcode(Exception):
    """Raised when a byte has no entry in the active ISA's table."""

    def __init__(self, byte: int, pc: int):
        self.byte, self.pc = byte, pc
        super().__init__(f"unknown opcode 0x{byte:02X} at 0x{pc:04X}")


@dataclass(frozen=True)
class ISA:
    """A complete machine definition: encoding plus semantics plus names.

    `names` maps a canonical mnemonic to its display name. For the canonical
    ISA that is the identity; a permuted variant supplies renamed ones.
    """

    name: str
    table: dict[int, tuple[str, Mode]]
    names: dict[str, str] = field(default_factory=dict)

    def display(self, canonical: str) -> str:
        return self.names.get(canonical, canonical)

    def decode(self, byte: int, pc: int = 0) -> tuple[Op, Mode]:
        entry = self.table.get(byte)
        if entry is None:
            raise UnknownOpcode(byte, pc)
        canonical, mode = entry
        return OPS[canonical], mode

    def encodings_for(self, canonical: str) -> list[tuple[int, Mode]]:
        """Every (byte, mode) pair for one mnemonic, in addressing-mode order.

        Sorted by mode rather than by opcode byte so the column reads
        imm, zp, zp,X, abs, abs,X ... regardless of how the bytes fall. A
        permuted variant then prints in the same shape as the canonical one.
        """
        pairs = [(byte, mode) for byte, (mnem, mode) in self.table.items()
                 if mnem == canonical]
        return sorted(pairs, key=lambda pair: MODE_ORDER[pair[1].name])

    def mnemonics(self) -> list[str]:
        """Canonical mnemonics present in this ISA, in GROUPS order."""
        present = {mnem for mnem, _ in self.table.values()}
        ordered = [m for _, group in GROUPS for m in group if m in present]
        leftover = sorted(present - set(ordered))
        return ordered + leftover

    def modes_used(self) -> list[Mode]:
        """Modes present in this ISA, in canonical display order."""
        present = {mode.name for _, mode in self.table.values()}
        return [mode for mode in ALL_MODES if mode.name in present]


CANONICAL = ISA(name="canonical", table=CANONICAL_TABLE)
