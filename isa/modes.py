"""Addressing modes.

A mode says two things: how many operand bytes follow the opcode, and how
those bytes turn into either an immediate value or an effective address.
Nothing in this module knows what any instruction *does* - that lives in
ops.py. Keeping them apart is what lets one opcode table drive both the
emulator and the rendered spec.

The `note` field is prose that the spec renderer lifts verbatim into the
rules section. If a mode has a rule the model must be told about (wrapping,
page crossing), it belongs there and nowhere else.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Mode:
    name: str            # internal id, stable across ISA variants
    notation: str        # how it prints in the instruction table
    operand_bytes: int   # bytes following the opcode: 0, 1 or 2
    note: str = ""       # rule text for the spec, if this mode needs one

    def __repr__(self) -> str:  # keeps test failures readable
        return f"<Mode {self.name}>"


IMP = Mode("imp", "", 0)
ACC = Mode("acc", "A", 0)

IMM = Mode("imm", "imm", 1,
           "imm: the operand byte is the value itself, not an address.")

ZP = Mode("zp", "zp", 1,
          "zp: 1-byte operand, addresses 0x0000-0x00FF only.")

ZPX = Mode("zpx", "zp,X", 1,
           "zp,X: address = (operand + X) AND 0xFF. This WRAPS inside page "
           "zero, so operand 0xF0 with X=0x20 addresses 0x0010, not 0x0110.")

ZPY = Mode("zpy", "zp,Y", 1,
           "zp,Y: address = (operand + Y) AND 0xFF. Wraps inside page zero, "
           "exactly like zp,X but indexed by Y.")

ABS = Mode("abs", "abs", 2,
           'abs: 2-byte operand, low byte first ("18 06" = 0x0618).')

ABSX = Mode("absx", "abs,X", 2,
            "abs,X: address = operand + X. Does NOT wrap at a page boundary; "
            "it may carry into the high byte.")

ABSY = Mode("absy", "abs,Y", 2,
            "abs,Y: address = operand + Y. Does NOT wrap at a page boundary.")

IND = Mode("ind", "(abs)", 2,
           "(abs): read two bytes at [operand] and [operand + 1] (low,high); "
           "that pair is the jump target. The high byte comes from the SAME "
           "page as the low byte, so an operand of 0x10FF takes its high byte "
           "from 0x1000, not from 0x1100.")

INDX = Mode("indx", "(zp,X)", 1,
            "(zp,X): pointer = (operand + X) AND 0xFF, wrapping inside page "
            "zero. Read two bytes at [pointer] and [(pointer + 1) AND 0xFF] "
            "(low,high); that pair is the effective address. The index is "
            "applied BEFORE the pointer is followed.")

INDY = Mode("indy", "(zp),Y", 1,
            "(zp),Y: read two bytes at [operand] and [(operand + 1) AND 0xFF] "
            "(low,high) to form a base address - note the pointer's high byte "
            "wraps inside page zero. Effective address = base + Y, which may "
            "carry past a page boundary.")

REL = Mode("rel", "rel", 1,
           "rel: signed offset (-128..127) added to pc AFTER the 2-byte "
           "branch instruction has been fully fetched.")

#: Canonical order, used for display and for stable variant generation.
ALL = [IMP, ACC, IMM, ZP, ZPX, ZPY, ABS, ABSX, ABSY, IND, INDX, INDY, REL]


def signed(byte: int) -> int:
    """Interpret a byte as a two's-complement signed value."""
    return byte - 0x100 if byte & 0x80 else byte


def effective_address(mode: Mode, operand: int, m) -> int:
    """Resolve a memory mode to a 16-bit effective address.

    `m` is the Machine, used only for the index registers and (for (zp),Y)
    for the pointer fetch.
    """
    if mode is ZP:
        return operand
    if mode is ZPX:
        return (operand + m.x) & 0xFF
    if mode is ZPY:
        return (operand + m.y) & 0xFF
    if mode is ABS:
        return operand
    if mode is ABSX:
        return (operand + m.x) & 0xFFFF
    if mode is ABSY:
        return (operand + m.y) & 0xFFFF
    if mode is INDX:
        pointer = (operand + m.x) & 0xFF
        lo = m.mem.read(pointer)
        hi = m.mem.read((pointer + 1) & 0xFF)
        return (hi << 8) | lo
    if mode is INDY:
        lo = m.mem.read(operand)
        hi = m.mem.read((operand + 1) & 0xFF)
        return (((hi << 8) | lo) + m.y) & 0xFFFF
    if mode is IND:
        # Faithful to the hardware bug: the pointer's high byte is fetched
        # from the same page as its low byte, so it never crosses.
        lo = m.mem.read(operand)
        hi = m.mem.read((operand & 0xFF00) | ((operand + 1) & 0xFF))
        return (hi << 8) | lo
    raise ValueError(f"{mode.name} does not resolve to an address")
