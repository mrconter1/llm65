"""Source of truth for the llm65 machine.

`isa` depends on nothing else in the project. The emulator, the assembler and
the spec renderer all read from here, and never from each other. That is what
guarantees the document the model reads and the machine that grades it are
describing the same computer.
"""

from .modes import (ABS, ABSX, ABSY, ACC, IMM, IMP, IND, INDX, INDY, REL, ZP,
                    ZPX, ZPY, Mode, effective_address, signed)
from .ops import OPS, Op
from .table import CANONICAL, GROUPS, ISA, UnknownOpcode
from .variant import make_variant

__all__ = [
    "ABS", "ABSX", "ABSY", "ACC", "IMM", "IMP", "IND", "INDX", "INDY", "REL",
    "ZP", "ZPX", "ZPY", "Mode", "effective_address", "signed",
    "OPS", "Op",
    "CANONICAL", "GROUPS", "ISA", "UnknownOpcode",
    "make_variant",
]
