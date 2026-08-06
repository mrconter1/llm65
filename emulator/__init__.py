"""Reference machine for llm65.

Reads `isa` for its definition, and nothing else. In particular it never
imports `spec` - the document and the machine that grades against it must
share only their source of truth.
"""

from .machine import RESET_PC, RESET_SP, Machine
from .memory import OUTPUT_PORT, STACK_PAGE, Memory

__all__ = ["Machine", "Memory", "OUTPUT_PORT", "STACK_PAGE",
           "RESET_PC", "RESET_SP"]
