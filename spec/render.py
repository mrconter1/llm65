"""Render an ISA to the markdown the model reads.

This module imports `isa` and nothing else from the project. It must never
import `emulator`: the spec and the reference machine are two independent
readings of one source, and that independence is the only reason a
disagreement between them is meaningful.

Output is the static prefix of every prompt. State is appended by `runner`,
never here, so this text stays byte-identical across a whole run and caches
cleanly.

    python -m spec.render > spec.md
"""

from __future__ import annotations

import re
import sys
import textwrap
from pathlib import Path

from isa import CANONICAL, GROUPS, ISA, OPS

TEMPLATE = Path(__file__).with_name("rules.md.tmpl")

#: Mnemonics the rules text names. Under a variant they are renamed in the
#: rules too, or the prose would hand over the scrambled mapping. ("AND"
#: is left alone: in the rules it is the boolean operator, not the opcode.)
RULE_MNEMONICS = ["JSR", "RTS", "BRK", "BIT", "ADC", "SBC", "CMP", "CPX",
                  "CPY"]

def encoding_cell(byte: int, mode) -> str:
    """One encoding, e.g. "A9 imm(2)", "E8(1)", "0A A(1)"."""
    size = 1 + mode.operand_bytes
    if mode.notation:
        return f"{byte:02X} {mode.notation}({size})"
    return f"{byte:02X}({size})"


def render_instructions(isa: ISA = CANONICAL) -> str:
    """One row per mnemonic: name, meaning, flags, then the encodings.

    The encoding list is last because it is the only variable-length field.
    Putting it first would force every row to pad out to the width of LDA's
    seven addressing modes, which costs a lot of dead space for nothing.
    Column widths are measured from the content so nothing can ever collide.
    """
    present = set(isa.mnemonics())
    rows: list[tuple[str, str, str, str] | None] = []

    for index, (_, group) in enumerate(GROUPS):
        members = [m for m in group if m in present]
        if not members:
            continue
        if index:
            rows.append(None)  # blank line between groups
        for canonical in members:
            op = OPS[canonical]
            rows.append((
                isa.display(canonical),
                op.doc,
                op.flags,
                "  ".join(encoding_cell(byte, mode)
                          for byte, mode in isa.encodings_for(canonical)),
            ))

    filled = [row for row in rows if row]
    name_w = max(len(row[0]) for row in filled) + 2
    doc_w = max(len(row[1]) for row in filled) + 2
    flag_w = max(len(row[2]) for row in filled) + 2

    lines = []
    for row in rows:
        if row is None:
            lines.append("")
            continue
        name, doc, flags, encodings = row
        lines.append(f"{name:<{name_w}}{doc:<{doc_w}}{flags:<{flag_w}}{encodings}")
    return "\n".join(lines)


def render_addressing(isa: ISA = CANONICAL) -> str:
    """The mode rules, indented to sit inside the template's code block."""
    notes = [mode.note for mode in isa.modes_used() if mode.note]
    wrapped = []
    for note in notes:
        wrapped.append(textwrap.fill(
            note, width=72,
            initial_indent="        ", subsequent_indent="            ",
        ))
    return "\n".join(wrapped)


def render(isa: ISA = CANONICAL) -> str:
    text = TEMPLATE.read_text(encoding="utf-8")
    if isa.names:
        for mnemonic in RULE_MNEMONICS:
            text = re.sub(r"\b" + mnemonic + r"\b", isa.display(mnemonic), text)
    text = text.replace("{{ADDRESSING}}", render_addressing(isa))
    text = text.replace("{{INSTRUCTIONS}}", render_instructions(isa))
    return text


if __name__ == "__main__":
    sys.stdout.write(render())
