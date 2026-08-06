"""Benchmark programs.

Each .json file holds one program:

    name         identifier, matches the filename
    description  what it is for, and what it stresses
    expect       steps, output, and/or memory the reference run must produce
    source       the assembly listing, for humans
    image        the assembled bytes, as hex runs

`source` and `image` are hand-assembled for now and `image` is what runs. Once
`asm/` exists it will assemble `source` and the two must agree, which makes
every program here a test case for the assembler.

Programs deliberately hold no dependency on `emulator`; callers pass `image`
to `Memory.from_json` themselves.
"""

from __future__ import annotations

import json
from pathlib import Path

DIRECTORY = Path(__file__).parent


def names() -> list[str]:
    return sorted(path.stem for path in DIRECTORY.glob("*.json"))


def load(name: str) -> dict:
    path = DIRECTORY / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"no program {name!r} in {DIRECTORY}")
    return json.loads(path.read_text(encoding="utf-8"))


def all_programs() -> dict[str, dict]:
    return {name: load(name) for name in names()}
