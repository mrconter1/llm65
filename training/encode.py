"""Fixed-schema byte encoding: state -> token ids, delta -> label ids.

Two ideas carry this design.

**Position is address.** Memory is serialized as one token per byte, each
carrying its page and offset as embeddings, so a dereference is a positional
match rather than a content-similarity guess. That is the failure mode we
watched frontier models hit: "what is at $00" answered by finding a similar
byte nearby. Here the address is structural.

**The schema is rigid.** No field names, no separators, no JSON. Slot 2 is
always A; the model learns the layout once, in the weights, and every token
of input is payload. Output is a fixed set of classification heads, so the
answer is an argmax rather than a sample - no format failures, no room to
express two instructions.

Vocabulary is bytes plus a few structural markers; nothing is ever tokenized
as text.
"""

from __future__ import annotations

import numpy as np

from emulator import Machine, Memory

# -- vocabulary -------------------------------------------------------------

BYTE_BASE = 0                 # 0..255 are literal byte values
PAD = 256                     # unused slot / absent memory page
CLS_REG = 257                 # marks a register slot
CLS_MEM = 258                 # marks a memory slot
CLS_ISA = 259                 # marks an ISA-table slot (regime B)
VOCAB = 260

# -- input layout -----------------------------------------------------------

#: Bytes of memory serialized per page. A page is 256 bytes; we keep whole
#: pages so offset embeddings line up exactly with the low address byte.
PAGE_SIZE = 256

#: How many distinct pages the model sees. Our programs touch at most five
#: (zero page, stack, code, data, output). Every unused page is pure padding
#: on a sequence that dominates the compute cost, so this is sized tight.
MAX_PAGES = 5

#: Register block: pc_hi, pc_lo, a, x, y, sp, n, z, c, v, halted.
N_REGS = 11

STATE_TOKENS = N_REGS + MAX_PAGES * PAGE_SIZE

# -- output layout ----------------------------------------------------------

#: The model predicts these, in order. Registers and flags, then two write
#: slots (addr_hi, addr_lo, value) each with a "no write" sentinel.
HEADS = [
    ("pc_hi", 256), ("pc_lo", 256), ("a", 256), ("x", 256), ("y", 256),
    ("sp", 256), ("n", 2), ("z", 2), ("c", 2), ("v", 2), ("halted", 2),
    ("w0_hi", 257), ("w0_lo", 257), ("w0_val", 257),
    ("w1_hi", 257), ("w1_lo", 257), ("w1_val", 257),
]
NO_WRITE = 256                # sentinel in the write heads
N_HEADS = len(HEADS)

#: Instructions in this ISA write at most two bytes (JSR pushes two).
MAX_WRITES = 2


def pages_of(machine: Machine) -> list[int]:
    """Which pages this state occupies, padded to MAX_PAGES.

    Always includes page 0 (zero page), page 1 (stack) and the page pc sits
    in, so the layout is stable across a program's whole run and the model
    never has to cope with pages appearing and vanishing mid-execution.
    """
    used = {0x00, 0x01, machine.pc >> 8}
    used |= {addr >> 8 for addr in machine.mem.nonzero()}
    ordered = sorted(used)[:MAX_PAGES]
    return ordered + [-1] * (MAX_PAGES - len(ordered))


def encode_state(machine: Machine, pages: list[int] | None = None):
    """Serialize a machine state.

    Returns (tokens, page_ids, offsets, kinds), all int arrays of length
    STATE_TOKENS. `page_ids`/`offsets` feed the address embeddings; `kinds`
    distinguishes registers from memory.
    """
    pages = pages if pages is not None else pages_of(machine)

    tokens = np.full(STATE_TOKENS, PAD, dtype=np.int16)
    page_ids = np.zeros(STATE_TOKENS, dtype=np.int16)
    offsets = np.zeros(STATE_TOKENS, dtype=np.int16)
    kinds = np.zeros(STATE_TOKENS, dtype=np.int16)

    regs = [machine.pc >> 8, machine.pc & 0xFF, machine.a, machine.x,
            machine.y, machine.sp, machine.n, machine.z, machine.c,
            machine.v, int(machine.halted)]
    tokens[:N_REGS] = regs
    kinds[:N_REGS] = CLS_REG

    for slot, page in enumerate(pages):
        lo = N_REGS + slot * PAGE_SIZE
        hi = lo + PAGE_SIZE
        kinds[lo:hi] = CLS_MEM
        offsets[lo:hi] = np.arange(PAGE_SIZE)
        if page < 0:
            continue                      # absent page: tokens stay PAD
        page_ids[lo:hi] = page
        base = page << 8
        tokens[lo:hi] = [machine.mem.read(base + off)
                         for off in range(PAGE_SIZE)]

    return tokens, page_ids, offsets, kinds


def encode_delta(before: Machine, after: Machine) -> np.ndarray:
    """The training target: what one step did, as classification labels."""
    labels = np.empty(N_HEADS, dtype=np.int16)
    labels[:11] = [after.pc >> 8, after.pc & 0xFF, after.a, after.x, after.y,
                   after.sp, after.n, after.z, after.c, after.v,
                   int(after.halted)]

    old, new = before.mem.items(), after.mem.items()
    writes = sorted((addr, value) for addr, value in new.items()
                    if old.get(addr, 0) != value)
    if len(writes) > MAX_WRITES:
        raise ValueError(f"{len(writes)} writes in one step")

    for slot in range(MAX_WRITES):
        base = 11 + slot * 3
        if slot < len(writes):
            addr, value = writes[slot]
            labels[base:base + 3] = [addr >> 8, addr & 0xFF, value]
        else:
            labels[base:base + 3] = NO_WRITE

    return labels


def decode_delta(labels) -> tuple[dict, list[tuple[int, int]]]:
    """Inverse of encode_delta: labels -> (cpu dict, writes). For inference."""
    values = [int(v) for v in labels]
    cpu = {
        "pc": f"0x{(values[0] << 8 | values[1]):04X}",
        "a": f"0x{values[2]:02X}", "x": f"0x{values[3]:02X}",
        "y": f"0x{values[4]:02X}", "sp": f"0x{values[5]:02X}",
        "flags": {"n": values[6], "z": values[7],
                  "c": values[8], "v": values[9]},
        "halted": bool(values[10]),
    }
    writes = []
    for slot in range(MAX_WRITES):
        hi, lo, value = values[11 + slot * 3: 14 + slot * 3]
        if NO_WRITE in (hi, lo, value):
            continue
        writes.append(((hi << 8) | lo, value))
    return cpu, writes
