"""The response contract between the model and the harness.

The model returns a write delta plus the complete new CPU state. `writes` is
an array of {addr, value} pairs rather than an {addr: value} object because
structured outputs cannot express a dict with arbitrary keys - and in
exchange the API guarantees the response parses against this schema, so
format failures stop polluting the execution metric.

The schema also has no room to express two instructions, which enforces the
one-step rule better than prose can.
"""

from __future__ import annotations

from pydantic import BaseModel

from emulator import Machine, Memory
from emulator.memory import OUTPUT_PORT


class Flags(BaseModel):
    n: int
    z: int
    c: int
    v: int


class Cpu(BaseModel):
    pc: str
    a: str
    x: str
    y: str
    sp: str
    flags: Flags
    halted: bool


class Write(BaseModel):
    addr: str
    value: str


class StepDelta(BaseModel):
    writes: list[Write]
    cpu: Cpu


def _hex(text: str, width: int, label: str) -> int:
    try:
        value = int(text, 16)
    except (ValueError, TypeError):
        raise ValueError(f"{label}: {text!r} is not hex")
    if not 0 <= value < (1 << (4 * width)):
        raise ValueError(f"{label}: {text!r} out of range")
    return value


def apply_delta(current: Machine, delta: StepDelta) -> Machine:
    """The model's claimed next state: writes applied, CPU loaded.

    Raises ValueError on malformed hex or out-of-range values, which the
    caller counts as a format failure, not an execution error.
    """
    m = current.copy()
    for write in delta.writes:
        m.mem.write(_hex(write.addr, 4, "write addr"),
                    _hex(write.value, 2, "write value"))

    cpu = delta.cpu
    for bit, label in [(cpu.flags.n, "n"), (cpu.flags.z, "z"),
                       (cpu.flags.c, "c"), (cpu.flags.v, "v")]:
        if bit not in (0, 1):
            raise ValueError(f"flag {label}: {bit!r} is not 0 or 1")

    m.load_state({
        "pc": f"0x{_hex(cpu.pc, 4, 'pc'):04X}",
        "a": f"0x{_hex(cpu.a, 2, 'a'):02X}",
        "x": f"0x{_hex(cpu.x, 2, 'x'):02X}",
        "y": f"0x{_hex(cpu.y, 2, 'y'):02X}",
        "sp": f"0x{_hex(cpu.sp, 2, 'sp'):02X}",
        "flags": {"n": cpu.flags.n, "z": cpu.flags.z,
                  "c": cpu.flags.c, "v": cpu.flags.v},
        "halted": cpu.halted,
    })
    return m


def delta_between(before: Machine, after: Machine) -> StepDelta:
    """Express an emulator step as a StepDelta - the oracle's answer.

    The output port is the one exception to "only changed bytes": a write
    there appends to the output stream even when the byte's value is
    unchanged, so it is always listed. Without this, a program printing
    "AA" would replay as "A".
    """
    old, new = before.mem.items(), after.mem.items()
    writes = [Write(addr=f"0x{addr:04X}", value=f"{value:02X}")
              for addr, value in sorted(new.items())
              if old.get(addr, 0) != value]
    if len(after.mem.output) > len(before.mem.output):
        port = f"0x{OUTPUT_PORT:04X}"
        if not any(int(w.addr, 16) == OUTPUT_PORT for w in writes):
            writes.append(Write(addr=port,
                                value=f"{after.mem.output[-1]:02X}"))
    state = after.state()
    return StepDelta(writes=writes, cpu=Cpu(**state))


def state_payload(machine: Machine) -> dict:
    """What the model sees each step: cpu.json plus memory.json."""
    return {"cpu": machine.state(), "memory": machine.mem.to_json()}


def diff(got: Machine, want: Machine) -> list[str]:
    """Every field where the claimed state disagrees with the reference.

    The output stream is compared too: it is the one thing a write can
    change without changing memory (same byte to the port twice), and
    comparing it is what makes the always-list-the-port rule gradeable.
    """
    out = []
    for name, mine, theirs in [
        ("pc", got.pc, want.pc), ("a", got.a, want.a), ("x", got.x, want.x),
        ("y", got.y, want.y), ("sp", got.sp, want.sp),
        ("n", got.n, want.n), ("z", got.z, want.z),
        ("c", got.c, want.c), ("v", got.v, want.v),
        ("halted", got.halted, want.halted),
    ]:
        if mine != theirs:
            out.append(f"{name}: got {mine} want {theirs}")

    got_mem, want_mem = got.mem.nonzero(), want.mem.nonzero()
    for addr in sorted(set(got_mem) | set(want_mem)):
        mine, theirs = got_mem.get(addr, 0), want_mem.get(addr, 0)
        if mine != theirs:
            out.append(f"mem[0x{addr:04X}]: got {mine:02X} want {theirs:02X}")

    if got.mem.output != want.mem.output:
        out.append(f"output: got {got.mem.text_output()!r} "
                   f"want {want.mem.text_output()!r}")
    return out
