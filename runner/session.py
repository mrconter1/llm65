"""One judged free-run in progress.

Shared by the batch loop (runner.loop) and the interactive server
(runner.server), so a run stepped by hand in a browser is scored identically
to a batch run.

Every successful step is logged with the claimed delta (writes + cpu), which
makes a run fully replayable from its log: start image + records = the whole
trajectory, no emulator needed. Mismatched steps additionally carry the
expected delta for side-by-side autopsy.
"""

from __future__ import annotations

import time

from emulator import Machine, Memory
from isa import CANONICAL, UnknownOpcode
from programs import load

from .schema import StepDelta, apply_delta, delta_between, diff

MAX_FORMAT_RETRIES = 3


def describe(machine: Machine) -> str:
    """'LDA (zp),Y' for the instruction at pc, for the logs."""
    byte = machine.mem.read(machine.pc)
    try:
        op, mode = CANONICAL.decode(byte, machine.pc)
    except UnknownOpcode:
        return f"?? {byte:02X}"
    return f"{op.mnemonic} {mode.notation}".strip()


def _writes_json(delta: StepDelta) -> list[dict]:
    return [{"addr": f"0x{int(w.addr, 16):04X}",
             "value": f"{int(w.value, 16):02X}"} for w in delta.writes]


class Session:
    """A free run being stepped, judged as it goes.

    With judge=False the emulator stays out entirely: no grading, no golden
    trace, and no reference stepping - so the run no longer ends on an
    unknown opcode, only on halt, format failure or budget. Pure model
    flight; the log stays replayable either way.
    """

    def __init__(self, program_name: str, backend, judge: bool = True):
        self.program_name = program_name
        self.program = load(program_name)
        self.backend = backend
        self.judge = judge
        self.started = time.strftime("%Y-%m-%dT%H:%M:%S")
        self.reset()

    def reset(self) -> None:
        self.current = Machine(Memory.from_json(self.program["image"]))
        self.start_cpu = self.current.state()
        self.golden = self.current.copy()
        self.on_golden = True
        self.records: list[dict] = []
        self.steps = 0
        self.transitions_ok = 0
        self.format_failures = 0
        self.first_divergence: int | None = None
        self.ended: str | None = None
        self.api_ms = 0
        self.usage = {"input": 0, "output": 0, "cache_read": 0,
                      "cache_write": 0}

    # -- introspection ------------------------------------------------------

    @property
    def done(self) -> bool:
        return self.ended is not None

    def meta(self) -> dict:
        from spec.render import render

        from .backends import TASK

        return {
            "program": self.program,
            "backend": self.backend.name,
            "judged": self.judge,
            "started": self.started,
            "start": self.start_cpu,
            # the full cached prefix, so a trace is self-contained: any
            # step's exact prompt = this + that step's state payload
            "prompt": {"system": render() + TASK},
        }

    def report(self) -> dict:
        return {
            "program": self.program_name,
            "backend": self.backend.name,
            "judged": self.judge,
            "steps": self.steps,
            "transitions_ok": self.transitions_ok if self.judge else None,
            "transition_accuracy": (self.transitions_ok / self.steps
                                    if self.judge and self.steps else None),
            "first_divergence": self.first_divergence,
            "format_failures": self.format_failures,
            "ended": self.ended or "running",
            "output": self.current.mem.text_output(),
            "seconds": round(self.api_ms / 1000, 1),
            "avg_step_seconds": (round(self.api_ms / 1000 / self.steps, 2)
                                 if self.steps else None),
            "usage": self.usage if any(self.usage.values()) else None,
        }

    # -- interaction --------------------------------------------------------

    def poke(self, addr: int, value: int) -> None:
        """Edit a memory byte. Golden comparison is off from here on.

        Logged as a record of its own (op "poke", no verdict) so a client
        replaying the record stream reconstructs the same memory the
        machine actually holds.
        """
        self.current.mem.write(addr, value)
        self.on_golden = False
        self.records.append({
            "step": self.steps, "pc": f"0x{self.current.pc:04X}",
            "op": f"poke 0x{addr:04X}={value:02X}",
            "writes": [{"addr": f"0x{addr:04X}", "value": f"{value:02X}"}],
            "cpu": self.current.state(),
            "on_golden": False,
        })

    def step(self) -> dict | None:
        """Execute and judge one instruction. None when the run is over."""
        if self.done:
            return None
        if self.current.halted:
            self.ended = "halted"
            return None

        # the reference answer, from the state the model actually holds
        expected = None
        if self.judge:
            expected = self.current.copy()
            try:
                expected.step()
            except UnknownOpcode as error:
                self.ended = f"unknown opcode: {error}"
                return None

        record = {"step": self.steps, "pc": f"0x{self.current.pc:04X}",
                  "op": describe(self.current)}

        # ask the backend, retrying format failures only
        t0 = time.perf_counter()
        result = None
        for attempt in range(MAX_FORMAT_RETRIES):
            result = self.backend.step(self.current)
            if result.usage:
                for key in self.usage:
                    self.usage[key] += result.usage.get(key, 0)
                record["usage"] = result.usage
            if result.delta is not None:
                break
            self.format_failures += 1
            record[f"error_{attempt}"] = result.error
        record["ms"] = int((time.perf_counter() - t0) * 1000)
        self.api_ms += record["ms"]
        if result.delta is None:
            self.ended = f"format failure: {result.error}"
            self.records.append(record)
            return record

        try:
            claimed = apply_delta(self.current, result.delta)
        except ValueError as error:
            self.format_failures += 1
            self.ended = f"invalid delta: {error}"
            record["error"] = str(error)
            self.records.append(record)
            return record

        record["writes"] = _writes_json(result.delta)
        record["cpu"] = claimed.state()

        if self.judge:
            mismatches = diff(claimed, expected)
            record["transition_ok"] = not mismatches
            if mismatches:
                record["mismatches"] = mismatches
                record["expected"] = {
                    "cpu": expected.state(),
                    "writes": _writes_json(
                        delta_between(self.current, expected)),
                }
            else:
                self.transitions_ok += 1

            if self.on_golden:
                self.golden.step()
                if diff(claimed, self.golden):
                    self.on_golden = False
                    self.first_divergence = self.steps
            record["on_golden"] = self.on_golden

        self.records.append(record)
        self.steps += 1
        self.current = claimed
        return record
