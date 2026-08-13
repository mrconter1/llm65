"""The reference machine.

This is ground truth. Whatever `step()` does is correct by definition, which
is only defensible because the ISA it executes is the same object the spec is
rendered from, and because tests/ cross-checks it against py65 on the
canonical encoding.

Deliberate deviations from real 6502 hardware, all of which are stated in the
spec the model reads:

  * BRK halts. It does not push state or vector through 0xFFFE, and it is
    1 byte: pc advances past it before the halt.
  * No decimal mode; ADC/SBC are always binary.
  * Only N, Z, C and V exist. No I, D or B.
  * No cycle counting and no interrupts.
"""

from __future__ import annotations

from dataclasses import dataclass

from isa import ABS, ACC, CANONICAL, IMM, ISA, effective_address, signed

from .memory import STACK_PAGE, Memory

RESET_PC = 0x0600
RESET_SP = 0xFF


@dataclass
class Machine:
    mem: Memory
    pc: int = RESET_PC
    a: int = 0x00
    x: int = 0x00
    y: int = 0x00
    sp: int = RESET_SP
    n: int = 0
    z: int = 0
    c: int = 0
    v: int = 0
    halted: bool = False

    # -- helpers used by ops ----------------------------------------------

    def set_nz(self, value: int) -> None:
        self.n = 1 if value & 0x80 else 0
        self.z = 1 if value == 0 else 0

    def push(self, value: int) -> None:
        self.mem.write(STACK_PAGE + (self.sp & 0xFF), value & 0xFF)
        self.sp = (self.sp - 1) & 0xFF

    def pull(self) -> int:
        self.sp = (self.sp + 1) & 0xFF
        return self.mem.read(STACK_PAGE + (self.sp & 0xFF))

    # -- execution ---------------------------------------------------------

    def step(self, isa: ISA = CANONICAL) -> None:
        """Execute exactly one instruction."""
        if self.halted:
            return

        origin = self.pc
        op, mode = isa.decode(self.mem.read(origin), origin)

        if mode.operand_bytes == 0:
            operand = 0
        elif mode.operand_bytes == 1:
            operand = self.mem.read(origin + 1)
        else:
            operand = (self.mem.read(origin + 1)
                       | (self.mem.read(origin + 2) << 8))

        # pc advances past the whole instruction before execution, so branch
        # offsets and JSR's pushed return address are both measured from here.
        self.pc = (origin + 1 + mode.operand_bytes) & 0xFFFF

        kind = op.kind
        if kind == "read":
            value = (operand if mode is IMM
                     else self.mem.read(effective_address(mode, operand, self)))
            op.fn(self, value)

        elif kind == "write":
            self.mem.write(effective_address(mode, operand, self),
                           op.fn(self) & 0xFF)

        elif kind == "rmw":
            if mode is ACC:
                self.a = op.fn(self, self.a) & 0xFF
            else:
                addr = effective_address(mode, operand, self)
                self.mem.write(addr, op.fn(self, self.mem.read(addr)) & 0xFF)

        elif kind == "impl":
            op.fn(self)

        elif kind == "branch":
            if op.fn(self):
                self.pc = (self.pc + signed(operand)) & 0xFFFF

        elif kind == "jump":
            # JSR and JMP abs take the operand directly; JMP (abs) has to
            # chase the pointer first.
            target = (operand if mode is ABS
                      else effective_address(mode, operand, self))
            op.fn(self, target)

        else:
            raise AssertionError(f"unhandled op kind {kind!r}")

    def run(self, isa: ISA = CANONICAL, max_steps: int = 100_000) -> int:
        """Run to BRK or the step budget. Returns steps executed."""
        steps = 0
        while not self.halted and steps < max_steps:
            self.step(isa)
            steps += 1
        return steps

    def trace(self, isa: ISA = CANONICAL, max_steps: int = 100_000) -> list[dict]:
        """Golden trace: the state before each step, plus the final state."""
        states = [self.state()]
        steps = 0
        while not self.halted and steps < max_steps:
            self.step(isa)
            states.append(self.state())
            steps += 1
        return states

    # -- JSON --------------------------------------------------------------

    def state(self) -> dict:
        return {
            "pc": f"0x{self.pc:04X}",
            "a": f"0x{self.a:02X}",
            "x": f"0x{self.x:02X}",
            "y": f"0x{self.y:02X}",
            "sp": f"0x{self.sp:02X}",
            "flags": {"n": self.n, "z": self.z, "c": self.c, "v": self.v},
            "halted": self.halted,
        }

    def load_state(self, obj: dict) -> None:
        self.pc = int(obj["pc"], 16)
        self.a = int(obj["a"], 16)
        self.x = int(obj["x"], 16)
        self.y = int(obj["y"], 16)
        self.sp = int(obj["sp"], 16)
        flags = obj["flags"]
        self.n, self.z = flags["n"], flags["z"]
        self.c, self.v = flags["c"], flags["v"]
        self.halted = bool(obj["halted"])

    @classmethod
    def from_json(cls, cpu: dict, memory: dict[str, str]) -> Machine:
        m = cls(Memory.from_json(memory))
        m.load_state(cpu)
        return m

    def copy(self) -> Machine:
        clone = Machine(self.mem.copy())
        clone.load_state(self.state())
        return clone
