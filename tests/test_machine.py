"""Self-contained checks of the reference machine. No py65 required.

These pin down the rules the spec states in prose: stack byte order,
zero-page wrapping, overflow flags, the JMP (abs) page bug, the output port,
and the memory JSON round-trip. tests/test_vs_py65.py additionally fuzzes
against an independent emulator, but needs py65 installed; this file must
always be runnable.

    python tests/test_machine.py
"""

from __future__ import annotations

from emulator import Machine, Memory
from programs import all_programs

FAILURES: list[str] = []


def check(label: str, got, want) -> None:
    if got != want:
        FAILURES.append(label)
        print(f"FAIL {label}: got {got!r} want {want!r}")


def machine(image: dict[str, str], **regs) -> Machine:
    return Machine(Memory.from_json(image), **regs)


def test_first_instruction() -> None:
    """LDX #$00 from the cold state: pc +2, Z set, everything else untouched."""
    m = Machine.from_json(
        {"pc": "0x0600", "a": "0x00", "x": "0x00", "y": "0x00", "sp": "0xFF",
         "flags": {"n": 0, "z": 0, "c": 0, "v": 0}, "halted": False},
        {"0x0600": "A2 00"})
    m.step()
    check("LDX #$00", m.state(),
          {"pc": "0x0602", "a": "0x00", "x": "0x00", "y": "0x00", "sp": "0xFF",
           "flags": {"n": 0, "z": 1, "c": 0, "v": 0}, "halted": False})


def test_jsr_rts() -> None:
    m = machine({"0x0608": "20 18 06", "0x0618": "60"})
    m.pc = 0x0608
    m.step()
    check("JSR pc", m.pc, 0x0618)
    check("JSR sp", m.sp, 0xFD)
    check("JSR pushes high byte first", m.mem.read(0x01FF), 0x06)
    check("JSR pushes low byte second", m.mem.read(0x01FE), 0x0A)
    m.step()
    check("RTS returns past the JSR", m.pc, 0x060B)
    check("RTS restores sp", m.sp, 0xFF)


def test_addressing_edges() -> None:
    # zp,X wraps inside page zero
    m = machine({"0x0600": "B5 F0", "0x0010": "AB", "0x0110": "CD"}, x=0x20)
    m.step()
    check("zp,X wraps in page zero", m.a, 0xAB)

    # abs,X carries into the next page
    m = machine({"0x0600": "BD F0 10", "0x1110": "CD"}, x=0x20)
    m.step()
    check("abs,X crosses the page", m.a, 0xCD)

    # (zp),Y pointer high byte wraps at 0x00FF
    m = machine({"0x0600": "B1 FF", "0x00FF": "34", "0x0000": "12",
                 "0x1236": "EE"}, y=0x02)
    m.step()
    check("(zp),Y pointer wraps", m.a, 0xEE)

    # JMP (abs) page-boundary bug: high byte from 0x1000, not 0x1100
    m = machine({"0x0600": "6C FF 10", "0x10FF": "20", "0x1000": "07",
                 "0x1100": "06"})
    m.step()
    check("JMP (abs) honours the page bug", m.pc, 0x0720)


def test_arithmetic_flags() -> None:
    for a, operand, want_v, want_c, label in [
        (0x50, 0x50, 1, 0, "ADC 0x50+0x50 signed overflow"),
        (0x50, 0x10, 0, 0, "ADC 0x50+0x10 no overflow"),
        (0xD0, 0x90, 1, 1, "ADC 0xD0+0x90 overflow and carry"),
        (0xFF, 0x01, 0, 1, "ADC 0xFF+0x01 carry only"),
    ]:
        m = machine({"0x0600": f"69 {operand:02X}"}, a=a)
        m.step()
        check(label, (m.v, m.c), (want_v, want_c))

    m = machine({"0x0600": "E9 B0"}, a=0x50, c=1)
    m.step()
    check("SBC 0x50-0xB0", (m.a, m.v, m.c), (0xA0, 1, 0))


def test_output_port() -> None:
    m = machine({"0x0600": "A9 48 8D 01 F0 00"})
    m.run()
    check("output port appends", m.mem.text_output(), "H")


def test_memory_roundtrip() -> None:
    image = all_programs()["sum5"]["image"]
    mem = Memory.from_json(image)
    check("memory JSON roundtrip", Memory.from_json(mem.to_json()).nonzero(),
          mem.nonzero())


def test_expectations() -> None:
    """Each program's declared `expect` block must hold on a clean run.

    This is what stops programs/ rotting: change the ISA and any program
    whose behaviour moved says so, by name.
    """
    for name, program in all_programs().items():
        expect = program.get("expect", {})
        m = Machine(Memory.from_json(program["image"]))
        steps = m.run(max_steps=5000)

        if not m.halted:
            FAILURES.append(f"{name}: did not halt")
            continue
        if "steps" in expect:
            check(f"{name} step count", steps, expect["steps"])
        if "output" in expect:
            check(f"{name} output", m.mem.text_output(), expect["output"])
        for addr, value in expect.get("memory", {}).items():
            check(f"{name} mem[{addr}]", m.mem.read(int(addr, 16)),
                  int(value, 16))


def main() -> int:
    tests = [test_first_instruction, test_jsr_rts, test_addressing_edges,
             test_arithmetic_flags, test_output_port, test_memory_roundtrip,
             test_expectations]
    for test in tests:
        test()
    if FAILURES:
        print(f"\n{len(FAILURES)} failure(s)")
        return 1
    print(f"all {len(tests)} test groups pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
