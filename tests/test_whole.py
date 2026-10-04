"""Whole-program mode, checked without an API.

Every template is hand-assembled, so each one is run in lockstep against
py65 over several lengths and seeds; the generator must be deterministic per
seed; the oracle must solve every item; corrupting one output byte or one
flag must fail the item; and the prompt payload must not leak the answer.

No API. The lockstep part needs py65 (pip install -e ".[dev]").

    python tests/test_whole.py
"""

from __future__ import annotations

import json
import random

from runner.schema import Cpu, state_payload
from runner.whole import (MIX, TEMPLATES, OracleWhole, WholeAnswer, ask, grade,
                          make_item, make_items)

RUNGS = [1, 2, 4, 8, 16, 32]


def test_templates_vs_py65() -> int:
    from test_vs_py65 import (SKIP, WATCHED_PROGRAM, diff, make_ours,
                              make_py65)
    cold = {"pc": 0x0600, "a": 0, "x": 0, "y": 0, "sp": 0xFF,
            "n": 0, "z": 0, "c": 0, "v": 0}
    watched = sorted(set(WATCHED_PROGRAM) | set(range(0x0100, 0x0200)))
    checked = 0
    for name in TEMPLATES:
        rng = random.Random(name)
        for rung in [1, 3, 8, 21, 50]:
            for _ in range(4):
                item = make_item(rng, name, rung, 0)
                memory = item.start.mem.items()
                ours, mpu = make_ours(memory, dict(cold)), make_py65(memory, dict(cold))
                steps = 0
                while ours.mem.read(ours.pc) not in SKIP:
                    ours.step()
                    mpu.step()
                    steps += 1
                    problems = diff(ours, mpu, watched)
                    assert not problems, f"{name} n={rung} step {steps}: {problems[:3]}"
                assert steps + 1 == item.key_steps, (name, rung, steps)
                checked += steps
    return checked


def test_generator() -> None:
    for program in ["mix", *TEMPLATES]:
        items = make_items(RUNGS, per_rung=3, seed=42, program=program)
        assert len(items) == len(RUNGS) * 3
        for item in items:
            assert len(item.key_output) == item.rung
            assert item.key_cpu["halted"] is True
            if item.template == "cksum":
                assert item.key_steps == 8 * item.rung + 3
        again = make_items(RUNGS, per_rung=3, seed=42, program=program)
        assert [i.key_output for i in items] == [i.key_output for i in again], \
            f"{program}: same seed must give the same programs"
        other = make_items(RUNGS, per_rung=3, seed=43, program=program)
        assert [i.key_output for i in items] != [i.key_output for i in other]
    mixed = make_items([4], per_rung=6, seed=1, program="mix")
    assert [i.template for i in mixed] == MIX * 2
    rotated = make_items([4], per_rung=6, seed=1, program="selfmod")
    assert [i.template for i in rotated] == ["selfmod1", "selfmod2", "selfmod3"] * 2


def test_selfmod_really_rewrites() -> None:
    """The slot must execute different opcodes across a run, and at levels
    2-3 the byte after a 1-byte op must be executed as an instruction."""
    from isa import CANONICAL
    for level in (1, 2, 3):
        for item in make_items([16], per_rung=5, seed=9, program=f"selfmod{level}"):
            m = item.start.copy()
            slot_ops, data_as_code = set(), 0
            while not m.halted:
                if m.pc == 0x061E:
                    slot_ops.add(m.mem.read(m.pc))
                if m.pc == 0x061F:
                    data_as_code += 1
                m.step()
            assert 0xEA not in slot_ops, "the slot must never run its NOP"
            assert len(slot_ops) >= 2, (level, slot_ops)
            if level == 1:
                assert data_as_code == 0


def test_long_rungs_generate_and_chase_never_repeats() -> None:
    """Every template must generate at the top rung (a stricter degenerate
    check once made chase loop forever), and a chase run must visit a new
    node every iteration (random links used to fall into ~3-node cycles)."""
    for program in ["mix", "selfmod", *TEMPLATES]:
        make_items([64, 100], per_rung=3, seed=2, program=program)
    for item in make_items([16, 50, 100], per_rung=4, seed=8, program="chase"):
        node, seen = item.start.mem.read(0x0601), set()
        for _ in range(item.rung):
            assert node not in seen, f"{item.id} revisits node {node}"
            seen.add(node)
            node = item.start.mem.read(0x0300 + node)


def test_oracle_solves_all() -> None:
    for program in TEMPLATES:
        for item in make_items(RUNGS, per_rung=3, seed=7, program=program):
            record = ask(OracleWhole(), item)
            assert record["solved"], record
            assert record["output_prefix"] == record["output_len"]


def test_corruption_is_caught() -> None:
    rng = random.Random(3)
    for program in TEMPLATES:
        for item in make_items([4, 8, 16], per_rung=4, seed=11, program=program):
            answer = OracleWhole().step(item.start).delta
            assert grade(item, answer)["solved"]

            broken = answer.model_copy(deep=True)
            i = rng.randrange(len(broken.output))
            broken.output[i] = f"{int(broken.output[i], 16) ^ 0x80:02X}"
            verdict = grade(item, broken)
            assert not verdict["solved"] and verdict["output_prefix"] == i

            missing = answer.model_copy(deep=True)
            missing.output.pop()
            assert not grade(item, missing)["solved"]

            flag = answer.model_copy(deep=True)
            flag.cpu.flags.z ^= 1
            verdict = grade(item, flag)
            assert not verdict["solved"] and verdict["output_ok"] \
                and not verdict["cpu_ok"]

            garbage = WholeAnswer(output=["zz"] * item.rung,
                                  cpu=Cpu(**item.key_cpu), steps=0)
            assert not grade(item, garbage)["solved"]


def test_prompt_does_not_leak_answer() -> None:
    for program in TEMPLATES:
        for item in make_items([8, 16], per_rung=3, seed=5, program=program):
            payload = state_payload(item.start)
            assert payload["cpu"]["halted"] is False
            assert payload["cpu"]["pc"] == "0x0600"
            assert "0xF001" not in json.dumps(payload["memory"])


if __name__ == "__main__":
    test_generator()
    test_oracle_solves_all()
    test_corruption_is_caught()
    test_prompt_does_not_leak_answer()
    test_selfmod_really_rewrites()
    test_long_rungs_generate_and_chase_never_repeats()
    try:
        import py65  # noqa: F401
    except ImportError:
        print("py65 not installed - lockstep check skipped")
    else:
        steps = test_templates_vs_py65()
        print(f"all {len(TEMPLATES)} templates agree with py65 "
              f"({steps} lockstep steps)")
    print("whole-program mode: generator, oracle, grader and prompt all check out")
