"""Chaos mode, checked without an API.

Every generated program is run in lockstep against py65 for its full X
steps, comparing registers, flags and all memory it can touch - the code it
rewrites included - so the answer keys are independently confirmed. The
generator must be deterministic per seed and must produce real
self-modification (opcodes as well as operands rewritten and then
executed); the oracle must solve every item; a corrupted byte or flag at
step X must fail it; and the prompt must carry the step counts but not the
answer.

No API. The lockstep part needs py65 (pip install -e ".[dev]").

    python tests/test_chaos.py
"""

from __future__ import annotations

import json

from emulator import Machine, Memory
from isa import CANONICAL
from runner.chaos import (CODE, CODE_LIMIT, ChaosAnswer, OracleChaos, ask,
                          grade, make_items, _Watched)
from runner.schema import state_payload

RUNGS = [20, 50, 120, 300]


def test_vs_py65() -> int:
    from test_vs_py65 import diff, make_ours, make_py65
    cold = {"pc": CODE, "a": 0, "x": 0, "y": 0, "sp": 0xFF,
            "n": 0, "z": 0, "c": 0, "v": 0}
    checked = 0
    for item in make_items(RUNGS + [1000], per_rung=3, seed=21):
        code_end = max(a for a in item.image if a >= CODE) + 3
        watched = list(range(0x0000, 0x0400)) + list(range(CODE, code_end))
        ours = make_ours(item.image, dict(cold))
        mpu = make_py65(item.image, dict(cold))
        for step in range(1, item.rung + 1):
            ours.step()
            mpu.step()
            problems = diff(ours, mpu, watched)
            assert not problems, f"{item.id} step {step}: {problems[:3]}"
        checked += item.rung
    return checked


def test_generator_and_filters() -> None:
    items = make_items(RUNGS, per_rung=4, seed=5)
    again = make_items(RUNGS, per_rung=4, seed=5)
    assert [i.image for i in items] == [i.image for i in again]
    assert [i.image for i in items] != [i.image for i in make_items(RUNGS, 4, 6)]

    opcode_rewrites = 0
    for item in items:
        assert item.checkpoints == [item.rung // 2, item.rung]
        assert [k.step for k in item.keys] == item.checkpoints
        assert item.max_visits <= 3
        assert item.self_mod_executed >= 2
        mem = _Watched(item.image)
        m = Machine(mem)
        for _ in range(item.rung):
            assert not m.halted and CODE <= m.pc < CODE_LIMIT
            if m.pc in mem.rewritten:
                opcode_rewrites += 1
            CANONICAL.decode(mem.read(m.pc), m.pc)
            m.step()
    assert opcode_rewrites >= 3, "opcodes must be rewritten, not only operands"


def test_oracle_and_grading() -> None:
    for item in make_items(RUNGS, per_rung=3, seed=11):
        record = ask(OracleChaos(), item)
        assert record["solved"] and record["half_exact"], record
        assert record["end"]["last_pc_ok"]

        answer = OracleChaos().step(item.start,
                                    {"report_after_steps": item.checkpoints}).delta
        assert grade(item, answer)["solved"]

        broken = answer.model_copy(deep=True)
        broken.snapshots[-1].memory[0].value = \
            f"{int(broken.snapshots[-1].memory[0].value, 16) ^ 0x40:02X}"
        verdict = grade(item, broken)
        assert not verdict["solved"] and verdict["half_exact"]
        assert verdict["bytes_right"] == verdict["bytes_total"] - 1

        flag = answer.model_copy(deep=True)
        flag.snapshots[-1].cpu.flags.c ^= 1
        verdict = grade(item, flag)
        assert not verdict["solved"] and not verdict["cpu_ok"]

        missing = answer.model_copy(deep=True)
        missing.snapshots[-1].memory.pop()
        assert not grade(item, missing)["solved"]

        one_snapshot = ChaosAnswer(snapshots=answer.snapshots[:1])
        verdict = grade(item, one_snapshot)
        assert not verdict["solved"] and verdict["half_exact"]

        # one step too far: the step-X state of X+1 steps is wrong, and the
        # last-instruction check says the count, not the execution, slipped
        ahead = OracleChaos().step(item.start, {"report_after_steps":
                                                [item.checkpoints[0],
                                                 item.rung + 1]}).delta
        ahead.snapshots[-1].step = item.rung
        verdict = grade(item, ahead)
        assert not verdict["solved"] and not verdict["last_pc_ok"]


def test_prompt() -> None:
    for item in make_items([100], per_rung=3, seed=2):
        payload = {**state_payload(item.start),
                   "report_after_steps": item.checkpoints}
        assert payload["cpu"]["pc"] == f"0x{CODE:04X}"
        assert payload["report_after_steps"] == [50, 100]
        text = json.dumps(payload)
        assert "0xF001" not in text


if __name__ == "__main__":
    test_generator_and_filters()
    test_oracle_and_grading()
    test_prompt()
    try:
        import py65  # noqa: F401
    except ImportError:
        print("py65 not installed - lockstep check skipped")
    else:
        steps = test_vs_py65()
        print(f"chaos programs agree with py65 ({steps} lockstep steps, "
              f"code and data compared every step)")
    print("chaos mode: generator, filters, oracle, grader and prompt check out")
