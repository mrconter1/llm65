"""Whole-program mode, checked without an API.

The generator must produce programs whose step count is exactly 8n + 3 and
whose answer key is what the machine prints; the oracle must solve every
item; corrupting one output byte or one flag must fail the item; and the
prompt payload must not leak the answer.

Self-contained: no py65, no API.

    python tests/test_whole.py
"""

from __future__ import annotations

import json
import random

from runner.schema import Cpu, state_payload
from runner.whole import (OracleWhole, WholeAnswer, ask, grade, make_items)

RUNGS = [1, 2, 4, 8, 16, 32]


def test_generator() -> None:
    items = make_items(RUNGS, per_rung=5, seed=42)
    assert len(items) == len(RUNGS) * 5
    for item in items:
        assert item.key_steps == 8 * item.rung + 3
        assert len(item.key_output) == item.rung
        assert item.key_cpu["halted"] is True
    again = make_items(RUNGS, per_rung=5, seed=42)
    assert [i.key_output for i in items] == [i.key_output for i in again], \
        "same seed must give the same programs"
    other = make_items(RUNGS, per_rung=5, seed=43)
    assert [i.key_output for i in items] != [i.key_output for i in other]


def test_oracle_solves_all() -> None:
    for item in make_items(RUNGS, per_rung=5, seed=7):
        record = ask(OracleWhole(), item)
        assert record["solved"], record
        assert record["output_prefix"] == record["output_len"]


def test_corruption_is_caught() -> None:
    rng = random.Random(3)
    for item in make_items([4, 8, 16], per_rung=10, seed=11):
        answer = OracleWhole().step(item.start).delta
        good = grade(item, answer)
        assert good["solved"]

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
    for item in make_items([8, 16], per_rung=5, seed=5):
        payload = json.dumps(state_payload(item.start))
        assert '"halted": false' in payload
        # the start image holds no output yet, and never the key bytes
        # as a run at the port
        assert "F001" not in json.dumps(state_payload(item.start)["memory"])


if __name__ == "__main__":
    test_generator()
    test_oracle_solves_all()
    test_corruption_is_caught()
    test_prompt_does_not_leak_answer()
    print("whole-program mode: generator, oracle, grader and prompt all check out")
