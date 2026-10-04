"""Whole-program mode: one prompt, the model executes the entire program.

The single-step modes keep the state on disk and ask for one instruction at
a time. Here the model gets the spec, the memory image and the start state
once, and has to run the program to BRK in its own head, then report only
the result: every byte written to the output port, the final CPU state, and
how many instructions it executed. That tests long-horizon state tracking,
which single-stepping deliberately removes.

Two things keep the final answer honest without grading a trace:

  * The programs cannot be shortcut. Each one is a rolling checksum over
    fresh random data, generated from a seed, so the output cannot be known
    without executing every iteration (unlike pi, whose 355/113 a model can
    recognise and answer without running anything).
  * The answer cannot be guessed. The output is one byte per data byte, so
    even the smallest rung is several random bytes to get exactly right.

The emulator runs every program first, so the answer key and the exact step
count are fixed before the model sees anything. Programs are grouped into
rungs by length; the score is the share solved per rung, which shows where
a model's in-context execution breaks down. The reported `steps` is not
scored, but a count far below the real one flags a model that guessed.

    python -m runner.whole --backend oracle                      # self-test
    python -m runner.whole --backend openrouter --model openai/gpt-6-astra --effort high
    python -m runner.whole --rungs 2,4,8 --per-rung 3 --seed 7 ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from emulator import Machine, Memory

from .schema import Cpu

# -- the program ------------------------------------------------------------

CODE = 0x0600
DATA = 0x0200

#: A rolling checksum, printing the running value after every data byte:
#:
#:   0600  A2 00      LDX #$00
#:   0602  A9 ss      LDA #seed
#:   0604  5D 00 02   EOR $0200,X     loop: mix in the next byte
#:   0607  2A         ROL A                 rotate through carry
#:   0608  18         CLC
#:   0609  7D 00 02   ADC $0200,X           add the same byte again
#:   060C  8D 01 F0   STA $F001             print the running checksum
#:   060F  E8         INX
#:   0610  E0 nn      CPX #n
#:   0612  D0 F0      BNE loop             (-16: back to 0x0604)
#:   0614  00         BRK
#:
#: 8 instructions per data byte, so steps = 8n + 3 (BRK included).
SOURCE = """\
        LDX #$00
        LDA #${seed:02X}
loop:   EOR $0200,X
        ROL A
        CLC
        ADC $0200,X
        STA $F001
        INX
        CPX #${n:02X}
        BNE loop
        BRK"""


def checksum_image(seed: int, data: list[int]) -> dict[int, int]:
    code = [0xA2, 0x00, 0xA9, seed,
            0x5D, 0x00, 0x02, 0x2A, 0x18, 0x7D, 0x00, 0x02,
            0x8D, 0x01, 0xF0, 0xE8, 0xE0, len(data), 0xD0, 0xF0, 0x00]
    image = {CODE + i: b for i, b in enumerate(code)}
    image.update({DATA + i: b for i, b in enumerate(data)})
    return image


@dataclass
class Item:
    """One generated program plus its answer key."""

    id: str
    rung: int                    # data bytes; the length knob
    seed: int
    data: list[int]
    start: Machine
    key_output: list[int] = field(default_factory=list)
    key_cpu: dict = field(default_factory=dict)
    key_steps: int = 0


def make_item(rng: random.Random, rung: int, index: int) -> Item:
    """Generate one program and run it in the emulator for the answer key.

    The checksum is checked for degenerate outputs (a run of identical
    bytes would be guessable); those are regenerated.
    """
    while True:
        seed = rng.randrange(256)
        data = [rng.randrange(256) for _ in range(rung)]
        start = Machine(Memory(checksum_image(seed, data)))
        m = start.copy()
        steps = m.run(max_steps=100_000)
        assert m.halted and steps == 8 * rung + 3, (steps, rung)
        output = list(m.mem.output)
        if len(set(output)) >= min(len(output), 2):
            break
    return Item(id=f"cksum-{rung}-{index}", rung=rung, seed=seed, data=data,
                start=start, key_output=output, key_cpu=m.state(),
                key_steps=steps)


def make_items(rungs: list[int], per_rung: int, seed: int) -> list[Item]:
    rng = random.Random(seed)
    return [make_item(rng, rung, i) for rung in rungs for i in range(per_rung)]


# -- the ask ----------------------------------------------------------------

TASK = """
## The ask

Execute the program, starting from the current state, instruction after
instruction until a BRK halts the machine. Keep track of every register,
flag and memory byte yourself as you go; you only see the starting state.

Then report the result:

- `output`: every byte written to 0xF001, in the order written, each as
  "HH". Every write counts, including repeats of the same value.
- `cpu`: the complete CPU state after the BRK, every field.
- `steps`: how many instructions you executed, counting the BRK.
"""


class WholeAnswer(BaseModel):
    output: list[str]
    cpu: Cpu
    steps: int


# -- grading ----------------------------------------------------------------

def _byte(text: str) -> int | None:
    try:
        value = int(str(text).strip().removeprefix("0x"), 16)
    except ValueError:
        return None
    return value if 0 <= value <= 0xFF else None


def grade(item: Item, answer: WholeAnswer) -> dict:
    """Exact output and exact final state; plus a partial-credit prefix.

    `output_prefix` counts how many leading output bytes are right - the
    iteration where the model's execution first went wrong, more or less,
    since each byte is the checksum after one more data byte.
    """
    got = [_byte(b) for b in answer.output]
    want = item.key_output
    prefix = 0
    for mine, theirs in zip(got, want):
        if mine != theirs:
            break
        prefix += 1

    claimed = Machine(Memory())
    cpu_ok = True
    try:
        claimed.load_state(answer.cpu.model_dump())
        claimed_state = claimed.state()
    except (ValueError, KeyError):
        cpu_ok = False
        claimed_state = None
    if cpu_ok:
        cpu_ok = claimed_state == item.key_cpu

    output_ok = got == want
    return {
        "solved": output_ok and cpu_ok,
        "output_ok": output_ok,
        "cpu_ok": cpu_ok,
        "output_prefix": prefix,
        "output_len": len(want),
        "steps_claimed": answer.steps,
        "steps_true": item.key_steps,
        "claimed_output": [f"{b:02X}" if b is not None else str(t)
                           for b, t in zip(got, answer.output)],
        "claimed_cpu": claimed_state,
    }


# -- backends that need no API ----------------------------------------------

class OracleWhole:
    """The emulator answering: must solve every item."""

    name = "oracle"

    def step(self, machine: Machine):
        from .backends import StepResult
        m = machine.copy()
        steps = m.run(max_steps=100_000)
        return StepResult(delta=WholeAnswer(
            output=[f"{b:02X}" for b in m.mem.output],
            cpu=Cpu(**m.state()), steps=steps))


class FlakyWhole:
    """The oracle with one output byte or one flag corrupted at random."""

    name = "flaky"

    def __init__(self, error_rate: float = 0.5, seed: int = 0):
        self.error_rate = error_rate
        self._rng = random.Random(seed)

    def step(self, machine: Machine):
        result = OracleWhole().step(machine)
        if self._rng.random() < self.error_rate:
            answer = result.delta
            if answer.output and self._rng.random() < 0.5:
                i = self._rng.randrange(len(answer.output))
                answer.output[i] = f"{(int(answer.output[i], 16) ^ 1):02X}"
            else:
                answer.cpu.flags.c ^= 1
        return result


# -- the run ----------------------------------------------------------------

def _provenance() -> dict:
    """What produced this run, so results from different code never mix."""
    from spec.render import render
    prompt = render() + TASK
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True,
                                cwd=Path(__file__).resolve().parent.parent
                                ).stdout.strip() or None
    except OSError:
        commit = None
    return {"commit": commit,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16]}


def ask(backend, item: Item, retries: int = 3) -> dict:
    record = {"id": item.id, "rung": item.rung, "seed": item.seed,
              "data": " ".join(f"{b:02X}" for b in item.data),
              "key_output": " ".join(f"{b:02X}" for b in item.key_output)}
    t0 = time.perf_counter()
    result, usage_total, cost = None, {}, 0.0
    for attempt in range(retries):
        result = backend.step(item.start)
        for key, value in (result.usage or {}).items():
            if key == "cost":
                cost += value or 0
            else:
                usage_total[key] = usage_total.get(key, 0) + (value or 0)
        if result.delta is not None:
            break
        record[f"error_{attempt}"] = result.error
        if attempt + 1 < retries:
            time.sleep(min(30, 5 * (attempt + 1)))   # rate limits, provider hiccups
    record["ms"] = int((time.perf_counter() - t0) * 1000)
    if usage_total:
        record["usage"] = usage_total
    if cost:
        record["cost"] = cost
    if result is None or result.delta is None:
        record.update({"answered": False, "solved": False, "output_prefix": 0,
                       "output_len": len(item.key_output)})
        return record
    record["answered"] = True
    record.update(grade(item, result.delta))
    return record


def summarise(records: list[dict], rungs: list[int]) -> dict:
    per_rung = {}
    for rung in rungs:
        rs = [r for r in records if r["rung"] == rung]
        if not rs:
            continue
        per_rung[str(rung)] = {
            "items": len(rs),
            "steps": 8 * rung + 3,
            "solved": sum(r["solved"] for r in rs),
            "unanswered": sum(not r["answered"] for r in rs),
            "mean_output_prefix": round(
                sum(r["output_prefix"] / r["output_len"] for r in rs) / len(rs), 3),
        }
    return per_rung


def run(backend, rungs: list[int], per_rung: int, seed: int, out_dir: Path,
        concurrency: int = 2) -> dict:
    items = make_items(rungs, per_rung, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"mode": "whole", "backend": backend.name, "rungs": rungs,
            "per_rung": per_rung, "seed": seed, **_provenance(),
            "source": SOURCE,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2),
                                       encoding="utf-8")
    print(f"whole-program exam: {len(items)} programs, rungs {rungs} "
          f"({', '.join(str(8 * r + 3) for r in rungs)} steps), "
          f"{backend.name}", flush=True)

    records = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool, \
            (out_dir / "items.jsonl").open("w", encoding="utf-8") as log:
        futures = [pool.submit(ask, backend, item) for item in items]
        for item, future in zip(items, futures):
            record = future.result()
            records.append(record)
            log.write(json.dumps(record) + "\n")
            log.flush()
            verdict = ("SOLVED" if record["solved"]
                       else "no answer" if not record["answered"]
                       else f"wrong ({record['output_prefix']}/"
                            f"{record['output_len']} bytes right"
                            f"{', cpu wrong' if not record.get('cpu_ok') else ''})")
            took = f"{record['ms'] / 1000:.0f}s"
            print(f"  {item.id:14} {8 * item.rung + 3:4} steps  {verdict:32} "
                  f"{took:>5}  claimed {record.get('steps_claimed', '-')} steps",
                  flush=True)

    report = {**meta, "per_rung": summarise(records, rungs),
              "solved": sum(r["solved"] for r in records),
              "items": len(records),
              "cost": round(sum(r.get("cost", 0) for r in records), 4) or None}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2),
                                         encoding="utf-8")
    return report


def table(report: dict) -> str:
    lines = [f"{'rung':>5} {'steps':>6} {'solved':>8} {'avg bytes right':>16}"]
    for rung, s in report["per_rung"].items():
        lines.append(f"{rung:>5} {s['steps']:6} {s['solved']:>3}/{s['items']:<4} "
                     f"{s['mean_output_prefix'] * 100:15.0f}%")
    lines.append(f"total solved {report['solved']}/{report['items']}"
                 + (f"   cost ${report['cost']:.2f}" if report.get("cost") else ""))
    return "\n".join(lines)


def main() -> int:
    from spec.render import render

    from .backends import ClaudeBackend, OpenRouterBackend
    from .env import load_env

    load_env()
    parser = argparse.ArgumentParser(prog="runner.whole")
    parser.add_argument("--backend", default="oracle",
                        choices=["oracle", "flaky", "claude", "openrouter"])
    parser.add_argument("--model", default="claude-opus-5")
    parser.add_argument("--effort", default=None,
                        choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--rungs", default="2,4,8,16",
                        help="data bytes per program; steps = 8n + 3")
    parser.add_argument("--per-rung", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1,
                        help="same seed = same programs; change it for fresh ones")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=32000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    rungs = [int(r) for r in args.rungs.split(",")]
    if any(not 1 <= r <= 255 for r in rungs):
        parser.error("rungs must be 1..255 data bytes")

    common = dict(task=TASK, schema=WholeAnswer, max_tokens=args.max_tokens,
                  timeout=1800.0)
    if args.backend == "oracle":
        backend = OracleWhole()
    elif args.backend == "flaky":
        backend = FlakyWhole(seed=args.seed)
    elif args.backend == "openrouter":
        if "/" not in args.model:
            parser.error("--backend openrouter needs a full slug, "
                         "e.g. --model openai/gpt-6-astra")
        backend = OpenRouterBackend(render(), model=args.model,
                                    effort=args.effort, **common)
    else:
        backend = ClaudeBackend(render(), model=args.model,
                                effort=args.effort, **common)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = args.out or Path("results") / f"{stamp}-whole-{backend.name}"
    report = run(backend, rungs, args.per_rung, args.seed, out_dir,
                 concurrency=args.concurrency)
    print(f"logs: {out_dir}\n\n{table(report)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
