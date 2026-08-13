"""Teacher-forced evaluation over the golden traces.

The free run asks each question from the model's own state, so after the
first mistake different models answer different questions. This mode asks
every question from the GOLDEN state instead: every step of every program's
correct execution becomes an independent (state -> one instruction) item,
identical for every model. Score = correct transitions / all steps, the one
number that is directly comparable across models.

Independence is also what makes it fast: with no sequential dependency the
questions go out in parallel, bounded by --concurrency.

Grading is the same machinery as the free run - apply the claimed delta,
diff against the reference step, output stream included. A question whose
answer never parses after the retries counts as unanswered and scores
zero; format failures are still tallied separately so they remain visible.

Output: one directory with report.json (totals, per program, per opcode)
and steps.jsonl (every question's verdict, replay-agnostic - these are
not sequential runs, so the viewer's playback does not apply).
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from emulator import Machine, Memory
from programs import load

from .session import MAX_FORMAT_RETRIES, _writes_json, describe
from .schema import apply_delta, delta_between, diff

MAX_TRACE_STEPS = 5000


def golden_states(program: dict) -> list[Machine]:
    """Every state at which an instruction executes, on the correct path."""
    states = []
    m = Machine(Memory.from_json(program["image"]))
    while not m.halted and len(states) < MAX_TRACE_STEPS:
        states.append(m.copy())
        m.step()
    return states


def ask(backend, program_name: str, step: int, machine: Machine) -> dict:
    """One independent question: state in, verdict out."""
    expected = machine.copy()
    expected.step()

    record = {"program": program_name, "step": step,
              "pc": f"0x{machine.pc:04X}", "op": describe(machine)}

    t0 = time.perf_counter()
    result = None
    for attempt in range(MAX_FORMAT_RETRIES):
        result = backend.step(machine)
        if result.usage:
            record["usage"] = result.usage
        if result.delta is not None:
            break
        record[f"error_{attempt}"] = result.error
    record["ms"] = int((time.perf_counter() - t0) * 1000)

    if result.delta is None:
        record["answered"] = False
        record["transition_ok"] = False
        return record

    try:
        claimed = apply_delta(machine, result.delta)
    except ValueError as error:
        record["answered"] = False
        record["transition_ok"] = False
        record["error"] = str(error)
        return record

    record["answered"] = True
    record["writes"] = _writes_json(result.delta)
    record["cpu"] = claimed.state()
    mismatches = diff(claimed, expected)
    record["transition_ok"] = not mismatches
    if mismatches:
        record["mismatches"] = mismatches
        record["expected"] = {
            "cpu": expected.state(),
            "writes": _writes_json(delta_between(machine, expected)),
        }
    return record


def score(records: list[dict]) -> dict:
    correct = sum(r["transition_ok"] for r in records)
    unanswered = sum(not r["answered"] for r in records)
    return {
        "steps": len(records),
        "correct": correct,
        "wrong": len(records) - correct - unanswered,
        "unanswered": unanswered,
        "accuracy": round(correct / len(records), 4) if records else None,
    }


def run_trace(program_names: list[str], backend, out_dir: Path,
              concurrency: int = 8) -> dict:
    """The whole exam: every golden step of every program, in parallel.

    Idempotent per directory: answers already in steps.jsonl are kept and
    their questions not re-asked, so an interrupted exam resumes by simply
    running the same command again.
    """
    questions = []          # (program, step index, machine)
    for name in program_names:
        for step, machine in enumerate(golden_states(load(name))):
            questions.append((name, step, machine))

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "steps.jsonl"
    records = []
    if log_path.exists():
        with log_path.open(encoding="utf-8") as log:
            records = [json.loads(line) for line in log if line.strip()]
        records = [r for r in records if r["program"] in set(program_names)]
        banked = {(r["program"], r["step"]) for r in records}
        questions = [q for q in questions if (q[0], q[1]) not in banked]
        if records:
            print(f"  resuming: {len(records)} answers banked, "
                  f"{len(questions)} to ask", flush=True)

    wall_start = time.perf_counter()
    done = 0

    # questions are submitted in (program, step) order and futures are
    # consumed in that same order, so the log stays sorted per run;
    # flushing per record means a crashed run keeps what it answered
    with ThreadPoolExecutor(max_workers=concurrency) as pool, \
            log_path.open("a", encoding="utf-8") as log:
        futures = [pool.submit(ask, backend, name, step, machine)
                   for name, step, machine in questions]
        for future in futures:
            record = future.result()
            records.append(record)
            log.write(json.dumps(record) + "\n")
            log.flush()
            done += 1
            if done % 25 == 0 or done == len(questions):
                ok = sum(r["transition_ok"] for r in records)
                print(f"  {done}/{len(questions)} answered, "
                      f"{ok} correct so far", flush=True)

    per_program = {}
    for name in program_names:
        per_program[name] = score([r for r in records
                                   if r["program"] == name])

    per_op: dict[str, dict] = {}
    for record in records:
        bucket = per_op.setdefault(record["op"], {"steps": 0, "correct": 0})
        bucket["steps"] += 1
        bucket["correct"] += record["transition_ok"]

    usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    cost = 0.0
    for record in records:
        for key in usage:
            usage[key] += (record.get("usage") or {}).get(key, 0)
        cost += (record.get("usage") or {}).get("cost", 0)

    report = {
        "mode": "trace",
        "backend": backend.name,
        "programs": per_program,
        "total": score(records),
        "per_op": dict(sorted(per_op.items())),
        "seconds": round(time.perf_counter() - wall_start, 1),
        "usage": usage if any(usage.values()) else None,
        "cost": round(cost, 4) if cost else None,
    }
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    return report


def trace_table(report: dict) -> str:
    lines = [f"{'program':10} {'steps':>5} {'ok':>5} {'acc':>7}"]
    for name, s in report["programs"].items():
        acc = f"{s['accuracy'] * 100:.1f}%" if s["accuracy"] is not None else "-"
        lines.append(f"{name:10} {s['steps']:5} {s['correct']:5} {acc:>7}")
    t = report["total"]
    lines.append(f"{'TOTAL':10} {t['steps']:5} {t['correct']:5} "
                 f"{t['accuracy'] * 100:6.1f}%"
                 + (f"  ({t['unanswered']} unanswered)"
                    if t["unanswered"] else ""))
    if report.get("cost"):
        lines.append(f"cost: ${report['cost']:.4f}  "
                     f"wall: {report['seconds']}s")
    return "\n".join(lines)
