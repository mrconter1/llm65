"""Batch free-run: drive a Session to completion, writing files as it goes.

meta.json is written before the first step and steps.jsonl is flushed per
step, so a run in progress can be watched live by anything tailing the
directory - which is exactly what the viewer's follow mode does.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from .schema import state_payload
from .session import Session


def step_line(record: dict) -> str:
    """One human line per step: verdict, latency, tokens, effect."""
    verdict = ("      " if "transition_ok" not in record
               else "  ok  " if record["transition_ok"] else " WRONG")
    ms = record.get("ms")
    latency = f"{ms / 1000:5.1f}s" if ms is not None else "      "
    usage = record.get("usage") or {}
    tokens = f"{usage['output']:5d}tok" if usage else "        "
    cpu = record.get("cpu") or {}
    effect = f"pc>{cpu.get('pc', '?')} a={cpu.get('a', '?')}" if cpu else ""
    writes = record.get("writes") or []
    if writes:
        shown = " ".join(f"[{w['addr']}]={w['value']}" for w in writes[:2])
        effect += f"  {shown}" + (f" +{len(writes) - 2}" if len(writes) > 2
                                  else "")
    for key in record:
        if key.startswith("error"):
            effect += f"  !{record[key]}"
    return (f"step {record['step']:4d}  {record.get('op', '?'):14}"
            f"{verdict} {latency} {tokens}  {effect}")


def run(program_name: str, backend, out_dir: Path, max_steps: int = 1000,
        judge: bool = True, verbose: bool = False) -> dict:
    session = Session(program_name, backend, judge=judge)
    progress = verbose or sys.stdout.isatty()
    wall_start = time.perf_counter()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(
        json.dumps(session.meta(), indent=2), encoding="utf-8")

    with (out_dir / "steps.jsonl").open("w", encoding="utf-8") as log:
        for _ in range(max_steps):
            if verbose:
                payload = json.dumps(state_payload(session.current), indent=1)
                print(f"\n--- step {session.steps} "
                      f"{'-' * 50}\n> state in:\n{payload}", flush=True)
            record = session.step()
            if record is not None:
                log.write(json.dumps(record) + "\n")
                log.flush()
                if verbose:
                    out = json.dumps({"writes": record.get("writes"),
                                      "cpu": record.get("cpu")}, indent=1)
                    print(f"< model out ({record.get('ms', 0) / 1000:.1f}s):"
                          f"\n{out}", flush=True)
                    if record.get("mismatches"):
                        print("x WRONG: " + "; ".join(record["mismatches"]),
                              flush=True)
                elif progress:
                    print(step_line(record), flush=True)
            if session.done:
                break
        else:
            session.ended = "budget"

    if progress:
        wall = time.perf_counter() - wall_start
        report = session.report()
        rate = f", {wall / report['steps']:.1f}s/step" if report["steps"] else ""
        print(f"\n{report['ended']}: {report['steps']} steps in "
              f"{wall:.1f}s{rate}  output={report['output']!r}", flush=True)

    report = session.report()
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    return report


def default_out_dir(program: str, backend_name: str) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    safe = backend_name.replace("/", "-")
    return Path("results") / f"{stamp}-{program}-{safe}"
