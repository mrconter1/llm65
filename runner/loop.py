"""Batch free-run: drive a Session to completion, writing files as it goes.

meta.json is written before the first step and steps.jsonl is flushed per
step, so a run in progress can be watched live by anything tailing the
directory - which is exactly what the viewer's follow mode does.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .session import Session


def run(program_name: str, backend, out_dir: Path,
        max_steps: int = 1000) -> dict:
    session = Session(program_name, backend)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(
        json.dumps(session.meta(), indent=2), encoding="utf-8")

    with (out_dir / "steps.jsonl").open("w", encoding="utf-8") as log:
        for _ in range(max_steps):
            record = session.step()
            if record is not None:
                log.write(json.dumps(record) + "\n")
                log.flush()
            if session.done:
                break
        else:
            session.ended = "budget"

    report = session.report()
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    return report


def default_out_dir(program: str, backend_name: str) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    safe = backend_name.replace("/", "-")
    return Path("results") / f"{stamp}-{program}-{safe}"
