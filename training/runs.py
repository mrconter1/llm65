"""Run registry: one directory per training run, self-describing.

    runs/<name>/manifest.json   config, timing, notes, final scores
    runs/<name>/metrics.jsonl   per-eval history
    runs/<name>/opcodes.json    per-opcode accuracy (from diagnose.py)
    runs/<name>/model.pt        weights

A run is only comparable to another if you can see what differed, so the
manifest records the whole config plus free-text notes. The dashboard reads
these directly - no database, no server.
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

RUNS_DIR = Path("runs")


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except Exception:
        return None


def gpu_name() -> str | None:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except Exception:
        pass
    return None


def start(name: str, config, args, params: int) -> Path:
    """Create the run directory and write the initial manifest."""
    directory = RUNS_DIR / name
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {
        "name": name,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "status": "running",
        "params": params,
        "config": asdict(config) if hasattr(config, "__dataclass_fields__")
                  else dict(config.__dict__),
        "hyper": {
            "tier": args.tier, "steps": args.steps,
            "batch_size": args.batch_size, "lr": args.lr,
            "warmup": args.warmup, "workers": args.workers,
        },
        "notes": getattr(args, "notes", "") or "",
        "sequence_tokens": None,
        "git": git_commit(),
        "gpu": gpu_name(),
        "host": platform.node(),
    }
    from .encode import STATE_TOKENS
    manifest["sequence_tokens"] = STATE_TOKENS
    write_manifest(directory, manifest)
    return directory


def write_manifest(directory: Path, manifest: dict) -> None:
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")


def read_manifest(directory: Path) -> dict:
    return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))


def finish(directory: Path, best: float, steps_done: int,
           examples_per_second: float) -> None:
    manifest = read_manifest(directory)
    manifest.update({
        "status": "done",
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "best_exact": best,
        "steps_done": steps_done,
        "examples_per_second": round(examples_per_second, 1),
    })
    write_manifest(directory, manifest)


def index() -> list[dict]:
    """Every run, newest first, with its metrics inlined for the dashboard."""
    runs = []
    if not RUNS_DIR.is_dir():
        return runs
    for directory in sorted(RUNS_DIR.iterdir(), reverse=True):
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            continue
        entry = json.loads(manifest_path.read_text(encoding="utf-8"))
        metrics_path = directory / "metrics.jsonl"
        entry["metrics"] = (
            [json.loads(line) for line
             in metrics_path.read_text(encoding="utf-8").splitlines() if line]
            if metrics_path.is_file() else [])
        opcodes_path = directory / "opcodes.json"
        entry["opcodes"] = (
            json.loads(opcodes_path.read_text(encoding="utf-8"))
            if opcodes_path.is_file() else None)
        runs.append(entry)
    return runs


def build_dashboard(output: Path = Path("runs/index.html")) -> Path:
    """Inline every run into the static dashboard template."""
    template = Path(__file__).parent / "dashboard.html"
    html = template.read_text(encoding="utf-8")
    payload = json.dumps({"runs": index()})
    html = html.replace("/*RUNS_DATA*/null", payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    return output


if __name__ == "__main__":
    path = build_dashboard()
    print(f"wrote {path} ({len(index())} runs)")
