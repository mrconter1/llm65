"""CLI for the AI loop.

    python -m runner vector --backend oracle
    python -m runner sum5 --backend flaky --error-rate 0.1
    python -m runner vector                      # the real thing
    python -m runner sum5 --effort low
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import programs
from spec.render import render

from .backends import ClaudeBackend, FlakyOracle, OracleBackend
from .loop import default_out_dir, run


def main() -> int:
    parser = argparse.ArgumentParser(prog="runner")
    parser.add_argument("program", choices=programs.names())
    parser.add_argument("--backend", choices=["claude", "oracle", "flaky"],
                        default="claude")
    parser.add_argument("--model", default="claude-opus-5")
    parser.add_argument("--effort",
                        choices=["low", "medium", "high", "xhigh", "max"],
                        default=None, help="omit for the API default")
    parser.add_argument("--error-rate", type=float, default=0.1,
                        help="flaky backend only")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.backend == "oracle":
        backend = OracleBackend()
    elif args.backend == "flaky":
        backend = FlakyOracle(error_rate=args.error_rate, seed=args.seed)
    else:
        backend = ClaudeBackend(render(), model=args.model,
                                effort=args.effort)

    out_dir = args.out or default_out_dir(args.program, backend.name)
    report = run(args.program, backend, out_dir, max_steps=args.max_steps)

    print(json.dumps(report, indent=2))
    print(f"\nlogs: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
