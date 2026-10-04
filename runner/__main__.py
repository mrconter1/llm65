"""CLI for the AI loop.

    python -m runner vector --backend oracle
    python -m runner sum5 --backend flaky --error-rate 0.1
    python -m runner vector                        # the real thing
    python -m runner suite --model claude-sonnet-5 # the five short programs
    python -m runner all                           # everything, small to large
    python -m runner sum5 dispatch --effort low    # any explicit list
    python -m runner suite --backend openrouter --model x-ai/grok-4.5
    python -m runner all --trace --concurrency 16  # golden-trace exam
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import programs
from spec.render import render

from .backends import (ClaudeBackend, FlakyOracle, OpenRouterBackend,
                       OracleBackend)
from .env import load_env
from .loop import default_out_dir, run

#: The five short coverage programs, runnable as "suite".
SUITE = ["countdown", "logic", "signs", "hej", "stack"]

#: Preferred execution order for "all": smallest program first. Note that
#: "all" really is all of them - pi15 alone is ~2650 steps.
ORDER = ["vector", "logic", "signs", "countdown", "stack", "hej",
         "sum5", "dispatch", "mixed", "pi", "pi15"]


def expand(tokens: list[str], parser: argparse.ArgumentParser) -> list[str]:
    names = programs.names()
    selected: list[str] = []
    for token in tokens:
        if token == "suite":
            selected += SUITE
        elif token == "all":
            selected += [p for p in ORDER if p in names]
            selected += sorted(set(names) - set(ORDER))
        elif token in names:
            selected.append(token)
        else:
            parser.error(f"unknown program {token!r} - choose from: "
                         f"{', '.join(names)}, suite, all")
    seen: set[str] = set()
    return [p for p in selected if not (p in seen or seen.add(p))]


def summary_table(reports: list[dict]) -> str:
    lines = [f"{'program':10} {'steps':>5} {'ok':>5} {'acc':>6} {'div':>5} "
             f"{'time':>8}  output"]
    for r in reports:
        acc = (f"{r['transition_accuracy'] * 100:.0f}%"
               if r["transition_accuracy"] is not None else "-")
        ok = r["transitions_ok"] if r["transitions_ok"] is not None else "-"
        div = (r["first_divergence"]
               if r["first_divergence"] is not None else "-")
        lines.append(f"{r['program']:10} {r['steps']:5} {ok!s:>5} {acc:>6} "
                     f"{div!s:>5} {r['seconds']:7.1f}s  {r['output']!r}")
    steps = sum(r["steps"] for r in reports)
    seconds = sum(r["seconds"] for r in reports)
    judged = [r for r in reports if r["transitions_ok"] is not None]
    if judged:
        ok = sum(r["transitions_ok"] for r in judged)
        judged_steps = sum(r["steps"] for r in judged)
        accuracy = f"{ok / judged_steps * 100:.1f}%" if judged_steps else "-"
        lines.append(f"{'TOTAL':10} {steps:5} {ok:5} {accuracy:>6} "
                     f"{'':>5} {seconds:7.1f}s")
    else:
        lines.append(f"{'TOTAL':10} {steps:5} {'':>5} {'':>6} "
                     f"{'':>5} {seconds:7.1f}s")
    return "\n".join(lines)


def main() -> int:
    load_env()
    parser = argparse.ArgumentParser(prog="runner")
    parser.add_argument("programs", nargs="+", metavar="program",
                        help="program name(s), or 'suite' (five short "
                             "programs) or 'all' (everything, small first)")
    parser.add_argument("--backend",
                        choices=["claude", "openrouter", "oracle", "flaky",
                                 "local"],
                        default="claude")
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="local backend: trained executor checkpoint")
    parser.add_argument("--model", default="claude-opus-5")
    parser.add_argument("--effort",
                        choices=["none", "minimal", "low", "medium", "high", "xhigh",
                                 "max"],
                        default=None, help="omit for the API default")
    parser.add_argument("--error-rate", type=float, default=0.1,
                        help="flaky backend only")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--no-judge", action="store_true",
                        help="model only: no grading, no golden trace, and "
                             "the run no longer ends on an unknown opcode")
    parser.add_argument("--trace", action="store_true",
                        help="teacher-forced exam: every golden step of the "
                             "selected programs as an independent question, "
                             "asked in parallel - identical for every model")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="trace mode: parallel questions in flight")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="print each step's full exchange: the state "
                             "payload sent and the delta returned")
    parser.add_argument("--out", type=Path, default=None,
                        help="output directory (with several programs, "
                             "each gets a subdirectory)")
    args = parser.parse_args()

    selected = expand(args.programs, parser)

    if args.backend == "oracle":
        backend = OracleBackend()
    elif args.backend == "flaky":
        backend = FlakyOracle(error_rate=args.error_rate, seed=args.seed)
    elif args.backend == "local":
        if args.checkpoint is None:
            parser.error("--backend local needs --checkpoint")
        from training.backend import LocalBackend
        backend = LocalBackend(args.checkpoint)
    elif args.backend == "openrouter":
        if "/" not in args.model:
            parser.error("--backend openrouter needs a full slug, e.g. "
                         "--model deepseek/deepseek-v4-flash-0731")
        backend = OpenRouterBackend(render(), model=args.model,
                                    effort=args.effort)
    else:
        backend = ClaudeBackend(render(), model=args.model,
                                effort=args.effort)

    if args.trace:
        from .trace import run_trace, trace_table
        stamp = time.strftime("%Y%m%d-%H%M%S")
        out_dir = args.out or Path("results") / f"{stamp}-trace-{backend.name}"
        print(f"trace exam: {len(selected)} programs, "
              f"concurrency {args.concurrency} ({backend.name})", flush=True)
        report = run_trace(selected, backend, out_dir,
                           concurrency=args.concurrency)
        print(f"logs: {out_dir}\n\n{trace_table(report)}")
        return 0

    reports = []
    for program in selected:
        if args.out is not None:
            out_dir = args.out / program if len(selected) > 1 else args.out
        else:
            out_dir = default_out_dir(program, backend.name)
        if len(selected) > 1:
            print(f"\n=== {program} ({backend.name}) ===", flush=True)
        report = run(program, backend, out_dir, max_steps=args.max_steps,
                     judge=not args.no_judge, verbose=args.verbose)
        print(f"logs: {out_dir}", flush=True)
        reports.append(report)

    if len(reports) > 1:
        print(f"\n{summary_table(reports)}")
    else:
        print(json.dumps(reports[0], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
