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
            "tier": getattr(args, "tier", None),
            "steps": args.steps, "batch_size": args.batch_size,
            "lr": args.lr, "warmup": args.warmup, "workers": args.workers,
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


#: Plain-language notes for each output head, shown on hover.
HEAD_DOCS = {
    "exact": "Exact match: the fraction of instructions where ALL 17 output "
             "fields are simultaneously correct. This is the real score - the "
             "same all-or-nothing bar Claude is held to. One wrong flag counts "
             "as a wrong step.",
    "field": "Field accuracy: the average across all 17 fields of how often "
             "each individual field is right. Much more forgiving than exact "
             "match - a step can be 16/17 correct and still count here.",
    "pc_hi": "High byte of the program counter after the step.",
    "pc_lo": "Low byte of the program counter. Getting this right means adding "
             "the instruction's length (or a branch offset) to pc - the "
             "model's first taste of arithmetic.",
    "a": "The accumulator after the step. Correct only if the model has "
         "learned the ALU: add, subtract, shift, logic. The hardest register.",
    "x": "The X index register after the step.",
    "y": "The Y index register after the step.",
    "sp": "The stack pointer. Moves on push/pull/JSR/RTS; correct means the "
          "model tracks stack bookkeeping and its page-1 wrap.",
    "n": "Negative flag: bit 7 of the result. Tied to whatever value the "
         "instruction computed.",
    "z": "Zero flag: set when the result is zero.",
    "c": "Carry flag: carry out of add, borrow of subtract, or the bit shifted "
         "out.",
    "v": "Overflow flag: signed overflow on add/subtract.",
    "halted": "Whether the machine halted (BRK). Nearly always false, so this "
              "is easy - the model learns it almost immediately.",
    "w0_hi": "High byte of the first memory address written this step.",
    "w0_lo": "Low byte of the first memory write address.",
    "w0_val": "The byte value written to memory. For a store, this is just A/X/"
              "Y; for a push it involves the stack.",
    "w1_hi": "High byte of the second write address (only JSR writes twice).",
    "w1_lo": "Low byte of the second write address.",
    "w1_val": "Second written byte (JSR's second stack push).",
}


#: Plain-language gloss for each mnemonic - what the instruction is *for*,
#: written for someone who doesn't know 6502 assembly.
MNEMONIC_FRIENDLY = {
    "LDA": ("Load Accumulator", "copy a value into A, the main working "
            "register"),
    "LDX": ("Load X", "copy a value into the X index register"),
    "LDY": ("Load Y", "copy a value into the Y index register"),
    "STA": ("Store Accumulator", "write A out to memory"),
    "STX": ("Store X", "write X out to memory"),
    "STY": ("Store Y", "write Y out to memory"),
    "TAX": ("Transfer A to X", "copy A into X"),
    "TAY": ("Transfer A to Y", "copy A into Y"),
    "TXA": ("Transfer X to A", "copy X into A"),
    "TYA": ("Transfer Y to A", "copy Y into A"),
    "INX": ("Increment X", "add 1 to X"),
    "INY": ("Increment Y", "add 1 to Y"),
    "DEX": ("Decrement X", "subtract 1 from X"),
    "DEY": ("Decrement Y", "subtract 1 from Y"),
    "INC": ("Increment Memory", "add 1 to a byte in memory"),
    "DEC": ("Decrement Memory", "subtract 1 from a byte in memory"),
    "ADC": ("Add with Carry", "add a value to A, plus the carry bit - this is "
            "how the CPU does addition"),
    "SBC": ("Subtract with Carry", "subtract a value from A, honouring the "
            "borrow - the CPU's subtraction"),
    "CMP": ("Compare with A", "subtract a value from A just to set the flags, "
            "throwing the result away - used before a branch"),
    "CPX": ("Compare with X", "like CMP but against the X register"),
    "CPY": ("Compare with Y", "like CMP but against the Y register"),
    "AND": ("Bitwise AND", "keep only the bits set in both A and the operand"),
    "ORA": ("Bitwise OR", "set the bits present in either A or the operand"),
    "EOR": ("Bitwise XOR", "flip the bits of A where the operand's bit is set"),
    "ASL": ("Arithmetic Shift Left", "shift all bits left one place; the top "
            "bit falls into carry - doubles the value"),
    "LSR": ("Logical Shift Right", "shift all bits right one place; the bottom "
            "bit falls into carry - halves the value"),
    "ROL": ("Rotate Left", "shift left through the carry bit, so carry feeds "
            "back into the bottom"),
    "ROR": ("Rotate Right", "shift right through the carry bit"),
    "JMP": ("Jump", "set the program counter - an unconditional goto"),
    "JSR": ("Jump to Subroutine", "call a subroutine: push the return address "
            "on the stack, then jump"),
    "RTS": ("Return from Subroutine", "pop the saved address off the stack and "
            "return to it"),
    "BRK": ("Break", "stop the machine (in this ISA it just halts)"),
    "PHA": ("Push A", "push A onto the stack"),
    "PLA": ("Pull A", "pop the top of the stack back into A"),
    "CLC": ("Clear Carry", "force the carry flag to 0 - usually before an add"),
    "SEC": ("Set Carry", "force the carry flag to 1 - usually before a "
            "subtract"),
    "BEQ": ("Branch if Equal", "jump if the zero flag is set (result was 0)"),
    "BNE": ("Branch if Not Equal", "jump if the zero flag is clear"),
    "BCS": ("Branch if Carry Set", "jump if carry is 1"),
    "BCC": ("Branch if Carry Clear", "jump if carry is 0"),
    "BMI": ("Branch if Minus", "jump if the negative flag is set"),
    "BPL": ("Branch if Plus", "jump if the negative flag is clear"),
}

#: What each addressing mode says about *where the operand comes from*.
MODE_FRIENDLY = {
    "imm": "operand is the literal value in the instruction",
    "zp": "operand is a byte in the first 256 of memory (the fast zero page)",
    "zp,X": "zero-page address plus X, wrapping inside the page",
    "abs": "operand is a full 16-bit memory address",
    "abs,X": "a 16-bit address plus X",
    "abs,Y": "a 16-bit address plus Y",
    "(abs)": "follow a pointer stored at the given address (indirect jump)",
    "(zp),Y": "follow a zero-page pointer, then add Y - the workhorse for "
              "array access",
    "A": "operates directly on the accumulator",
    "rel": "a signed offset added to the program counter",
}


def instruction_glossary() -> dict:
    """opcode label -> friendly description: name, what it does, how it's
    addressed, and the exact effect from the ISA."""
    from isa import CANONICAL, OPS
    glossary = {}
    for _, (mnemonic, mode) in CANONICAL.table.items():
        label = f"{mnemonic} {mode.notation}".strip()
        title, plain = MNEMONIC_FRIENDLY.get(mnemonic, (mnemonic, ""))
        mode_text = MODE_FRIENDLY.get(mode.notation, "")
        parts = [f"{mnemonic} - {title}."]
        if plain:
            parts.append(plain[0].upper() + plain[1:] + ".")
        if mode_text:
            parts.append("Operand: " + mode_text + ".")
        parts.append("Exact effect: " + OPS[mnemonic].doc)
        glossary[label] = " ".join(parts)
    return glossary


def build_dashboard(output: Path = Path("runs/index.html")) -> Path:
    """Inline every run into the static dashboard template."""
    template = Path(__file__).parent / "dashboard.html"
    html = template.read_text(encoding="utf-8")
    payload = json.dumps({
        "runs": index(),
        "head_docs": HEAD_DOCS,
        "glossary": instruction_glossary(),
    })
    html = html.replace("/*RUNS_DATA*/null", payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    return output


def payload() -> dict:
    """The live JSON the dashboard polls."""
    return {"runs": index(), "head_docs": HEAD_DOCS,
            "glossary": instruction_glossary()}


def serve(port: int = 6503) -> None:
    """Live dashboard: re-reads runs/ on every poll, so a training run in
    progress updates the page in place. Static build still works offline."""
    import json as _json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    template = (Path(__file__).parent / "dashboard.html").read_text(
        encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body: bytes, content_type: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/runs.json"):
                self._send(_json.dumps(payload()).encode(), "application/json")
            else:
                self._send(template.encode(), "text/html; charset=utf-8")

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"live dashboard: http://localhost:{port}/  ({len(index())} runs)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(prog="training.runs")
    parser.add_argument("--serve", action="store_true",
                        help="live server that re-reads runs/ as training writes")
    parser.add_argument("--port", type=int, default=6503)
    args = parser.parse_args()
    if args.serve:
        serve(args.port)
    else:
        path = build_dashboard()
        print(f"wrote {path} ({len(index())} runs)")
