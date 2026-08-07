"""Local control server for interactive stepping.

    python -m runner.server            # http://localhost:6502/viewer/

Serves the repo (so the viewer and playground load from the same origin) plus
a small JSON API that drives a Session. With the claude backend, every press
of the viewer's Step button costs exactly one API call.

Stdlib only, single session, localhost tool - not a deployment target.
"""

from __future__ import annotations

import argparse
import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import programs
from spec.render import render

from .backends import ClaudeBackend, FlakyOracle, OracleBackend
from .env import load_env
from .session import Session

REPO_ROOT = Path(__file__).resolve().parent.parent

STATE: dict = {"session": None}


def make_backend(config: dict):
    kind = config.get("backend", "oracle")
    if kind == "oracle":
        return OracleBackend()
    if kind == "flaky":
        return FlakyOracle(error_rate=float(config.get("error_rate", 0.1)),
                           seed=int(config.get("seed", 0)))
    if kind == "claude":
        return ClaudeBackend(render(),
                             model=config.get("model") or "claude-opus-5",
                             effort=config.get("effort") or None)
    raise ValueError(f"unknown backend {kind!r}")


def dump(session: Session) -> dict:
    return {"meta": session.meta(), "records": session.records,
            "report": session.report()}


class Handler(SimpleHTTPRequestHandler):
    server_version = "llm65"

    def log_message(self, fmt, *args):  # quieter than the default
        # args can hold non-strings (send_error passes an HTTPStatus), so
        # format first and filter on the resulting text.
        try:
            message = fmt % args if args else fmt
        except (TypeError, ValueError):
            message = fmt
        if "/api/" in message:
            super().log_message(fmt, *args)

    # -- helpers -----------------------------------------------------------

    def send_json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length) or b"{}")

    # -- routes ------------------------------------------------------------

    def do_GET(self):
        if self.path == "/api/programs":
            return self.send_json({"programs": programs.names()})
        if self.path == "/api/spec":
            from .backends import TASK
            return self.send_json({"system": render() + TASK})
        if self.path == "/api/runs":
            results = REPO_ROOT / "results"
            runs = []
            if results.is_dir():
                for entry in sorted(results.iterdir(), reverse=True):
                    if (entry / "meta.json").is_file():
                        runs.append({
                            "path": f"results/{entry.name}",
                            "done": (entry / "report.json").is_file(),
                        })
            return self.send_json({"runs": runs})
        if self.path == "/api/session":
            session = STATE["session"]
            if session is None:
                return self.send_json({"error": "no session"}, 404)
            return self.send_json(dump(session))
        if self.path == "/":
            self.send_response(302)
            self.send_header("Location", "/viewer/")
            self.end_headers()
            return
        if self.path == "/favicon.ico":
            icon = REPO_ROOT / "viewer" / "favicon.png"
            if icon.is_file():
                body = icon.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
        super().do_GET()

    def do_POST(self):
        try:
            body = self.read_body()
            if self.path == "/api/session":
                backend = make_backend(body)
                STATE["session"] = Session(body["program"], backend,
                                           judge=body.get("judge", True))
                return self.send_json(dump(STATE["session"]))

            session = STATE["session"]
            if session is None:
                return self.send_json({"error": "no session"}, 404)

            if self.path == "/api/session/step":
                for _ in range(int(body.get("count", 1))):
                    if session.step() is None:
                        break
                return self.send_json(dump(session))
            if self.path == "/api/session/poke":
                session.poke(int(body["addr"], 16) & 0xFFFF,
                             int(body["value"], 16) & 0xFF)
                return self.send_json(dump(session))
            if self.path == "/api/session/reset":
                session.reset()
                return self.send_json(dump(session))

            return self.send_json({"error": "unknown endpoint"}, 404)
        except Exception as error:  # surface to the viewer, don't kill server
            return self.send_json({"error": str(error)}, 400)


def main() -> int:
    parser = argparse.ArgumentParser(prog="runner.server")
    parser.add_argument("--port", type=int, default=6502)
    args = parser.parse_args()

    loaded = load_env()
    handler = partial(Handler, directory=str(REPO_ROOT))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"llm65 server: http://localhost:{args.port}/viewer/", flush=True)
    if "ANTHROPIC_API_KEY" in os.environ:
        source = "from .env" if "ANTHROPIC_API_KEY" in loaded else "from environment"
        print(f"claude backend: API key found ({source})", flush=True)
    else:
        print("claude backend: no ANTHROPIC_API_KEY (.env or env var) - "
              "oracle/flaky only", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
