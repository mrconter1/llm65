"""Minimal .env loader - no python-dotenv dependency.

Reads KEY=VALUE lines from .env at the repo root into os.environ. Real
environment variables always win; the file only fills gaps. Values may be
quoted; blank lines and # comments are ignored.

The .env file is gitignored - it is exactly where the API key belongs.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_env(path: Path | None = None) -> list[str]:
    """Load the file if present. Returns the names actually set."""
    path = path or REPO_ROOT / ".env"
    loaded: list[str] = []
    if not path.is_file():
        return loaded
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded
