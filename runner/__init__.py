"""The AI loop: spec + state in, one instruction's worth of new state out.

Uses `spec` for the prompt prefix and `emulator` as the judge. This is the
only package allowed to depend on both.
"""

from .backends import (ClaudeBackend, FlakyOracle, OpenRouterBackend,
                       OracleBackend, StepResult)
from .loop import run
from .session import Session

__all__ = ["ClaudeBackend", "FlakyOracle", "OpenRouterBackend",
           "OracleBackend", "StepResult", "Session", "run"]
