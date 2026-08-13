"""Backends: the thing that executes one instruction from a state.

`ClaudeBackend` is the point of the project. `OracleBackend` is the emulator
wearing the model's interface - it validates the whole harness end to end
with zero API calls and must produce zero divergences. `FlakyOracle` corrupts
the oracle on a seeded schedule, proving the judge actually catches errors.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

from emulator import Machine

from .schema import StepDelta, delta_between, state_payload

#: Instructions appended after the rendered spec. Everything here is static
#: across a run, so the whole system prompt is one cacheable prefix.
TASK = """
## The ask

Using the instruction rules, execute exactly one instruction from the
current state. Fetch the byte at `pc`, decode it, apply its effect, and
advance `pc` (or set it per the instruction's own rule for
JMP/JSR/RTS/branches).

Respond with the write delta and the complete new CPU state:

- `writes`: every memory byte this instruction changed, each as
  {"addr": "0xHHHH", "value": "HH"}. Most instructions change no memory.
  A store or a push changes one byte; JSR changes two. Never list a byte
  that did not change - with ONE exception: a write to 0xF001 is always
  listed, even if that byte already held the same value, because it
  appends to the output stream either way.
- `cpu`: the complete CPU state after the instruction, every field.

Execute exactly one instruction. Nothing else.
"""


@dataclass
class StepResult:
    delta: StepDelta | None
    raw: str = ""
    error: str | None = None
    usage: dict | None = None


class OracleBackend:
    """The emulator itself: the perfect model. Zero divergences expected."""

    name = "oracle"

    def step(self, machine: Machine) -> StepResult:
        after = machine.copy()
        after.step()
        return StepResult(delta=delta_between(machine, after))


@dataclass
class FlakyOracle:
    """The oracle, corrupted on a seeded schedule.

    Exists to prove the judge works: a run with error_rate 0.1 must show
    divergences at roughly that rate, attributed to the right steps.
    """

    error_rate: float = 0.1
    seed: int = 0
    name: str = "flaky"
    _rng: random.Random = field(init=False)

    def __post_init__(self):
        self._rng = random.Random(self.seed)

    def step(self, machine: Machine) -> StepResult:
        result = OracleBackend().step(machine)
        if self._rng.random() < self.error_rate:
            cpu = result.delta.cpu
            corruption = self._rng.choice(["flag", "pc", "drop"])
            if corruption == "flag":
                cpu.flags.z ^= 1
            elif corruption == "pc":
                cpu.pc = f"0x{(int(cpu.pc, 16) + 1) & 0xFFFF:04X}"
            elif corruption == "drop" and result.delta.writes:
                result.delta.writes.pop()
        return result


class ClaudeBackend:
    """One API call per instruction, a fresh session every time.

    The system prompt (spec + task) is byte-identical across the run and
    carries the cache breakpoint; only the state payload changes per step.
    Structured outputs pin the response to the StepDelta schema.
    """

    def __init__(self, spec: str, model: str = "claude-opus-5",
                 effort: str | None = None):
        import anthropic

        self._anthropic = anthropic
        # a step is normally seconds; the SDK default of 10 minutes per
        # attempt turns one hung request into a half-hour silent stall.
        # 180s still leaves room for a genuinely long think, and a timeout
        # surfaces as a format-failure retry instead of a hang.
        self._client = anthropic.Anthropic(timeout=180.0, max_retries=2)
        self._system = [{
            "type": "text",
            "text": spec + TASK,
            "cache_control": {"type": "ephemeral"},
        }]
        self.model = model
        self.effort = effort
        self.name = model if effort is None else f"{model}-{effort}"

    def step(self, machine: Machine) -> StepResult:
        payload = json.dumps(state_payload(machine), indent=1)
        kwargs = {}
        if self.effort is not None:
            kwargs["output_config"] = {"effort": self.effort}

        try:
            response = self._client.messages.parse(
                model=self.model,
                max_tokens=16000,
                system=self._system,
                messages=[{"role": "user", "content": payload}],
                output_format=StepDelta,
                **kwargs,
            )
        except self._anthropic.APIError as error:
            return StepResult(delta=None, error=f"api: {error}")

        usage = {
            "input": response.usage.input_tokens,
            "output": response.usage.output_tokens,
            "cache_read": response.usage.cache_read_input_tokens,
            "cache_write": response.usage.cache_creation_input_tokens,
        }
        if response.stop_reason == "refusal":
            return StepResult(delta=None, error="refusal", usage=usage)
        if response.stop_reason == "max_tokens":
            return StepResult(delta=None, error="max_tokens", usage=usage)
        if response.parsed_output is None:
            return StepResult(delta=None, error="unparseable",
                              raw=str(response.content), usage=usage)

        return StepResult(delta=response.parsed_output,
                          raw=response.parsed_output.model_dump_json(),
                          usage=usage)
