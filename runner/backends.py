"""Backends: the thing that executes one instruction from a state.

`ClaudeBackend` is the point of the project. `OracleBackend` is the emulator
wearing the model's interface - it validates the whole harness end to end
with zero API calls and must produce zero divergences. `FlakyOracle` corrupts
the oracle on a seeded schedule, proving the judge actually catches errors.
"""

from __future__ import annotations

import json
import os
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
                 effort: str | None = None, task: str = TASK,
                 schema=StepDelta, max_tokens: int = 16000,
                 timeout: float = 180.0):
        import anthropic

        self._anthropic = anthropic
        # a step is normally seconds; the SDK default of 10 minutes per
        # attempt turns one hung request into a half-hour silent stall.
        # 180s still leaves room for a genuinely long think, and a timeout
        # surfaces as a format-failure retry instead of a hang. Whole-program
        # mode passes a longer one: there the model executes everything in
        # one answer.
        self._client = anthropic.Anthropic(timeout=timeout, max_retries=2)
        self._system = [{
            "type": "text",
            "text": spec + task,
            "cache_control": {"type": "ephemeral"},
        }]
        self._schema = schema
        self._max_tokens = max_tokens
        self.model = model
        self.effort = effort
        self.name = model if effort is None else f"{model}-{effort}"

    def step(self, machine: Machine, extra: dict | None = None) -> StepResult:
        # extra: fields a mode adds to the state payload (e.g. chaos mode's
        # "report the state after these step counts")
        payload = json.dumps({**state_payload(machine), **(extra or {})},
                             indent=1)
        kwargs = {}
        if self.effort in ("none", "minimal"):
            pass                     # no thinking: answer straight from the state
        elif self.effort is not None:
            kwargs["output_config"] = {"effort": self.effort}

        try:
            response = self._client.messages.parse(
                model=self.model,
                max_tokens=self._max_tokens,
                system=self._system,
                messages=[{"role": "user", "content": payload}],
                output_format=self._schema,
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


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def strict_schema(model_cls) -> dict:
    """Pydantic's JSON schema, tightened for strict structured outputs.

    OpenAI-style strict mode wants every object closed and every property
    required; pydantic emits neither by default. Derived from StepDelta
    rather than hand-written so the two backends can never pin different
    contracts.
    """
    schema = model_cls.model_json_schema()

    def tighten(node) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            for value in node.values():
                tighten(value)
        elif isinstance(node, list):
            for value in node:
                tighten(value)

    tighten(schema)
    return schema


class OpenRouterBackend:
    """One API call per instruction through OpenRouter, a fresh session
    every time - any model on the router, same contract as ClaudeBackend.

    The response is pinned to the StepDelta schema with OpenAI-style
    structured outputs, and require_parameters excludes providers that
    cannot honour response_format - so a format failure means the model
    failed, not that the transport quietly dropped the schema.

    Anthropic models get an explicit cache breakpoint on the system prompt;
    OpenAI, Gemini and DeepSeek cache implicitly. For anything else, check
    the per-step cache_read numbers before committing to a long run.
    """

    def __init__(self, spec: str, model: str, effort: str | None = None,
                 task: str = TASK, schema=StepDelta, max_tokens: int = 16000,
                 timeout: float = 180.0):
        import httpx

        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise SystemExit("OPENROUTER_API_KEY is not set - add it to .env")
        self._schema = schema
        self._max_tokens = max_tokens
        self._client = httpx.Client(
            timeout=timeout,
            headers={"Authorization": f"Bearer {key}",
                     "HTTP-Referer": "https://github.com/llm65",
                     "X-Title": "llm65"})
        self._httpx = httpx

        if model.startswith("anthropic/"):
            system: object = [{"type": "text", "text": spec + task,
                               "cache_control": {"type": "ephemeral"}}]
        else:
            system = spec + task
        self._system = system

        self.model = model
        self.effort = effort
        slug = model.replace("/", "-").replace(":", "-")
        self.name = slug if effort is None else f"{slug}-{effort}"

    def step(self, machine: Machine, extra: dict | None = None) -> StepResult:
        # extra: fields a mode adds to the state payload (e.g. chaos mode's
        # "report the state after these step counts")
        payload = json.dumps({**state_payload(machine), **(extra or {})},
                             indent=1)
        body = {
            "model": self.model,
            "max_tokens": self._max_tokens,
            "messages": [{"role": "system", "content": self._system},
                         {"role": "user", "content": payload}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": self._schema.__name__.lower(), "strict": True,
                "schema": strict_schema(self._schema)}},
            "provider": {"require_parameters": True},
            "usage": {"include": True},
        }
        if self.effort is not None:
            # the unified reasoning knob only knows three levels
            level = {"xhigh": "high", "max": "high"}.get(self.effort,
                                                         self.effort)
            if level == "none":
                # no scratchpad: the answer must come without hidden
                # reasoning. Some reasoning models cannot fully switch it
                # off; usage["reasoning"] shows what actually happened
                body["reasoning"] = {"enabled": False}
            else:
                body["reasoning"] = {"effort": level}

        try:
            response = self._client.post(OPENROUTER_URL, json=body)
        except self._httpx.HTTPError as error:
            return StepResult(delta=None, error=f"transport: {error}")
        if response.status_code != 200:
            return StepResult(delta=None,
                              error=f"http {response.status_code}: "
                                    f"{response.text[:300]}")

        data = response.json()
        if "error" in data:
            return StepResult(delta=None,
                              error=f"api: {str(data['error'])[:300]}")

        raw_usage = data.get("usage") or {}
        details = raw_usage.get("prompt_tokens_details") or {}
        usage = {
            "input": raw_usage.get("prompt_tokens", 0),
            "output": raw_usage.get("completion_tokens", 0),
            "cache_read": details.get("cached_tokens", 0),
            "cache_write": 0,
        }
        if raw_usage.get("cost") is not None:
            usage["cost"] = raw_usage["cost"]
        completion = raw_usage.get("completion_tokens_details") or {}
        if completion.get("reasoning_tokens") is not None:
            usage["reasoning"] = completion["reasoning_tokens"]

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        if message.get("refusal"):
            return StepResult(delta=None, error="refusal", usage=usage)
        if choice.get("finish_reason") == "length":
            return StepResult(delta=None, error="max_tokens", usage=usage)

        text = (message.get("content") or "").strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text[text.index("{"):text.rindex("}") + 1]
        try:
            delta = self._schema.model_validate_json(text)
        except Exception as error:
            return StepResult(delta=None, raw=text[:500],
                              error=f"unparseable: {str(error)[:200]}",
                              usage=usage)
        return StepResult(delta=delta, raw=delta.model_dump_json(),
                          usage=usage)
