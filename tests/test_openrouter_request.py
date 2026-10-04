"""The OpenRouter request body and usage parsing, checked without the network.

A fake transport captures the JSON the backend would send and answers with
a canned response, so this verifies what reaches the router for each
--effort (in particular that "none" switches reasoning off) and that the
reasoning-token count comes back in usage, which is how a no-scratchpad run
proves it really did not think.

    python tests/test_openrouter_request.py
"""

from __future__ import annotations

import json
import os

from emulator import Machine, Memory
from runner.backends import OpenRouterBackend
from runner.schema import StepDelta, delta_between


class FakeResponse:
    status_code = 200

    def __init__(self, content: str, reasoning_tokens: int):
        self._data = {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40 + reasoning_tokens,
                      "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
                      "cost": 0.001},
        }
        self.text = json.dumps(self._data)

    def json(self):
        return self._data


def main() -> None:
    os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
    m = Machine(Memory.from_json({"0x0600": "A9 41 00"}))
    after = m.copy()
    after.step()
    answer = delta_between(m, after).model_dump_json()

    for effort, expected in [("none", {"enabled": False}),
                             ("minimal", {"effort": "minimal"}),
                             ("high", {"effort": "high"}),
                             ("max", {"effort": "high"}),
                             (None, None)]:
        backend = OpenRouterBackend("spec", model="openai/gpt-6-astra", effort=effort)
        sent = {}

        def post(url, json=None, sent=sent):
            sent.update(json)
            return FakeResponse(answer, 0 if effort == "none" else 123)

        backend._client.post = post
        result = backend.step(m, {"report_after_steps": [1]})
        assert sent.get("reasoning") == expected, (effort, sent.get("reasoning"))
        assert sent["response_format"]["json_schema"]["strict"] is True
        assert '"report_after_steps": [' in sent["messages"][1]["content"]
        assert isinstance(result.delta, StepDelta)
        assert result.usage["reasoning"] == (0 if effort == "none" else 123)
    print("openrouter request: effort none/minimal/high/max/default map correctly; "
          "reasoning tokens recorded")


if __name__ == "__main__":
    main()
