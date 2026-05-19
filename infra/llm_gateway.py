from __future__ import annotations

import time
from dataclasses import dataclass, field

import anthropic

_MODELS: dict[str, str] = {
    "orchestrator": "claude-sonnet-4-6",
    "researcher": "claude-haiku-4-5-20251001",
    "executor": "claude-haiku-4-5-20251001",
    "critic": "claude-sonnet-4-6",
    "fallback": "claude-haiku-4-5-20251001",
}


@dataclass
class CostTracker:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    _costs: list[dict] = field(default_factory=list)

    def record(self, role: str, model: str, usage: anthropic.types.Usage) -> None:
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.calls += 1
        self._costs.append(
            {
                "role": role,
                "model": model,
                "input": usage.input_tokens,
                "output": usage.output_tokens,
            }
        )


class LLMGateway:
    def __init__(self) -> None:
        self._client = anthropic.Anthropic()
        self.cost_tracker = CostTracker()

    def complete(
        self,
        messages: list[dict],
        role: str = "fallback",
        system: str | None = None,
        max_tokens: int = 2048,
    ) -> str:
        model = _MODELS.get(role, _MODELS["fallback"])
        kwargs: dict = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": messages,
        }
        if system:
            kwargs["system"] = system

        try:
            response = self._client.messages.create(**kwargs)
        except anthropic.RateLimitError:
            fallback_model = _MODELS["fallback"]
            kwargs["model"] = fallback_model
            time.sleep(1)
            response = self._client.messages.create(**kwargs)
            model = fallback_model

        self.cost_tracker.record(role, model, response.usage)
        return response.content[0].text
