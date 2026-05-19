from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentContext:
    memory: Any
    tool_registry: Any
    vector_store: Any
    gateway: Any
    obs: Any
    guardrails: Any


@dataclass
class AgentResult:
    output: str
    score: float | None = None
    critique: str | None = None
    spans: list = field(default_factory=list)
