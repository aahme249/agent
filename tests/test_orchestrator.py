import os

os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-sk-ant-0000")

import json
from unittest.mock import MagicMock, patch

import pytest

from agents import AgentContext, AgentResult
from agents.orchestrator import run_task
from infra.guardrails import Guardrails, GuardrailViolation
from infra.memory import MemoryModule
from infra.observability import ObservabilityLayer
from infra.tool_registry import ToolRegistry
from infra.vector_store import VectorStore
from tools import web_search


def make_context(gateway_side_effect=None, gateway_return=None) -> AgentContext:
    gw = MagicMock()
    if gateway_side_effect:
        gw.complete.side_effect = gateway_side_effect
    else:
        gw.complete.return_value = gateway_return or "synthesised answer"

    registry = ToolRegistry()
    registry.register(
        "web_search",
        "search",
        {},
        web_search.invoke,
        allowed_agents=["researcher"],
    )
    registry.register(
        "code_runner",
        "run code",
        {},
        lambda **kw: "(no output)",
        allowed_agents=["executor"],
    )
    registry.register(
        "api_call",
        "http",
        {},
        lambda **kw: "{}",
        allowed_agents=["executor"],
    )

    vs = VectorStore.__new__(VectorStore)
    vs._client = None
    vs._collection = None

    return AgentContext(
        memory=MemoryModule(),
        tool_registry=registry,
        vector_store=vs,
        gateway=gw,
        obs=ObservabilityLayer(),
        guardrails=Guardrails(),
    )


def _critic_json(score: float) -> str:
    return json.dumps({"score": score, "critique": "ok"})


def test_run_task_basic():
    responses = [
        "research summary",       # researcher
        "executor output",         # executor
        _critic_json(0.85),        # critic
        "final synthesis",         # orchestrator
    ]
    ctx = make_context(gateway_side_effect=responses)
    result = run_task("Explain RAG", ctx)
    assert result.output == "final synthesis"
    assert result.score == pytest.approx(0.85)


def test_run_task_guardrail_blocks_long_input():
    ctx = make_context(gateway_return="x")
    with pytest.raises(GuardrailViolation):
        run_task("a" * 200_000, ctx)


def test_run_task_reflexion_stops_at_threshold():
    """Reflexion loop should stop after first critic pass if score >= 0.8."""
    responses = [
        "research",                # researcher
        "exec v1",                 # executor round 1
        _critic_json(0.9),         # critic round 1 — above threshold
        "final answer",            # orchestrator synthesis
    ]
    ctx = make_context(gateway_side_effect=responses)
    result = run_task("task", ctx, reflexion=True, max_rounds=3)
    assert result.score == pytest.approx(0.9)


def test_run_task_reflexion_runs_multiple_rounds():
    """Reflexion loops until threshold or max_rounds."""
    responses = [
        "research",                # researcher
        "exec v1",                 # executor round 1
        _critic_json(0.4),         # critic round 1 — below threshold
        "exec v2",                 # executor round 2
        _critic_json(0.6),         # critic round 2 — below threshold
        "exec v3",                 # executor round 3
        _critic_json(0.85),        # critic round 3 — at/above threshold
        "final answer",            # orchestrator synthesis
    ]
    ctx = make_context(gateway_side_effect=responses)
    result = run_task("task", ctx, reflexion=True, max_rounds=3)
    assert result.score == pytest.approx(0.85)
