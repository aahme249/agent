import os

os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-sk-ant-0000")

import json
from unittest.mock import MagicMock

import pytest

from agents import AgentContext, AgentResult
from agents.critic import run
from infra.guardrails import Guardrails
from infra.memory import MemoryModule
from infra.observability import ObservabilityLayer
from infra.tool_registry import ToolRegistry
from infra.vector_store import VectorStore


def make_context(gateway_response: str) -> AgentContext:
    gw = MagicMock()
    gw.complete.return_value = gateway_response
    mem = MemoryModule()
    mem.set("executor_output", "The answer is 42.")
    return AgentContext(
        memory=mem,
        tool_registry=ToolRegistry(),
        vector_store=VectorStore.__new__(VectorStore),
        gateway=gw,
        obs=ObservabilityLayer(),
        guardrails=Guardrails(),
    )


def test_critic_valid_json():
    payload = json.dumps({"score": 0.9, "critique": "Excellent response."})
    ctx = make_context(payload)
    result = run("What is 6x7?", ctx)
    assert isinstance(result, AgentResult)
    assert result.score == pytest.approx(0.9)
    assert result.critique == "Excellent response."


def test_critic_invalid_json_falls_back():
    ctx = make_context("not json at all")
    result = run("What is 6x7?", ctx)
    assert result.score == pytest.approx(0.5)
    assert result.critique == "not json at all"


def test_critic_score_clamped_above_one():
    payload = json.dumps({"score": 1.5, "critique": "Too high."})
    ctx = make_context(payload)
    result = run("task", ctx)
    assert result.score == pytest.approx(1.0)


def test_critic_score_clamped_below_zero():
    payload = json.dumps({"score": -0.3, "critique": "Too low."})
    ctx = make_context(payload)
    result = run("task", ctx)
    assert result.score == pytest.approx(0.0)


def test_critic_returns_agent_result():
    payload = json.dumps({"score": 0.7, "critique": "Decent."})
    ctx = make_context(payload)
    result = run("task", ctx)
    assert isinstance(result, AgentResult)
    assert isinstance(result.output, str)
