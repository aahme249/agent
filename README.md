# Multi-Agent System

A minimal, runnable multi-agent architecture built on the Anthropic SDK. An **Orchestrator** delegates tasks to three specialised sub-agents — Researcher, Executor, and Critic — wired through a shared tool registry, vector-store-backed memory, and guardrails middleware.

## Architecture

```
Orchestrator
  ├── ResearcherAgent   → web_search, vector_store.retrieve
  ├── ExecutorAgent     → code_runner, api_call
  └── CriticAgent       → LLM-as-judge scoring

Shared infrastructure:
  ├── MemoryModule      → short-term (dict), episodic (SQLite), semantic (ChromaDB)
  ├── ToolRegistry      → callable tools with per-agent permission scopes
  ├── VectorStore       → ChromaDB collections
  ├── LLMGateway        → model routing, rate-limit fallback, cost tracking
  ├── ObservabilityLayer → structured JSON span logging
  └── Guardrails        → input/output middleware (length, PII redaction)
```

## Installation

```bash
pip install anthropic chromadb pydantic
```

Set your API key:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

## Usage

```bash
# Single-turn
python -m agents.orchestrator --task "Summarise the key tradeoffs of RAG vs fine-tuning"

# Verbose span logging
LOG_SPANS=1 python -m agents.orchestrator --task "Write and test a binary search in Python"

# Reflexion loop (re-prompts until critic score >= 0.8, max 3 rounds)
python -m agents.orchestrator --task "..." --reflexion --max-rounds 3

# Best-of-N (run executor 3 times, critic picks the best)
python -m agents.orchestrator --task "..." --best-of 3
```

## Models

| Agent | Model |
|---|---|
| Orchestrator | `claude-sonnet-4-6` |
| Researcher / Executor | `claude-haiku-4-5-20251001` |
| Critic | `claude-sonnet-4-6` |
| Fallback (rate limit) | `claude-haiku-4-5-20251001` |

## Key Patterns

**Reflexion** — the Executor is re-prompted with the Critic's structured feedback until `score >= 0.8` or `max_rounds` is reached.

**Best-of-N** — the Executor runs N times in parallel; the Critic ranks all outputs and the highest-scoring one is returned.

**Tool permission scopes** — each agent declares which tools it may call; the registry rejects out-of-scope invocations with a `PermissionError`.

**Semantic memory** — after each session, episodic summaries are embedded into ChromaDB so future sessions can retrieve relevant past context.

## Running Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

## Extending

**New sub-agent:** create `agents/my_agent.py` implementing `run(task, context) -> AgentResult`, register it in `orchestrator.py` under `AGENT_REGISTRY`, and declare its tool permissions in `infra/tool_registry.py`.

**New tool:** create `tools/my_tool.py` with `invoke(**kwargs) -> str`, register it in `ToolRegistry` with a name, description, schema, and `allowed_agents` list.
