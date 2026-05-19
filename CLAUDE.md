# Multi-Agent System — Claude Code Context

## Project overview

This project is a minimal, runnable example of the multi-agent architecture we designed:
an **orchestrator** that delegates tasks to three specialised sub-agents
(Researcher, Executor, Critic), all wired through a shared tool registry and a
vector-store-backed memory module. The LLM gateway is a thin wrapper around the
Anthropic SDK that enforces model routing and rate limits. Guardrails run as
middleware on every input and output.

Stack: Python 3.11+, Anthropic SDK (`anthropic`), `chromadb` (vector store),
`fastapi` (optional API layer), `pydantic` for schemas.

---

## Architecture

```
Orchestrator
  ├── ResearcherAgent   → web_search tool, vector_store.retrieve
  ├── ExecutorAgent     → code_runner tool, api_call tool
  └── CriticAgent       → evaluate tool (LLM-as-judge prompt)

Shared infrastructure (all agents read/write):
  ├── MemoryModule      → short-term (dict), episodic (SQLite), semantic (ChromaDB)
  ├── ToolRegistry      → manifest of callable tools with permission scopes
  ├── VectorStore       → ChromaDB collection per agent + shared workspace
  ├── LLMGateway        → wraps anthropic.Anthropic(), handles model routing
  ├── ObservabilityLayer → structured span logging (JSON to stdout)
  └── Guardrails        → input/output middleware (PII, schema, policy)
```

Entry point: `python -m agents.orchestrator --task "your task here"`

---

## File layout

```
agents/
  orchestrator.py       # top-level planner, routes tasks, fans in results
  researcher.py         # retrieval-focused sub-agent
  executor.py           # action-focused sub-agent (code, API calls)
  critic.py             # evaluation sub-agent (rubric scoring + critique)

infra/
  memory.py             # MemoryModule: working / episodic / semantic tiers
  tool_registry.py      # ToolRegistry: register, discover, invoke tools
  vector_store.py       # VectorStore: embed, upsert, similarity search
  llm_gateway.py        # LLMGateway: model routing, retries, cost tracking
  observability.py      # ObservabilityLayer: span context manager
  guardrails.py         # Guardrails: input_check / output_check middleware

tools/
  web_search.py         # stub — replace with real search API
  code_runner.py        # subprocess-based Python executor (sandboxed)
  api_call.py           # generic HTTP tool

tests/
  test_orchestrator.py
  test_critic.py

CLAUDE.md               # this file
pyproject.toml
```

---

## Conventions

- Every agent function signature: `agent_fn(task: str, context: AgentContext) -> AgentResult`
- `AgentContext` carries: `memory`, `tool_registry`, `vector_store`, `gateway`, `obs`, `guardrails`
- `AgentResult` carries: `output: str`, `score: float | None`, `critique: str | None`, `spans: list[Span]`
- All LLM calls go through `LLMGateway.complete()` — never call `anthropic.Anthropic()` directly
- All tool invocations go through `ToolRegistry.invoke(name, **kwargs)` — never call tools directly
- Guardrails are applied by the orchestrator before passing input to any agent and after receiving output
- Log every agent call as a span: `with obs.span("researcher", task=task) as s:`

---

## Models

| Use case | Model | Rationale |
|---|---|---|
| Orchestrator planning | `claude-sonnet-4-6` | strong reasoning, cost-efficient |
| Researcher / Executor | `claude-haiku-4-5-20251001` | fast, cheap for tool-use loops |
| Critic (judge) | `claude-sonnet-4-6` | evaluation quality matters |
| Fallback (all) | `claude-haiku-4-5-20251001` | LLMGateway falls back on rate limit |

Set `ANTHROPIC_API_KEY` in env. No other credentials required for the stub version.

---

## Running the example

```bash
# Install
pip install anthropic chromadb pydantic

# Run a single-turn example
python -m agents.orchestrator --task "Summarise the key tradeoffs of RAG vs fine-tuning"

# Run with verbose span output
LOG_SPANS=1 python -m agents.orchestrator --task "Write and test a binary search in Python"

# Run critic-in-loop (Reflexion pattern, max 3 rounds)
python -m agents.orchestrator --task "..." --reflexion --max-rounds 3
```

---

## Key patterns implemented

**Reflexion loop** — orchestrator re-prompts executor with critic's structured feedback
until `critic.score >= 0.8` or `max_rounds` is hit.

**Best-of-N** — pass `--best-of 3` to run executor in parallel and let critic rank outputs.

**Tool permission scopes** — each agent declares allowed tools in its config; registry
rejects out-of-scope calls with a `PermissionError`.

**Semantic memory** — after each session, `MemoryModule.flush_to_vector_store()` embeds
episodic summaries into ChromaDB so future sessions can retrieve relevant past context.

---

## What NOT to do

- Do not add `print()` debug statements inside agent functions — use `obs.log()` instead
- Do not hardcode model strings outside `llm_gateway.py`
- Do not call tools from inside `critic.py` — critic is read-only/eval only
- Do not let orchestrator accumulate unbounded context — call `memory.compact()` after each round
- Guardrails must never be bypassed, even in tests — mock the guardrail, do not remove it

---

## Extending

To add a new sub-agent:
1. Create `agents/my_agent.py` implementing `run(task, context) -> AgentResult`
2. Register it in `orchestrator.py` under `AGENT_REGISTRY`
3. Declare its tool permissions in `infra/tool_registry.py`
4. Add a `CLAUDE.md` entry under ## Architecture

To add a new tool:
1. Create `tools/my_tool.py` with a single `invoke(**kwargs) -> str` function
2. Register in `ToolRegistry` with name, description, schema, and allowed agents
3. Write a unit test in `tests/`
