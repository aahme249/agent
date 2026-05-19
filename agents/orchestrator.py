from __future__ import annotations

import argparse
import concurrent.futures
import sys

from agents import AgentContext, AgentResult
from agents import critic, executor, researcher
from infra.guardrails import Guardrails, GuardrailViolation
from infra.llm_gateway import LLMGateway
from infra.memory import MemoryModule
from infra.observability import ObservabilityLayer
from infra.tool_registry import ToolRegistry
from infra.vector_store import VectorStore
from tools import api_call, code_runner, web_search

_SYSTEM = """\
You are an orchestrator. Break the user task into sub-tasks, delegate to researcher and executor,
then return a final synthesised answer based on their outputs."""

AGENT_REGISTRY = {
    "researcher": researcher.run,
    "executor": executor.run,
    "critic": critic.run,
}


def build_context() -> AgentContext:
    obs = ObservabilityLayer()
    vs = VectorStore("shared")
    mem = MemoryModule(vector_store=vs)
    registry = ToolRegistry()

    registry.register(
        "web_search",
        "Search the web for information",
        {"query": "string", "num_results": "int"},
        web_search.invoke,
        allowed_agents=["researcher"],
    )
    registry.register(
        "code_runner",
        "Execute Python code in a subprocess",
        {"code": "string", "timeout": "int"},
        code_runner.invoke,
        allowed_agents=["executor"],
    )
    registry.register(
        "api_call",
        "Make an HTTP request",
        {"url": "string", "method": "string"},
        api_call.invoke,
        allowed_agents=["executor"],
    )

    return AgentContext(
        memory=mem,
        tool_registry=registry,
        vector_store=vs,
        gateway=LLMGateway(),
        obs=obs,
        guardrails=Guardrails(),
    )


def run_task(
    task: str,
    context: AgentContext,
    reflexion: bool = False,
    max_rounds: int = 3,
    best_of: int = 1,
) -> AgentResult:
    context.guardrails.input_check(task)

    with context.obs.span("orchestrator", task=task):
        # research phase
        research_result = researcher.run(task, context)

        # executor phase — best-of-N
        if best_of > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=best_of) as pool:
                futures = [pool.submit(executor.run, task, context) for _ in range(best_of)]
                candidates = [f.result() for f in concurrent.futures.as_completed(futures)]

            # let critic rank the candidates
            best: AgentResult | None = None
            for candidate in candidates:
                context.memory.set("executor_output", candidate.output)
                crit = critic.run(task, context)
                candidate.score = crit.score
                candidate.critique = crit.critique
                if best is None or (candidate.score or 0) > (best.score or 0):
                    best = candidate
            exec_result = best  # type: ignore[assignment]
        else:
            exec_result = executor.run(task, context)

        # reflexion loop
        if reflexion:
            for round_num in range(max_rounds):
                crit_result = critic.run(task, context)
                context.obs.log(
                    "info",
                    "reflexion round",
                    round=round_num + 1,
                    score=crit_result.score,
                )
                if (crit_result.score or 0) >= 0.8:
                    exec_result.score = crit_result.score
                    exec_result.critique = crit_result.critique
                    break
                context.memory.set("last_critique", crit_result.critique)
                exec_result = executor.run(task, context)
                context.memory.compact(max_keys=50)
        else:
            crit_result = critic.run(task, context)
            exec_result.score = crit_result.score
            exec_result.critique = crit_result.critique

        # final synthesis
        synthesis_prompt = (
            f"Task: {task}\n\n"
            f"Research:\n{research_result.output}\n\n"
            f"Execution result:\n{exec_result.output}\n\n"
            "Provide a final, concise answer."
        )
        final_text = context.gateway.complete(
            messages=[{"role": "user", "content": synthesis_prompt}],
            role="orchestrator",
            system=_SYSTEM,
            max_tokens=2048,
        )

        final_text = context.guardrails.output_check(final_text)
        context.memory.flush_to_vector_store()

        return AgentResult(
            output=final_text,
            score=exec_result.score,
            critique=exec_result.critique,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-agent orchestrator")
    parser.add_argument("--task", required=True, help="Task for the agent system")
    parser.add_argument("--reflexion", action="store_true", help="Enable reflexion loop")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--best-of", type=int, default=1)
    args = parser.parse_args()

    context = build_context()
    try:
        result = run_task(
            args.task,
            context,
            reflexion=args.reflexion,
            max_rounds=args.max_rounds,
            best_of=args.best_of,
        )
    except GuardrailViolation as exc:
        print(f"Guardrail violation: {exc}", file=sys.stderr)
        sys.exit(1)

    print(result.output)
    if result.score is not None:
        print(f"\n[score={result.score:.2f}]", file=sys.stderr)


if __name__ == "__main__":
    main()
