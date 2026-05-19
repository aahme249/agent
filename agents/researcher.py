from __future__ import annotations

from agents import AgentContext, AgentResult

_SYSTEM = """\
You are a focused research assistant. Given a task, synthesise the provided search results and
any retrieved context into a concise, factual summary. Cite sources when available."""


def run(task: str, context: AgentContext) -> AgentResult:
    with context.obs.span("researcher", task=task) as span:
        # semantic recall
        prior_docs = context.vector_store.retrieve(task, n_results=3)

        # web search
        raw_search = context.tool_registry.invoke(
            "web_search", agent_role="researcher", query=task, num_results=5
        )

        combined = "\n\n".join(
            filter(None, [
                ("Prior context:\n" + "\n".join(prior_docs)) if prior_docs else "",
                f"Search results:\n{raw_search}",
            ])
        )

        context.memory.set("research_context", combined)

        response = context.gateway.complete(
            messages=[
                {
                    "role": "user",
                    "content": f"Task: {task}\n\n{combined}\n\nProvide a synthesis.",
                }
            ],
            role="researcher",
            system=_SYSTEM,
            max_tokens=1024,
        )

        context.memory.store_episode("researcher", response[:500])
        span.events.append({"output_len": len(response)})
        return AgentResult(output=response, spans=[span])
