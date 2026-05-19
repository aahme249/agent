from __future__ import annotations

import re

from agents import AgentContext, AgentResult

_SYSTEM = """\
You are a precise execution agent. Use the provided research context to complete the task.
If the task requires Python code, write it in a fenced ```python block. Be concise and correct."""

_CODE_FENCE = re.compile(r"```python\s*(.*?)```", re.DOTALL)


def run(task: str, context: AgentContext) -> AgentResult:
    with context.obs.span("executor", task=task) as span:
        research = context.memory.get("research_context", "")
        critique = context.memory.get("last_critique", "")

        parts = [f"Task: {task}"]
        if research:
            parts.append(f"Research context:\n{research}")
        if critique:
            parts.append(f"Previous critique to address:\n{critique}")

        response = context.gateway.complete(
            messages=[{"role": "user", "content": "\n\n".join(parts)}],
            role="executor",
            system=_SYSTEM,
            max_tokens=2048,
        )

        # run any embedded code blocks
        code_outputs: list[str] = []
        for match in _CODE_FENCE.finditer(response):
            code = match.group(1).strip()
            result = context.tool_registry.invoke(
                "code_runner", agent_role="executor", code=code
            )
            code_outputs.append(result)
            context.obs.log("info", "executor: ran code block", output=result[:200])

        final_output = response
        if code_outputs:
            final_output += "\n\n--- Code output ---\n" + "\n---\n".join(code_outputs)

        context.memory.set("executor_output", final_output)
        context.memory.store_episode("executor", final_output[:500])
        span.events.append({"code_blocks": len(code_outputs)})
        return AgentResult(output=final_output, spans=[span])
