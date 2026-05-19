from __future__ import annotations

import json

from agents import AgentContext, AgentResult

_SYSTEM = """\
You are a rigorous evaluator. Given a task and a proposed response, score the response on a
0.0–1.0 scale and provide a short critique. Reply with ONLY valid JSON in the form:
{"score": <float>, "critique": "<string>"}
Do not include anything outside the JSON object."""


def run(task: str, context: AgentContext) -> AgentResult:
    with context.obs.span("critic", task=task) as span:
        previous_output = context.memory.get("executor_output", "")
        user_msg = (
            f"Task: {task}\n\nProposed response:\n{previous_output}\n\n"
            "Score and critique this response."
        )
        raw = context.gateway.complete(
            messages=[{"role": "user", "content": user_msg}],
            role="critic",
            system=_SYSTEM,
            max_tokens=512,
        )

        try:
            parsed = json.loads(raw)
            score = float(parsed.get("score", 0.5))
            score = max(0.0, min(1.0, score))
            critique = str(parsed.get("critique", ""))
        except (json.JSONDecodeError, ValueError, KeyError):
            context.obs.log("warn", "critic: failed to parse JSON response", raw=raw[:200])
            score = 0.5
            critique = raw

        context.memory.store_episode("critic", f"score={score} critique={critique[:200]}")
        span.events.append({"score": score})
        return AgentResult(output=critique, score=score, critique=critique, spans=[span])
