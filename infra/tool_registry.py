from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolDefinition:
    name: str
    description: str
    schema: dict
    fn: Callable
    allowed_agents: list[str] = field(default_factory=list)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(
        self,
        name: str,
        description: str,
        schema: dict,
        fn: Callable,
        allowed_agents: list[str] | None = None,
    ) -> None:
        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            schema=schema,
            fn=fn,
            allowed_agents=allowed_agents or [],
        )

    def discover(self, agent_role: str | None = None) -> list[ToolDefinition]:
        if agent_role is None:
            return list(self._tools.values())
        return [t for t in self._tools.values() if agent_role in t.allowed_agents]

    def invoke(self, name: str, agent_role: str | None = None, **kwargs: Any) -> str:
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' not registered")
        tool = self._tools[name]
        if agent_role and agent_role not in tool.allowed_agents:
            raise PermissionError(
                f"Agent '{agent_role}' is not allowed to invoke tool '{name}'"
            )
        return tool.fn(**kwargs)
