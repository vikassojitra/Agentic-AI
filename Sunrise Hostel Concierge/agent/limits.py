# Limits for every agent. Cap model calls per request for each agent, and cap how many times each tool (including each specialist) can run per request. Both stop with a clear message.

from agent.gemini_config import get_max_model_calls, get_max_tool_calls_per_tool


class LimitExceededError(Exception):
    """Raised when an agent exceeds model call or tool call limits for a single turn."""


class TurnBudget:
    def __init__(
        self,
        max_model_calls: int | None = None,
        max_tool_calls_per_tool: int | None = None,
    ) -> None:
        self.max_model_calls = (
            get_max_model_calls() if max_model_calls is None else max_model_calls
        )
        self.max_tool_calls_per_tool = (
            get_max_tool_calls_per_tool()
            if max_tool_calls_per_tool is None
            else max_tool_calls_per_tool
        )
        self.model_calls: dict[str, int] = {}
        self.tool_calls: dict[str, int] = {}

    def record_model_call(self, agent_name: str) -> None:
        count = self.model_calls.get(agent_name, 0) + 1
        if count > self.max_model_calls:
            raise LimitExceededError(
                f"Stopped: '{agent_name}' reached the limit of {self.max_model_calls} model calls for this request."
            )
        self.model_calls[agent_name] = count

    def record_tool_call(self, tool_name: str) -> None:
        count = self.tool_calls.get(tool_name, 0) + 1
        if count > self.max_tool_calls_per_tool:
            raise LimitExceededError(
                f"Stopped: tool '{tool_name}' reached the limit of {self.max_tool_calls_per_tool} calls for this request."
            )
        self.tool_calls[tool_name] = count