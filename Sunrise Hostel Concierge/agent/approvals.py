# Human approval enforced in code. A config decides which tools pause. An approval raised inside a specialist must pause the whole conversation and resume it after the guest decides. The system prompt must not be the only thing asking.

from dataclasses import dataclass
from typing import Any

# Code-enforced approval policy (independent of system prompts)
APPROVAL_REQUIRED_TOOLS: set[str] = {
    "request_stay_transition",
    "place_room_order",
}


@dataclass
class PendingApproval(Exception):
    approval_id: str
    specialist_name: str
    mcp_tool_name: str
    tool_args: dict[str, Any]
    summary_for_guest: str
    orchestrator_partial_context: dict[str, Any]
    guest_request: str

    def __post_init__(self) -> None:
        super().__init__(self.summary_for_guest)