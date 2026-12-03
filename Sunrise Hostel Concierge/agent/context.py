# Agent Context Security Guard: Can not access the details of other guests or rooms. Only the authenticated guest can access their own room and details.

from dataclasses import dataclass


class ContextViolationError(Exception):
    """Raised when a requested room or guest conflicts with authenticated session context."""


@dataclass(frozen=True)
class GuestContext:
    guest_id: str
    room: str

    def assert_room_matches(self, requested_room: str | None) -> None:
        if requested_room and str(requested_room).strip() != self.room:
            raise ContextViolationError(
                f"Access denied: you are authenticated for room {self.room} and cannot access room {requested_room}."
            )