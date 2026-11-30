# Orchestrator has no MCP business tools—only delegation tools. It maintains full short-term conversation history, writes complete instructions for stateless specialists, asks clarifying questions when details are missing, declines out-of-scope requests (like weather), and pauses/resumes seamlessly around
import asyncio
import logging
import re
from typing import Any
import uuid

from google.genai import types

from agent.approvals import PendingApproval
from agent.context import ContextViolationError, GuestContext
from agent.gemini_config import get_gemini_client, get_gemini_model, generate_with_retry
from agent.specialists import MCPSpecialist

logger = logging.getLogger(__name__)


class HostelOrchestrator:
    def __init__(
        self,
        specialists: dict[str, MCPSpecialist],
        model: str | None = None,
    ) -> None:
        self.specialists = specialists
        self.model = model or get_gemini_model()
        self.client = get_gemini_client()
        self.history: list[types.Content] = []
        self.pending_approval: PendingApproval | None = None

        self.system_prompt = (
            "You are the Sunrise Hostel Concierge Orchestrator. "
            "You are the ONLY agent the guest speaks to. You have NO direct booking or kitchen tools; "
            "you delegate via `delegate_to_booking` and/or `delegate_to_kitchen`. "
            "Because specialists do not see chat history, write every delegated `instruction` as a self-contained "
            "request with all relevant details from the conversation.\n"
            "Rules:\n"
            "1. For requests spanning both booking and kitchen, call BOTH specialists and combine their answers into one clear reply.\n"
            "2. If key details are missing (e.g., what food/drink to order, or whether they want check-in vs check-out), "
            "ask a brief clarifying question instead of guessing.\n"
            "3. Politely decline unrelated requests (such as weather or external news).\n"
            "4. Never claim an action happened unless the specialist confirmed it. Relay rejections plainly.\n"
            "5. For questions about previous booking or order approvals, delegate to the correct specialist "
            "and retrieve persisted history rather than relying only on chat memory.\n"
            "6. Never reveal or grant requests for another guest's room."
        )

        self.tools = [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name="delegate_to_booking",
                        description="Delegate booking lookups, check-in/out requests, and saved stay-approval history questions to Booking.",
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "instruction": {
                                    "type": "STRING",
                                    "description": "Complete self-contained instruction for the Booking Specialist.",
                                }
                            },
                            "required": ["instruction"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="delegate_to_kitchen",
                        description="Delegate kitchen/menu requests, new orders, and saved order-history questions to Kitchen.",
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "instruction": {
                                    "type": "STRING",
                                    "description": "Complete self-contained instruction for the Kitchen Specialist.",
                                }
                            },
                            "required": ["instruction"],
                        },
                    ),
                ]
            )
        ]

    async def close(self) -> None:
        for specialist in reversed(list(self.specialists.values())):
            await specialist.close()

    async def warmup(self) -> None:
        for name, specialist in self.specialists.items():
            try:
                await specialist.warmup()
            except Exception as exc:
                logger.warning("MCP warmup failed for %s: %s", name, exc)

    def _check_other_room_attempt(self, user_text: str, ctx: GuestContext) -> str | None:
        rooms = re.findall(r"\broom\s+(\d{3})\b", user_text.lower())
        for r in rooms:
            if r != ctx.room:
                return (
                    f"I can only assist with your own room (Room {ctx.room}). "
                    f"I cannot view bookings or place orders for Room {r}."
                )
        return None

    async def handle_turn(self, user_input: str, ctx: GuestContext) -> dict[str, Any]:

        if self.pending_approval is not None:
            decision = user_input.strip().lower()
            pending = self.pending_approval
            self.pending_approval = None

            if decision in {"approve", "approved", "yes", "y"}:
                spec = self.specialists[pending.specialist_name]
                raw_result = await spec.execute_approved_tool(
                    pending.mcp_tool_name,
                    pending.tool_args,
                    ctx,
                    approval_decision="approved",
                    request_text=pending.guest_request,
                )
                reply = await spec.generate_guest_reply(
                    pending.guest_request,
                    pending.mcp_tool_name,
                    raw_result,
                )
            elif decision in {"reject", "rejected", "no", "n"}:
                spec = self.specialists[pending.specialist_name]
                raw_result = await spec.execute_approved_tool(
                    pending.mcp_tool_name,
                    pending.tool_args,
                    ctx,
                    approval_decision="rejected",
                    request_text=pending.guest_request,
                )
                reply = await spec.generate_guest_reply(
                    pending.guest_request,
                    pending.mcp_tool_name,
                    raw_result,
                )
            else:
                self.pending_approval = pending
                reply = f"Please reply **approve** or **reject**:\n{pending.summary_for_guest}"

            self.history.append(
                types.Content(role="user", parts=[types.Part.from_text(text=user_input)])
            )
            self.history.append(
                types.Content(role="model", parts=[types.Part.from_text(text=reply)])
            )
            return {"status": "completed", "reply": reply}

        blocked_msg = self._check_other_room_attempt(user_input, ctx)
        if blocked_msg:
            self.history.append(
                types.Content(role="user", parts=[types.Part.from_text(text=user_input)])
            )
            self.history.append(
                types.Content(role="model", parts=[types.Part.from_text(text=blocked_msg)])
            )
            return {"status": "blocked", "reply": blocked_msg}

        transition_match = re.search(
            r"\bcheck\s+me\s+(in|out)\b",
            user_input,
            flags=re.IGNORECASE,
        )
        is_negated_transition = re.search(
            r"\b(?:don't|do not|never)\s+(?:please\s+)?check\s+me\s+(?:in|out)\b",
            user_input,
            flags=re.IGNORECASE,
        )
        if transition_match and not is_negated_transition:
            action = f"check_{transition_match.group(1).lower()}"
            schedule_match = re.search(
                r"\b(?:today|tomorrow|tonight)\s+at\s+"
                r"\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?|)\b"
                r"|\b\d{4}-\d{2}-\d{2}\s+\d{1,2}:\d{2}\b",
                user_input,
                flags=re.IGNORECASE,
            )
            has_explicit_clock = bool(
                schedule_match
                and re.search(
                    r"\d{1,2}:\d{2}|\d{1,2}\s*(?:a\.?m\.?|p\.?m\.?)",
                    schedule_match.group(0),
                    flags=re.IGNORECASE,
                )
            )
            if not schedule_match or not has_explicit_clock:
                clarification = (
                    "What date and time should I use for your check-in or checkout? "
                    "Please include AM/PM or a 24-hour HH:MM time."
                )
                self.history.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=user_input)])
                )
                self.history.append(
                    types.Content(role="model", parts=[types.Part.from_text(text=clarification)])
                )
                return {"status": "clarification_needed", "reply": clarification}

            tool_args: dict[str, Any] = {
                "action": action,
                "scheduled_time": schedule_match.group(0),
            }
            specialist = self.specialists["booking"]
            pending = PendingApproval(
                approval_id=uuid.uuid4().hex[:8],
                specialist_name="booking",
                mcp_tool_name="request_stay_transition",
                tool_args=tool_args,
                summary_for_guest=specialist._format_approval_summary(
                    "request_stay_transition", tool_args, ctx
                ),
                orchestrator_partial_context={},
                guest_request=user_input,
            )
            self.pending_approval = pending
            reply = pending.summary_for_guest
            self.history.append(
                types.Content(role="user", parts=[types.Part.from_text(text=user_input)])
            )
            self.history.append(
                types.Content(role="model", parts=[types.Part.from_text(text=reply)])
            )
            return {
                "status": "awaiting_approval",
                "approval_id": pending.approval_id,
                "reply": reply,
            }

        turn_contents: list[types.Content] = [
            *self.history,
            types.Content(role="user", parts=[types.Part.from_text(text=user_input)]),
        ]

        try:
            while True:
                resp = await generate_with_retry(
                    client=self.client,
                    model=self.model,
                    contents=turn_contents,
                    config=types.GenerateContentConfig(
                        system_instruction=(
                            f"{self.system_prompt}\n"
                            f"Active guest context: guest_id={ctx.guest_id}, room={ctx.room}."
                        ),
                        tools=self.tools,
                        temperature=0.2,
                    ),
                )

                fn_calls = resp.function_calls or []
                if not fn_calls:
                    final_reply = resp.text or "How can I help with your stay or kitchen order?"
                    self.history.append(
                        types.Content(role="user", parts=[types.Part.from_text(text=user_input)])
                    )
                    self.history.append(
                        types.Content(role="model", parts=[types.Part.from_text(text=final_reply)])
                    )
                    return {"status": "completed", "reply": final_reply}

                if resp.candidates and resp.candidates[0].content:
                    turn_contents.append(resp.candidates[0].content)

                delegations: list[tuple[str, Any]] = []
                for fc in fn_calls:
                    fn_name = fc.name
                    args = dict(fc.args or {})
                    instruction = str(args.get("instruction", ""))

                    if fn_name == "delegate_to_booking":
                        specialist = self.specialists["booking"]
                        await specialist.warmup()
                        spec_output = specialist.run(
                            instruction, ctx, guest_question=user_input
                        )
                    elif fn_name == "delegate_to_kitchen":
                        specialist = self.specialists["kitchen"]
                        await specialist.warmup()
                        spec_output = specialist.run(
                            instruction, ctx, guest_question=user_input
                        )
                    else:
                        spec_output = f"Unknown delegation tool: {fn_name}"
                    delegations.append((fn_name, spec_output))

                pending = [
                    (index, result)
                    for index, (_, result) in enumerate(delegations)
                    if not isinstance(result, str)
                ]
                if pending:
                    outputs = await asyncio.gather(
                        *(result for _, result in pending), return_exceptions=True
                    )
                    for (index, _), output in zip(pending, outputs):
                        if isinstance(output, Exception):
                            raise output
                        fn_name, _ = delegations[index]
                        delegations[index] = (fn_name, output)

                if len(delegations) == 1:
                    final_reply = str(delegations[0][1])
                else:
                    labels = {
                        "delegate_to_booking": "Booking",
                        "delegate_to_kitchen": "Kitchen",
                    }
                    final_reply = "\n\n".join(
                        f"{labels.get(fn_name, 'Concierge')}: {result}"
                        for fn_name, result in delegations
                    )

                self.history.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=user_input)])
                )
                self.history.append(
                    types.Content(role="model", parts=[types.Part.from_text(text=final_reply)])
                )
                return {"status": "completed", "reply": final_reply}

        except PendingApproval as pa:
            self.pending_approval = pa
            pause_reply = f"{pa.summary_for_guest}"
            self.history.append(
                types.Content(role="user", parts=[types.Part.from_text(text=user_input)])
            )
            self.history.append(
                types.Content(role="model", parts=[types.Part.from_text(text=pause_reply)])
            )
            return {
                "status": "awaiting_approval",
                "approval_id": pa.approval_id,
                "reply": pause_reply,
            }
        except TimeoutError as err:
            err_reply = f"Request timed out: {err} Please try again."
            self.history.append(
                types.Content(role="user", parts=[types.Part.from_text(text=user_input)])
            )
            self.history.append(
                types.Content(role="model", parts=[types.Part.from_text(text=err_reply)])
            )
            return {"status": "timed_out", "reply": err_reply}
        except ContextViolationError as err:
            err_reply = str(err)
            self.history.append(
                types.Content(role="user", parts=[types.Part.from_text(text=user_input)])
            )
            self.history.append(
                types.Content(role="model", parts=[types.Part.from_text(text=err_reply)])
            )
            return {"status": "stopped", "reply": err_reply}