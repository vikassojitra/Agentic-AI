# Orchestrator has no MCP business tools—only delegation tools. It maintains full short-term conversation history, writes complete instructions for stateless specialists, asks clarifying questions when details are missing, declines out-of-scope requests (like weather), and pauses/resumes seamlessly around approvals.

import asyncio
import logging
import re
from typing import Any

from google.genai import types

from agent.approvals import PendingApproval
from agent.context import ContextViolationError, GuestContext
from agent.gemini_config import (
    generate_with_retry,
    get_gemini_client,
    get_gemini_model,
    get_max_model_calls,
    get_max_tool_calls_per_tool,
)
from agent.limits import LimitExceededError, TurnBudget
from agent.specialists import MCPSpecialist

logger = logging.getLogger(__name__)


class HostelOrchestrator:
    def __init__(
        self,
        specialists: dict[str, MCPSpecialist],
        model: str | None = None,
        max_model_calls: int | None = None,
        max_tool_calls_per_tool: int | None = None,
    ) -> None:
        self.specialists = specialists
        self.model = model or get_gemini_model()
        self.client = get_gemini_client()
        self.max_model_calls = (
            get_max_model_calls() if max_model_calls is None else max_model_calls
        )
        self.max_tool_calls_per_tool = (
            get_max_tool_calls_per_tool()
            if max_tool_calls_per_tool is None
            else max_tool_calls_per_tool
        )
        self.history: list[types.Content] = []
        self.pending_approval: PendingApproval | None = None

        self.system_prompt = (
            "You are the Sunrise Hostel Concierge Orchestrator. "
            "You are the ONLY agent the guest speaks to. You have NO direct booking or kitchen tools; "
            "you delegate via `delegate_to_booking` and/or `delegate_to_kitchen`. "
            "Because specialists do not see chat history, write every delegated `instruction` as a self-contained "
            "request with all relevant details from the conversation.\n"
            "Rules:\n"
            "1. For requests spanning both booking and kitchen, call BOTH specialists in parallel and merge their facts into one natural, polite combined reply for the guest.\n"
            "2. Distinguish informational questions (e.g., 'I check out at 7 am tomorrow, can I get breakfast ready?') from action requests. "
            "For informational/planning questions, instruct Booking to check current booking/checkout details (do NOT trigger a checkout action) "
            "and instruct Kitchen to check breakfast hours, availability, and breakfast menu options (do NOT ask for order items/quantities).\n"
            "3. Only ask clarifying questions when the guest is explicitly trying to place an order without items/quantities or schedule a check-in/out without a date.\n"
            "4. Politely decline unrelated requests (such as weather or external news).\n"
            "5. Never claim an action happened unless the specialist confirmed it. Relay rejections plainly.\n"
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

    def _record_turn(self, user_input: str, reply: str) -> None:
        self.history.append(
            types.Content(role="user", parts=[types.Part.from_text(text=user_input)])
        )
        self.history.append(
            types.Content(role="model", parts=[types.Part.from_text(text=reply)])
        )

    async def handle_turn(self, user_input: str, ctx: GuestContext) -> dict[str, Any]:
        budget = TurnBudget(
            max_model_calls=self.max_model_calls,
            max_tool_calls_per_tool=self.max_tool_calls_per_tool,
        )

        if self.pending_approval is not None:
            decision = user_input.strip().lower()
            pending = self.pending_approval
            self.pending_approval = None

            if decision in {"approve", "approved", "yes", "y"}:
                spec = self.specialists[pending.specialist_name]
                budget.record_tool_call(pending.mcp_tool_name)
                raw_result = await spec.execute_approved_tool(
                    pending.mcp_tool_name,
                    pending.tool_args,
                    ctx,
                    approval_decision="approved",
                    request_text=pending.guest_request,
                )
                budget.record_model_call(f"reply:{pending.specialist_name}")
                approval_reply = await spec.generate_guest_reply(
                    pending.guest_request,
                    pending.mcp_tool_name,
                    raw_result,
                )
            elif decision in {"reject", "rejected", "no", "n"}:
                spec = self.specialists[pending.specialist_name]
                budget.record_tool_call(pending.mcp_tool_name)
                raw_result = await spec.execute_approved_tool(
                    pending.mcp_tool_name,
                    pending.tool_args,
                    ctx,
                    approval_decision="rejected",
                    request_text=pending.guest_request,
                )
                budget.record_model_call(f"reply:{pending.specialist_name}")
                approval_reply = await spec.generate_guest_reply(
                    pending.guest_request,
                    pending.mcp_tool_name,
                    raw_result,
                )
            else:
                self.pending_approval = pending
                reply = f"Please reply **approve** or **reject**:\n{pending.summary_for_guest}"
                self._record_turn(user_input, reply)
                return {"status": "awaiting_approval", "reply": reply}

            prior_parts = [
                f"{'Booking' if name == 'delegate_to_booking' else 'Kitchen'}: {text}"
                for name, text in pending.orchestrator_partial_context.get(
                    "completed_delegations", []
                )
            ]
            reply = (
                "\n\n".join(prior_parts + [approval_reply]) if prior_parts else approval_reply
            )
            self._record_turn(user_input, reply)
            return {"status": "completed", "reply": reply}

        blocked_msg = self._check_other_room_attempt(user_input, ctx)
        if blocked_msg:
            self._record_turn(user_input, blocked_msg)
            return {"status": "blocked", "reply": blocked_msg}

        turn_contents: list[types.Content] = [
            *self.history,
            types.Content(role="user", parts=[types.Part.from_text(text=user_input)]),
        ]

        try:
            while True:
                budget.record_model_call("orchestrator")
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
                    self._record_turn(user_input, final_reply)
                    return {"status": "completed", "reply": final_reply}

                if resp.candidates and resp.candidates[0].content:
                    turn_contents.append(resp.candidates[0].content)

                completed_results: list[tuple[str, str]] = []
                coros: list[tuple[str, Any]] = []

                for fc in fn_calls:
                    fn_name = fc.name or ""
                    budget.record_tool_call(fn_name)
                    args = dict(fc.args or {})
                    instruction = str(args.get("instruction", ""))

                    if fn_name == "delegate_to_booking":
                        specialist = self.specialists["booking"]
                        await specialist.warmup()
                        coros.append(
                            (
                                fn_name,
                                specialist.run(
                                    instruction,
                                    ctx,
                                    guest_question=user_input,
                                    budget=budget,
                                ),
                            )
                        )
                    elif fn_name == "delegate_to_kitchen":
                        specialist = self.specialists["kitchen"]
                        await specialist.warmup()
                        coros.append(
                            (
                                fn_name,
                                specialist.run(
                                    instruction,
                                    ctx,
                                    guest_question=user_input,
                                    budget=budget,
                                ),
                            )
                        )
                    else:
                        completed_results.append((fn_name, f"Unknown delegation tool: {fn_name}"))

                gathered = await asyncio.gather(
                    *(coro for _, coro in coros), return_exceptions=True
                )
                for (fn_name, _), outcome in zip(coros, gathered):
                    if isinstance(outcome, BaseException):
                        if isinstance(outcome, PendingApproval):
                            outcome.orchestrator_partial_context = {
                                "completed_delegations": completed_results,
                                "user_input": user_input,
                            }
                        raise outcome
                    completed_results.append((fn_name, str(outcome)))

                if len(completed_results) == 1:
                    final_reply = completed_results[0][1]
                else:
                    labels = {
                        "delegate_to_booking": "Booking",
                        "delegate_to_kitchen": "Kitchen",
                    }
                    final_reply = "\n\n".join(
                        f"{labels.get(fn_name, 'Concierge')}: {result}"
                        for fn_name, result in completed_results
                    )

                self._record_turn(user_input, final_reply)
                return {"status": "completed", "reply": final_reply}

        except PendingApproval as pa:
            self.pending_approval = pa
            pause_reply = pa.summary_for_guest
            self._record_turn(user_input, pause_reply)
            return {
                "status": "awaiting_approval",
                "approval_id": pa.approval_id,
                "reply": pause_reply,
            }
        except LimitExceededError as err:
            err_reply = str(err)
            self._record_turn(user_input, err_reply)
            return {"status": "limit_exceeded", "reply": err_reply}
        except TimeoutError as err:
            err_reply = f"Request timed out: {err} Please try again."
            self._record_turn(user_input, err_reply)
            return {"status": "timed_out", "reply": err_reply}
        except ContextViolationError as err:
            err_reply = str(err)
            self._record_turn(user_input, err_reply)
            return {"status": "stopped", "reply": err_reply}