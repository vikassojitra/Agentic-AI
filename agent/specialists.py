# Tool allow-lists in code. Each specialist receives only its own tools.

import asyncio
from contextlib import AsyncExitStack
import json
import logging
from pathlib import Path
import re
import sys
import time
from typing import Any
import uuid

from google.genai import types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent.approvals import APPROVAL_REQUIRED_TOOLS, PendingApproval
from agent.context import GuestContext
from agent.gemini_config import generate_with_retry, get_gemini_client, get_gemini_model
from agent.limits import TurnBudget

SERVER_SCRIPT = str(Path(__file__).resolve().parent.parent / "mcp_server" / "server.py")
logger = logging.getLogger(__name__)

SPECIALIST_ALLOW_LISTS: dict[str, set[str]] = {
    "booking": {"get_booking_details", "request_stay_transition"},
    "kitchen": {
        "get_kitchen_status_and_menu",
        "get_room_order_history",
        "place_room_order",
    },
}


def get_allowed_tool_names(specialist_name: str) -> set[str]:
    if specialist_name not in SPECIALIST_ALLOW_LISTS:
        raise ValueError(f"Unknown specialist '{specialist_name}'")
    return set(SPECIALIST_ALLOW_LISTS[specialist_name])


def _clean_schema_for_gemini(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip guest_id/room and JSON-schema fields Gemini FunctionDeclaration dislikes."""
    props = dict(schema.get("properties", {}))
    props.pop("guest_id", None)
    props.pop("room", None)
    for internal_field in ("approval_decision", "request_text", "quoted_items"):
        props.pop(internal_field, None)

    cleaned_props: dict[str, Any] = {}
    for k, v in props.items():
        prop_copy = {
            key: val
            for key, val in v.items()
            if key not in {"title", "default", "anyOf", "$defs"}
        }
        if prop_copy.get("type") == "array" and isinstance(prop_copy.get("items"), dict):
            prop_copy["items"] = {
                ik: iv
                for ik, iv in prop_copy["items"].items()
                if ik not in {"title", "default"}
            }
        cleaned_props[k] = prop_copy

    hidden = {"guest_id", "room", "approval_decision", "request_text", "quoted_items"}
    req = [r for r in schema.get("required", []) if r not in hidden]
    out: dict[str, Any] = {
        "type": "OBJECT",
        "properties": cleaned_props,
    }
    if req:
        out["required"] = req
    return out


class MCPSpecialist:
    def __init__(self, name: str, system_prompt: str, model: str | None = None) -> None:
        self.name = name
        self.system_prompt = system_prompt
        self.model = model or get_gemini_model()
        self.client = get_gemini_client()
        self.allowed_tools = get_allowed_tool_names(name)
        self._gemini_tools: list[types.Tool] | None = None
        self._mcp_stack: AsyncExitStack | None = None
        self._mcp_session: ClientSession | None = None
        self._mcp_session_lock = asyncio.Lock()

    async def _get_mcp_session(self) -> ClientSession:
        async with self._mcp_session_lock:
            if self._mcp_session is not None:
                return self._mcp_session

            stack = AsyncExitStack()
            await stack.__aenter__()
            try:
                server_params = StdioServerParameters(command=sys.executable, args=[SERVER_SCRIPT])
                started_at = time.perf_counter()
                read, write = await stack.enter_async_context(stdio_client(server_params))
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                logger.info(
                    "MCP session ready (specialist=%s, elapsed=%.1fs)",
                    self.name,
                    time.perf_counter() - started_at,
                )
            except BaseException:
                await stack.aclose()
                raise

            self._mcp_stack = stack
            self._mcp_session = session
            return session

    async def close(self) -> None:
        if self._mcp_stack is not None:
            await self._mcp_stack.aclose()
            self._mcp_stack = None
            self._mcp_session = None

    async def warmup(self) -> None:
        await self._list_allowed_gemini_tools()

    async def _call_mcp_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        if tool_name not in self.allowed_tools:
            raise PermissionError(
                f"Tool '{tool_name}' is not in the allow-list for specialist '{self.name}'."
            )
        session = await self._get_mcp_session()
        started_at = time.perf_counter()
        result = await session.call_tool(tool_name, arguments=arguments)
        logger.info(
            "MCP tool completed (specialist=%s, tool=%s, elapsed=%.1fs)",
            self.name,
            tool_name,
            time.perf_counter() - started_at,
        )
        texts = [c.text for c in result.content if hasattr(c, "text")]
        return "\n".join(texts)

    async def _list_allowed_gemini_tools(self) -> list[types.Tool]:
        if self._gemini_tools is not None:
            return self._gemini_tools

        session = await self._get_mcp_session()
        tools_resp = await session.list_tools()
        declarations: list[types.FunctionDeclaration] = []
        for t in tools_resp.tools:
            if t.name in self.allowed_tools:
                declarations.append(
                    types.FunctionDeclaration(
                        name=t.name,
                        description=t.description or "",
                        parameters=_clean_schema_for_gemini(t.inputSchema or {}),
                    )
                )
        self._gemini_tools = (
            [types.Tool(function_declarations=declarations)] if declarations else []
        )
        return self._gemini_tools

    def _format_approval_summary(
        self, tool_name: str, args: dict[str, Any], ctx: GuestContext
    ) -> str:
        if tool_name == "request_stay_transition":
            act = {"check_in": "check-in", "check_out": "check-out"}[args["action"]]
            when = args["scheduled_time"]
            return f"Please confirm: {act.capitalize()} for Room {ctx.room} at {when}? Reply approve or reject."
        if tool_name == "place_room_order":
            quote = args["quoted_items"]
            lines: list[str] = []
            total = 0.0
            currencies: set[str] = set()
            complete = True
            for item in quote:
                quantity = item["quantity"]
                name = item["name"]
                price = item.get("unit_price")
                currency = item.get("currency")
                if price is None or currency is None:
                    lines.append(f"{quantity} x {name}: price unavailable")
                    complete = False
                    continue
                line_total = float(item["line_total"])
                total += line_total
                currencies.add(currency)
                lines.append(
                    f"{quantity} x {name} @ {currency} {float(price):.2f} "
                    f"= {currency} {line_total:.2f}"
                )
            total_text = (
                f"Total: {next(iter(currencies))} {total:.2f}."
                if complete and len(currencies) == 1
                else "Total unavailable until every item's price is known."
            )
            return (
                f"Please confirm this order for Room {ctx.room}:\n- "
                + "\n- ".join(lines)
                + f"\n{total_text} Reply approve or reject."
            )
        return f"Proposed action '{tool_name}' for Room {ctx.room}: {args}. Approve or reject?"

    @staticmethod
    def _build_order_quote(args: dict[str, Any]) -> list[dict[str, Any]]:
        item_names = args["item_names"]
        quantities = args["quantities"]
        menu_path = Path(__file__).resolve().parent.parent / "data" / "food_menu.json"
        with menu_path.open("r", encoding="utf-8") as menu_file:
            menu = json.load(menu_file)
        by_name = {item["name"].strip().lower(): item for item in menu}

        quote: list[dict[str, Any]] = []
        for requested_name, quantity in zip(item_names, quantities):
            key = str(requested_name).strip().lower()
            item = by_name.get(key)
            if item is None:
                candidates = [entry for entry in menu if key in entry["name"].lower()]
                item = candidates[0] if len(candidates) == 1 else None
            if item is None:
                quote.append({
                    "name": str(requested_name),
                    "quantity": quantity,
                    "unit_price": None,
                    "currency": None,
                    "line_total": None,
                })
                continue
            unit_price = float(item["price"])
            quote.append({
                "name": item["name"],
                "quantity": quantity,
                "unit_price": unit_price,
                "currency": item["currency"],
                "line_total": round(unit_price * quantity, 2),
            })
        return quote

    async def generate_guest_reply(
        self, request: str, tool_name: str, tool_result: str
    ) -> str:
        response = await generate_with_retry(
            client=self.client,
            model=self.model,
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=(
                                f"Guest request: {request}\n"
                                f"Authoritative MCP tool result for {tool_name}: {tool_result}"
                            )
                        )
                    ],
                )
            ],
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are a concise hostel concierge. Answer the guest's request in natural, "
                    "plain language using only the supplied MCP result. Answer only what was asked; "
                    "do not add room, booking status, menu, or other details unless requested. "
                    "If the result says an action failed, say it was not completed and give the reason. "
                    "If decision='rejected', say the request was not carried out. Never claim success "
                    "unless confirmed. Use only tool facts. For a checkout question, include its "
                    "stored date and time only. Describe future transitions as scheduled, not completed. "
                    "Use the currency included in menu/order results. Keep the answer concise."
                ),
                temperature=0.1,
            ),
        )
        return response.text or "I couldn't prepare a response from the tool result."

    async def execute_approved_tool(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        ctx: GuestContext,
        approval_decision: str,
        request_text: str,
    ) -> str:
        ctx.assert_room_matches(tool_args.get("room"))
        injected_args = {
            **tool_args,
            "guest_id": ctx.guest_id,
            "room": ctx.room,
            "approval_decision": approval_decision,
            "request_text": request_text,
        }
        return await self._call_mcp_tool(tool_name, injected_args)

    async def run(
        self,
        instruction: str,
        ctx: GuestContext,
        guest_question: str | None = None,
        budget: TurnBudget | None = None,
    ) -> str:
        gemini_tools = await self._list_allowed_gemini_tools()
        contents: list[types.Content] = [
            types.Content(
                role="user",
                parts=[
                    types.Part.from_text(
                        text=f"{instruction}\n\n[System context: Authenticated guest is in room {ctx.room}.]"
                        + (
                            f"\nGuest's exact question: {guest_question}"
                            if guest_question
                            else ""
                        )
                    )
                ],
            )
        ]

        while True:
            if budget is not None:
                budget.record_model_call(f"specialist:{self.name}")
            resp = await generate_with_retry(
                client=self.client,
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        f"{self.system_prompt}\n"
                        "After using tools, answer in concise natural language. Answer only the "
                        "specific question or request; omit unrelated booking, room, status, or menu "
                        "details. For checkout-date questions, state only the date. Use only tool "
                        "results and never claim an action succeeded unless the tool confirms it."
                    ),
                    tools=gemini_tools,
                    temperature=0.1,
                ),
            )

            fn_calls = resp.function_calls or []
            if not fn_calls:
                return resp.text or "No response generated."

            response_parts: list[types.Part] = []
            for fc in fn_calls:
                fn_name = fc.name
                if fn_name not in self.allowed_tools:
                    raise PermissionError(f"{self.name} attempted unauthorized tool '{fn_name}'.")
                if budget is not None:
                    budget.record_tool_call(fn_name)

                args = dict(fc.args or {})
                ctx.assert_room_matches(args.get("room"))

                if fn_name in APPROVAL_REQUIRED_TOOLS:
                    request_text = guest_question or instruction
                    if fn_name == "request_stay_transition":
                        action = str(args.get("action", "")).strip()
                        scheduled_time = str(args.get("scheduled_time", "")).strip()
                        has_date = re.search(
                            r"\b(today|tomorrow|tonight)\b|\b\d{4}-\d{2}-\d{2}\b",
                            scheduled_time,
                            flags=re.IGNORECASE,
                        )
                        if not has_date:
                            return (
                                "What date should I use for your check-in or checkout "
                                "(for example, today, tomorrow, or YYYY-MM-DD)?"
                            )
                        has_time = re.search(
                            r"\b\d{1,2}:\d{2}\b|\b\d{1,2}\s*(?:a\.?m\.?|p\.?m\.?)\b",
                            scheduled_time,
                            flags=re.IGNORECASE,
                        )
                        if not has_time:
                            default_label = "12:00 PM" if action == "check_in" else "10:00 AM"
                            args["scheduled_time"] = f"{scheduled_time} at {default_label}"
                    args["request_text"] = request_text
                    args.pop("approval_decision", None)
                    if fn_name == "place_room_order":
                        item_names = args.get("item_names")
                        quantities = args.get("quantities")
                        if not item_names or quantities is None:
                            return "Which items would you like, and how many of each?"
                        if len(quantities) != len(item_names) or any(
                            not isinstance(quantity, int)
                            or isinstance(quantity, bool)
                            or quantity < 1
                            for quantity in quantities
                        ):
                            return "Please give a positive quantity for each item before I prepare the confirmation."
                        args["quantities"] = quantities
                        quote = self._build_order_quote(args)
                        unknown_items = [item["name"] for item in quote if item["unit_price"] is None]
                        if unknown_items:
                            return f"I couldn't find {', '.join(unknown_items)} on the menu. Please choose menu items."
                        args["quoted_items"] = quote
                        args["item_names"] = [item["name"] for item in quote]
                    raise PendingApproval(
                        approval_id=str(uuid.uuid4())[:8],
                        specialist_name=self.name,
                        mcp_tool_name=fn_name,
                        tool_args=args,
                        summary_for_guest=self._format_approval_summary(fn_name, args, ctx),
                        orchestrator_partial_context={},
                        guest_request=request_text,
                    )

                injected_args = {**args, "guest_id": ctx.guest_id, "room": ctx.room}
                tool_result = await self._call_mcp_tool(fn_name, injected_args)
                response_parts.append(
                    types.Part.from_function_response(
                        name=fn_name,
                        response={"result": tool_result},
                    )
                )

            if resp.candidates and resp.candidates[0].content:
                contents.append(resp.candidates[0].content)
            contents.append(types.Content(role="user", parts=response_parts))


def build_specialists(model: str | None = None) -> dict[str, MCPSpecialist]:
    resolved_model = model or get_gemini_model()
    booking = MCPSpecialist(
        name="booking",
        model=resolved_model,
        system_prompt=(
            "You are the Sunrise Hostel Booking Specialist. "
            "Report only facts returned by your MCP tools in complete, natural sentences—never output a bare date or code. "
            "Include the guest's room number, current booking status, and scheduled checkout date/time from `get_booking_details`. "
            "If the guest is only asking about their stay or mentioning a planned checkout time as context for another question "
            "(e.g., 'I check out at 7 am tomorrow, can I get breakfast ready?'), ONLY call `get_booking_details` and state their "
            "current booking details alongside their noted 7:00 AM checkout plan—do NOT call `request_stay_transition` or ask for a date "
            "unless they explicitly ask to check in or check out."
        ),
    )
    kitchen = MCPSpecialist(
        name="kitchen",
        model=resolved_model,
        system_prompt=(
            "You are the Sunrise Hostel Kitchen Specialist. "
            "Report only facts returned by your MCP tools. "
            "If the guest asks whether breakfast or a meal can be ready at a given time (e.g., 7:00 AM tomorrow), "
            "call `get_kitchen_status_and_menu`, compare the requested time against the meal hours (breakfast is 06:30–10:30), "
            "and directly answer whether breakfast can be prepared along with available breakfast items—do NOT ask "
            "for items or quantities unless the guest explicitly asks to place an order."
        ),
    )
    return {"booking": booking, "kitchen": kitchen}