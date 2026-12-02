from datetime import date, datetime, time, timedelta
import json
from pathlib import Path
import re
import sys
from typing import Literal
import uuid

from mcp.server.fastmcp import FastMCP

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent.gemini_config import get_app_timezone

DEFAULT_TRANSITION_TIMES: dict[str, time] = {
    "check_in": time(12, 0),
    "check_out": time(10, 0),
}

mcp = FastMCP("SunriseHostelMCP")


def _load_json(name: str):
    with open(DATA_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(name: str, payload) -> None:
    with open(DATA_DIR / name, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _now() -> datetime:
    return datetime.now(get_app_timezone())


def _parse_clock_part(clock_match: re.Match[str], raw_value: str) -> time:
    if clock_match.group(1):
        hour = int(clock_match.group(1))
        minute = int(clock_match.group(2) or 0)
        meridiem = clock_match.group(3).lower().replace(".", "")
        if hour < 1 or hour > 12 or minute > 59:
            raise ValueError(f"Invalid time: {raw_value}")
        hour = (hour % 12) + (12 if meridiem == "pm" else 0)
        return time(hour, minute)

    hour = int(clock_match.group(4))
    minute = int(clock_match.group(5))
    if hour > 23 or minute > 59:
        raise ValueError(f"Invalid time: {raw_value}")
    return time(hour, minute)


def _booking_datetime(value: str, default_time: time | None = None) -> datetime:
    tz = get_app_timezone()
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"

    if "T" not in cleaned and " " not in cleaned:
        if default_time is None:
            raise ValueError(f"Booking date '{value}' must include a date.")
        parsed_date = date.fromisoformat(cleaned)
        return datetime.combine(parsed_date, default_time, tzinfo=tz)

    parsed = datetime.fromisoformat(cleaned)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=tz)
    return parsed.astimezone(tz)


def _format_booking_datetime(dt: datetime) -> str:
    return dt.astimezone(get_app_timezone()).replace(tzinfo=None).isoformat(timespec="seconds")


def _booking_status(guest: dict, now: datetime) -> str:
    check_in = _booking_datetime(
        str(guest["check_in_date"]), default_time=DEFAULT_TRANSITION_TIMES["check_in"]
    )
    checkout = _booking_datetime(
        str(guest["checkout_date"]), default_time=DEFAULT_TRANSITION_TIMES["check_out"]
    )
    if now < check_in:
        return "booked"
    if now >= checkout:
        return "checked-out"
    return "checked-in"


def _load_guests() -> list[dict]:
    guests = _load_json("guests_booking.json")
    changed = False
    now = _now()
    for guest in guests:
        check_in_dt = _booking_datetime(
            str(guest["check_in_date"]), default_time=DEFAULT_TRANSITION_TIMES["check_in"]
        )
        checkout_dt = _booking_datetime(
            str(guest["checkout_date"]), default_time=DEFAULT_TRANSITION_TIMES["check_out"]
        )
        norm_in = _format_booking_datetime(check_in_dt)
        norm_out = _format_booking_datetime(checkout_dt)
        if norm_in != guest.get("check_in_date"):
            guest["check_in_date"] = norm_in
            changed = True
        if norm_out != guest.get("checkout_date"):
            guest["checkout_date"] = norm_out
            changed = True

        status = _booking_status(guest, now)
        if guest.get("status") != status:
            guest["status"] = status
            changed = True
        if "stay_transition_history" not in guest:
            guest["stay_transition_history"] = []
            changed = True
        if "order_history" not in guest:
            guest["order_history"] = []
            changed = True
    if changed:
        _save_json("guests_booking.json", guests)
    return guests


def _resolve_scheduled_time(
    value: str, action: Literal["check_in", "check_out"]
) -> datetime:
    """Resolve ISO date/datetime or today/tomorrow/tonight; apply default check-in/out times if omitted."""
    tz = get_app_timezone()
    default_clock = DEFAULT_TRANSITION_TIMES[action]
    cleaned = value.strip()

    try:
        return _booking_datetime(cleaned, default_time=default_clock)
    except ValueError:
        pass

    text = cleaned.lower()
    day_match = re.search(r"\b(today|tomorrow|tonight)\b", text)
    iso_date_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    clock_match = re.search(
        r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)\b|\b(\d{1,2}):(\d{2})\b",
        text,
        flags=re.IGNORECASE,
    )

    if not day_match and not iso_date_match:
        raise ValueError("Provide a valid date (YYYY-MM-DD, today, or tomorrow).")

    if iso_date_match:
        target_date = date.fromisoformat(iso_date_match.group(1))
    else:
        now = _now()
        day_offset = 1 if day_match.group(1) == "tomorrow" else 0
        target_date = now.date() + timedelta(days=day_offset)

    resolved_clock = _parse_clock_part(clock_match, value) if clock_match else default_clock
    return datetime.combine(target_date, resolved_clock, tzinfo=tz)


def _is_kitchen_open(hours_cfg: dict) -> tuple[bool, str]:
    now_str = _now().strftime("%H:%M")
    for meal, window in hours_cfg.get("meals", {}).items():
        if window["open"] <= now_str <= window["close"]:
            return True, f"Kitchen is OPEN for {meal} ({window['open']}–{window['close']})."
    windows = ", ".join(
        f"{m.title()} ({w['open']}–{w['close']})" for m, w in hours_cfg.get("meals", {}).items()
    )
    return False, f"Kitchen is currently CLOSED. Meal hours: {windows}."


# MCP 1: Booking (basic read): get_booking_details
@mcp.tool()
def get_booking_details(guest_id: str, room: str) -> str:
    """Return booking room, dates, and status for the authenticated guest."""
    guests = _load_guests()
    for g in guests:
        if g["id"] == guest_id and g["room"] == room:
            return json.dumps({
                "found": True,
                "guest_id": g["id"],
                "name": g["name"],
                "room": g["room"],
                "check_in_date": g["check_in_date"],
                "checkout_date": g["checkout_date"],
                "status": g["status"],
                "stay_transition_history": g.get("stay_transition_history", []),
                "order_history": g.get("order_history", []),
            })
    return json.dumps({"found": False, "error": f"Booking not found for room {room}."})


# MCP 2: Booking (approval-gated action): request_stay_transition (check-in / checkout)
@mcp.tool()
def request_stay_transition(
    guest_id: str,
    room: str,
    action: Literal["check_in", "check_out"],
    scheduled_time: str,
    approval_decision: Literal["approved", "rejected"],
    request_text: str,
) -> str:
    """Persist every check-in/out approval decision and update the booking timeline when approved."""
    guests = _load_guests()
    for g in guests:
        if g["id"] == guest_id and g["room"] == room:
            now = _now()
            record = {
                "record_id": uuid.uuid4().hex[:12],
                "action": action,
                "requested_time": scheduled_time,
                "request_text": request_text,
                "decision": approval_decision,
                "recorded_at": now.isoformat(timespec="seconds"),
            }
            g.setdefault("stay_transition_history", []).append(record)
            if approval_decision == "rejected":
                _save_json("guests_booking.json", guests)
                return json.dumps({"ok": True, "room": room, **record})

            try:
                scheduled_at = _resolve_scheduled_time(scheduled_time, action)
            except ValueError as exc:
                record["decision"] = "approved_but_not_completed"
                record["error"] = str(exc)
                _save_json("guests_booking.json", guests)
                return json.dumps({"ok": False, "room": room, **record})

            current_status = _booking_status(g, now)
            if action == "check_out" and current_status != "checked-in":
                record["decision"] = "approved_but_not_completed"
                record["error"] = f"Cannot check out while booking status is '{current_status}'."
                _save_json("guests_booking.json", guests)
                return json.dumps({"ok": False, "room": room, **record})
            if action == "check_in" and current_status != "booked":
                record["decision"] = "approved_but_not_completed"
                record["error"] = f"Cannot check in while booking status is '{current_status}'."
                _save_json("guests_booking.json", guests)
                return json.dumps({"ok": False, "room": room, **record})

            date_field = "check_in_date" if action == "check_in" else "checkout_date"
            proposed_check_in = (
                scheduled_at
                if action == "check_in"
                else _booking_datetime(
                    str(g["check_in_date"]), default_time=DEFAULT_TRANSITION_TIMES["check_in"]
                )
            )
            proposed_checkout = (
                scheduled_at
                if action == "check_out"
                else _booking_datetime(
                    str(g["checkout_date"]), default_time=DEFAULT_TRANSITION_TIMES["check_out"]
                )
            )
            if proposed_check_in >= proposed_checkout:
                record["decision"] = "approved_but_not_completed"
                record["error"] = "Check-in must be earlier than checkout."
                _save_json("guests_booking.json", guests)
                return json.dumps({"ok": False, "room": room, **record})

            formatted_dt = _format_booking_datetime(scheduled_at)
            record["scheduled_at"] = formatted_dt
            g[date_field] = formatted_dt
            g["status"] = _booking_status(g, now)
            record["new_status"] = g["status"]
            _save_json("guests_booking.json", guests)
            return json.dumps({"ok": True, "room": room, **record})
    return json.dumps({"ok": False, "error": f"Booking not found for room {room}."})


# MCP 3: Kitchen (basic read): get_kitchen_status_and_menu
@mcp.tool()
def get_kitchen_status_and_menu() -> str:
    """Return whether the kitchen is open right now along with menu items, prices, allergens, and stock."""
    menu = _load_json("food_menu.json")
    hours = _load_json("kitchen_hours.json")
    is_open, status_msg = _is_kitchen_open(hours)
    return json.dumps({
        "is_open": is_open,
        "status_message": status_msg,
        "meals": hours.get("meals", {}),
        "menu": menu,
    })

# MCP 4: Get order history (basic read): get_room_order_history
@mcp.tool()
def get_room_order_history(guest_id: str, room: str) -> str:
    """Return this authenticated room's order attempts and approval decisions."""
    guests = _load_guests()
    for guest in guests:
        if guest["id"] == guest_id and guest["room"] == room:
            return json.dumps({
                "found": True,
                "room": room,
                "orders": guest.get("order_history", []),
            })
    return json.dumps({"found": False, "error": f"Booking not found for room {room}."})


# MCP 5: Kitchen (approval-gated action): place_room_order
@mcp.tool()
def place_room_order(
    guest_id: str,
    room: str,
    item_names: list[str],
    quantities: list[int],
    quoted_items: list[dict],
    approval_decision: Literal["approved", "rejected"],
    request_text: str,
) -> str:
    """Record an order quote decision and place approved orders using quoted prices."""
    guests = _load_guests()
    guest = next((g for g in guests if g["id"] == guest_id and g["room"] == room), None)
    if guest is None:
        return json.dumps({"ok": False, "error": f"Booking not found for room {room}."})

    now = _now()
    record = {
        "record_id": uuid.uuid4().hex[:12],
        "request_text": request_text,
        "items": quoted_items,
        "total": (
            round(sum(float(item["line_total"]) for item in quoted_items), 2)
            if quoted_items and all(item.get("line_total") is not None for item in quoted_items)
            else None
        ),
        "currency": (
            quoted_items[0].get("currency")
            if quoted_items and len({item.get("currency") for item in quoted_items}) == 1
            else None
        ),
        "decision": approval_decision,
        "recorded_at": now.isoformat(timespec="seconds"),
    }
    if not item_names or len(item_names) != len(quantities) or any(
        not isinstance(quantity, int) or isinstance(quantity, bool) or quantity < 1
        for quantity in quantities
    ):
        record["decision"] = "invalid_request"
        record["error"] = "Each requested item needs an explicit positive quantity."
        guest.setdefault("order_history", []).append(record)
        _save_json("guests_booking.json", guests)
        return json.dumps({"ok": False, "room": room, **record})

    if approval_decision == "rejected":
        guest.setdefault("order_history", []).append(record)
        _save_json("guests_booking.json", guests)
        return json.dumps({"ok": True, "room": room, **record})

    menu = _load_json("food_menu.json")
    menu_by_name = {item["name"].strip().lower(): item for item in menu}
    quote_by_name = {item["name"].strip().lower(): item for item in quoted_items}
    if len(quote_by_name) != len(item_names):
        record["decision"] = "approved_but_not_completed"
        record["error"] = "The quote was incomplete. Please request a new itemized quote."
        guest.setdefault("order_history", []).append(record)
        _save_json("guests_booking.json", guests)
        return json.dumps({"ok": False, "room": room, **record})

    requested_items: list[dict] = []
    for requested_name, quantity in zip(item_names, quantities):
        quote = quote_by_name.get(requested_name.strip().lower())
        menu_item = menu_by_name.get(requested_name.strip().lower())
        if quote is None or menu_item is None:
            record["decision"] = "approved_but_not_completed"
            record["error"] = f"Menu item '{requested_name}' could not be matched to the approved quote."
            guest.setdefault("order_history", []).append(record)
            _save_json("guests_booking.json", guests)
            return json.dumps({"ok": False, "room": room, **record})
        if quote.get("quantity") != quantity or quote.get("currency") != menu_item.get("currency"):
            record["decision"] = "approved_but_not_completed"
            record["error"] = "The approved quantity or currency no longer matches the order."
            guest.setdefault("order_history", []).append(record)
            _save_json("guests_booking.json", guests)
            return json.dumps({"ok": False, "room": room, **record})
        if float(quote["unit_price"]) != float(menu_item["price"]):
            record["decision"] = "approved_but_not_completed"
            record["error"] = f"The price of '{requested_name}' changed after approval. Please request a new quote."
            guest.setdefault("order_history", []).append(record)
            _save_json("guests_booking.json", guests)
            return json.dumps({"ok": False, "room": room, **record})
        requested_items.append({
            "name": menu_item["name"],
            "quantity": quantity,
            "unit_price": float(quote["unit_price"]),
            "currency": quote["currency"],
            "line_total": round(float(quote["unit_price"]) * quantity, 2),
        })

    total = round(sum(item["line_total"] for item in requested_items), 2)
    record["items"] = requested_items
    record["total"] = total
    record["currency"] = requested_items[0]["currency"]

    hours = _load_json("kitchen_hours.json")
    is_open, status_msg = _is_kitchen_open(hours)
    if not is_open:
        record["decision"] = "approved_but_not_completed"
        record["error"] = status_msg
        guest.setdefault("order_history", []).append(record)
        _save_json("guests_booking.json", guests)
        return json.dumps({"ok": False, "room": room, **record})

    for requested in requested_items:
        menu_item = menu_by_name[requested["name"].lower()]
        if menu_item["stock"] < requested["quantity"]:
            record["decision"] = "approved_but_not_completed"
            record["error"] = f"Only {menu_item['stock']} of '{menu_item['name']}' are in stock."
            guest.setdefault("order_history", []).append(record)
            _save_json("guests_booking.json", guests)
            return json.dumps({"ok": False, "room": room, **record})

    for requested in requested_items:
        menu_by_name[requested["name"].lower()]["stock"] -= requested["quantity"]
    _save_json("food_menu.json", menu)

    record["decision"] = "approved"
    record["status"] = "confirmed"
    guest.setdefault("order_history", []).append(record)
    _save_json("guests_booking.json", guests)
    return json.dumps({"ok": True, "room": room, **record})


if __name__ == "__main__":
    mcp.run(transport="stdio")