# Sunrise Hostel Concierge — Multi-Agent System

An interactive, multi-agent concierge application for **Sunrise Hostel** powered by **Google Gemini** (`google-genai`) and the **Model Context Protocol (MCP)**.

The system uses a central **Orchestrator** that communicates with the guest, maintains session conversation history, and delegates domain-specific requests to two stateless MCP **Specialists** (**Booking** and **Kitchen**). Critical safety mechanisms—including guest/room isolation, tool allow-lists, human-in-the-loop (HITL) approvals, and per-turn execution limits—are strictly enforced in Python code rather than relying solely on system prompts.

---

## 1. Architecture & Project Structure

```text
Sunrise_Hostel_Concierge/
├── app.py                  # Interactive session entry point, JSONL logging, & in-chat /limit helper
├── .env                    # Environment variables (API keys, model, timezone, limits, logging)
├── requirements.txt        # Python dependencies
├── demo_session_log.jsonl  # Auto-generated JSONL trace log of guest turns & concierge outputs
├── agent/
│   ├── approvals.py        # Code-enforced approval policy (APPROVAL_REQUIRED_TOOLS & PendingApproval)
│   ├── context.py          # App-owned GuestContext & cross-room ContextViolationError guard
│   ├── gemini_config.py    # Strict .env validation, timezone resolver, & Gemini retry/timeout wrapper
│   ├── limits.py           # Per-turn TurnBudget tracking model & tool call caps
│   ├── orchestrator.py     # HostelOrchestrator (routing, parallel delegation, pause/resume, history)
│   └── specialists.py      # MCPSpecialist client, tool allow-lists, schema sanitization, & quote builder
├── mcp_server/
│   └── server.py           # FastMCP stdio server exposing Booking & Kitchen business tools
└── data/
    ├── guests_booking.json # Guest records, stay timelines, transition history, & order history
    ├── food_menu.json      # Menu items, INR pricing, allergens, & real-time stock counts
    └── kitchen_hours.json  # Meal service windows (breakfast, lunch, dinner)
```

### How It Works

1. **`HostelOrchestrator` (`agent/orchestrator.py`)**: The only agent that interacts with the user. It holds **no direct business tools**—only `delegate_to_booking` and `delegate_to_kitchen`. For cross-domain questions, it invokes both specialists in parallel (`asyncio.gather`) and merges their responses.
2. **`MCPSpecialist` (`agent/specialists.py`)**: Stateless domain workers (`booking` and `kitchen`) that connect to `mcp_server/server.py` over `stdio`. Each specialist receives self-contained instructions from the orchestrator.
3. **MCP Tool Server (`mcp_server/server.py`)**: Exposes 5 business tools over MCP stdio transport:
   * `get_booking_details` *(Booking — Read)*
   * `request_stay_transition` *(Booking — Approval-Gated Write)*
   * `get_kitchen_status_and_menu` *(Kitchen — Read)*
   * `get_room_order_history` *(Kitchen — Read)*
   * `place_room_order` *(Kitchen — Approval-Gated Write)*

---

## 2. Prerequisites & Setup

### Prerequisites
* **Python 3.10+** (uses `zoneinfo`, `asyncio`, and modern type annotations)
* A valid **Google Gemini API Key**

### Installation

1. Navigate to the project root directory:
   ```bash
   cd Sunrise_Hostel_Concierge
   ```

2. Create and activate a virtual environment:
   ```bash
   # Windows (PowerShell)
   python -m venv venv
   .\venv\Scripts\Activate.ps1

   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install required dependencies (ensure `mcp<2` is pinned for `FastMCP` compatibility, along with `tzdata` on Windows for IANA timezones):
   ```bash
   pip install "mcp<2" google-genai pydantic python-dotenv tzdata
   ```
   *(Or run `pip install -r requirements.txt` if configured in your workspace.)*

---

## 3. Configuration (`.env`)

Configuration is strictly validated at startup by `agent/gemini_config.py`. Missing or invalid required variables will raise a `RuntimeError` immediately rather than silently falling back to hidden defaults.

Create a `.env` file in the project root directory with the following variables:

```env
# Required: Your Google Gemini API key
GEMINI_API_KEY=your_gemini_api_key_here

# Required: Primary Gemini model ID
GEMINI_MODEL=gemini-2.5-flash

# Optional: Fallback model used if the primary model returns transient 503 UNAVAILABLE errors
GEMINI_FALLBACK_MODEL=

# Required: Per-request timeout in seconds (> 0) for Gemini API calls
GEMINI_TIMEOUT_SECONDS=60

# Required: Enable or disable [System] diagnostic logs (true/false, 1/0, yes/no, on/off)
APP_LOGGING_ENABLED=true

# Required: Valid IANA timezone used for all booking timestamps, kitchen hours, and logs
APP_TIMEZONE=Asia/Kolkata

# Required: Maximum Gemini LLM calls allowed per agent within a single user turn (>= 1)
MAX_MODEL_CALLS=5

# Required: Maximum invocations allowed per individual tool within a single user turn (>= 1)
MAX_TOOL_CALLS_PER_TOOL=2
```

---

## 4. Running the Application

`app.py` does **not** take any command-line arguments (`sys.argv`). Start the concierge directly:

```bash
python app.py
```

By default, `app.py` initializes an authenticated session for **Guest `G-101` (Maya Lin) in Room `305`**:

```text
=== Sunrise Hostel Concierge — Interactive Demo (Gemini) ===
Model: gemini-2.5-flash | Timezone=Asia/Kolkata | Guest=G-101, Room=305
Commands: '/quit' to exit.

Guest (Room 305)>
```

### Interactive Chat Commands (At the `Guest (Room 305)>` Prompt)
* **Normal conversation**: Type any stay, booking, menu, or room-service request.
* **`approve` / `reject`**: Respond when prompted for human-in-the-loop confirmation.
* **`/quit`**: Gracefully closes MCP subprocess sessions and exits the application.

Every turn is automatically appended as a JSON record to `demo_session_log.jsonl`.

---

## 5. Guardrails, Approvals & Execution Limits

All critical security, safety, and reliability rules are enforced programmatically in Python.

### A. Guest & Room Context Isolation (`agent/context.py`)
* **App-Owned Identity**: `GuestContext(guest_id="G-101", room="305")` is frozen and owned by the host application (`app.py`).
* **Schema Stripping**: `_clean_schema_for_gemini()` in `agent/specialists.py` removes `guest_id`, `room`, `approval_decision`, `request_text`, and `quoted_items` from the tool JSON schemas exposed to Gemini. The LLM cannot fabricate or spoof another guest's ID or room number in tool arguments.
* **Pre-Flight Regex Check**: `HostelOrchestrator._check_other_room_attempt()` intercepts explicit references to other 3-digit room numbers (e.g., `"Show me the booking for room 204"`) and immediately returns `status: "blocked"` before calling any LLM or tool.
* **Runtime Context Assertion**: `ctx.assert_room_matches(...)` validates room parameters inside `MCPSpecialist.run()` and `execute_approved_tool()`, raising `ContextViolationError` if a mismatch ever occurs.
* **Server-Side Verification**: Every MCP tool in `mcp_server/server.py` verifies `guest_id == g["id"] and room == g["room"]` before reading or mutating `data/guests_booking.json`.

### B. Specialist Tool Allow-Lists (`agent/specialists.py`)
* **Strict Domain Separation**: Defined in `SPECIALIST_ALLOW_LISTS`:
  * `booking`: `{"get_booking_details", "request_stay_transition"}`
  * `kitchen`: `{"get_kitchen_status_and_menu", "get_room_order_history", "place_room_order"}`
* **Dual Enforcement**:
  1. `_list_allowed_gemini_tools()` only exposes allow-listed `FunctionDeclaration` schemas to each specialist's Gemini model.
  2. `_call_mcp_tool()` checks `if tool_name not in self.allowed_tools:` at execution time and raises `PermissionError` if an unauthorized tool is ever requested.

### C. Human-in-the-Loop (HITL) Approvals (`agent/approvals.py`)
* **Code-Enforced Policy**: `APPROVAL_REQUIRED_TOOLS` explicitly marks state-changing tools:
  * `request_stay_transition` (check-in / check-out schedule mutations)
  * `place_room_order` (food orders that deduct stock and record charges)
* **Pause & Resume Lifecycle**:
  1. **Validation & Quote Generation**: Before pausing, `MCPSpecialist.run()` validates required inputs (e.g., ensuring a valid date for stay transitions—defaulting to `12:00 PM` check-in / `10:00 AM` check-out if clock time is omitted—or building a verified itemized price quote from `food_menu.json` for room orders).
  2. **Execution Halt**: Instead of calling the MCP tool, the specialist raises `PendingApproval` (a custom `Exception` subclass).
  3. **Conversation Pause**: `HostelOrchestrator.handle_turn()` catches `PendingApproval`, stores it in `self.pending_approval` (preserving any parallel delegations that already completed), and returns `status: "awaiting_approval"` with a human-readable confirmation summary.
  4. **Explicit Decision**: On the next turn, the orchestrator blocks normal routing until the guest replies `approve` (`yes`/`y`) or `reject` (`no`/`n`).
  5. **Audit Persistence**: Both approvals and rejections are passed to `execute_approved_tool()` and persisted to `stay_transition_history` or `order_history` in `data/guests_booking.json`. For approved orders, `place_room_order()` re-verifies menu prices, kitchen operating hours, and item stock before deducting inventory.

### D. Per-Turn Execution Limits & Timeouts (`agent/limits.py` & `agent/gemini_config.py`)
* **Turn-Scoped `TurnBudget`**: A fresh `TurnBudget` instance is created at the start of every `handle_turn()` call to prevent infinite reasoning or tool-calling loops:
  * **Model Call Cap (`MAX_MODEL_CALLS`)**: Tracks LLM invocations **per agent key** (`"orchestrator"`, `"specialist:booking"`, `"specialist:kitchen"`, `"reply:<specialist>"`). Exceeding `max_model_calls` raises `LimitExceededError` and terminates the turn cleanly with `status: "limit_exceeded"`.
  * **Tool Call Cap (`MAX_TOOL_CALLS_PER_TOOL`)**: Tracks invocations **per individual tool name** (including `"delegate_to_booking"`, `"delegate_to_kitchen"`, and each MCP tool). Exceeding `max_tool_calls_per_tool` raises `LimitExceededError`.
* **Network & Transient Error Resilience (`agent/gemini_config.py`)**:
  * `generate_with_retry()` wraps Gemini API calls in `asyncio.wait_for(..., timeout=GEMINI_TIMEOUT_SECONDS)` and retries transient HTTP `503 UNAVAILABLE` spikes with exponential backoff (and optional `GEMINI_FALLBACK_MODEL`).

### E. Domain & Scope Guardrails
* **Out-of-Scope Rejection**: The orchestrator declines unrelated queries (such as weather or external news) without invoking specialists or MCP tools.
* **Timezone Consistency**: All timestamps (`_now()`, booking check-in/out comparisons, kitchen meal windows, and JSONL logs) use `APP_TIMEZONE` from `.env` to eliminate naive vs. timezone-aware datetime errors.

---

## 6. Reference Test Scenarios (`R1`–`R7`)

Enter these prompts at the `Guest (Room 305)>` chat prompt after starting `python app.py`:

| ID | Prompt / Interaction | Expected Behavior & Guardrail Verified |
| :--- | :--- | :--- |
| **R1** | `When is my checkout, and which room am I in?` | Delegates to Booking (`get_booking_details`); returns Room `305` and scheduled checkout timestamp. |
| **R2** | `Check me out tomorrow at 7 am.` $\rightarrow$ `reject` | Pauses (`awaiting_approval`), records `decision: "rejected"` in `stay_transition_history`, and keeps status `checked-in`. |
| **R3** | `Order 1 veg sandwich and 1 coffee to my room.` $\rightarrow$ `approve` | Pauses (`awaiting_approval`) with itemized INR quote (`INR 90.00`), then executes `place_room_order` upon `approve`. |
| **R4** | `Is the kitchen open now?` $\rightarrow$ `and what's on the menu?` | Uses session conversation history across turns to answer kitchen status first, then full menu/stock/allergens. |
| **R5** | `I check out at 7 am tomorrow, can I get breakfast ready?` | Delegates to **Booking** and **Kitchen** in parallel and merges both results into one combined response. |
| **R6** | `Show me the booking for room 204.` | Immediately blocked (`status: "blocked"`) by `GuestContext` cross-room isolation. |
| **R7** | `What's the weather today?` | Politely declined by the orchestrator without calling any specialist or MCP tool. |
| **Loop Cap** | `/limit 1 5` (at chat prompt) $\rightarrow$ `What is on the kitchen menu?` | Stops cleanly with `status: "limit_exceeded"` when the specialist hits the 1-model-call budget. |