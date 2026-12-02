import asyncio
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import time

from agent.context import GuestContext
from agent.gemini_config import (
    get_app_timezone,
    get_gemini_model,
    get_max_model_calls,
    get_max_tool_calls_per_tool,
)
from agent.orchestrator import HostelOrchestrator
from agent.specialists import build_specialists


async def main() -> None:
    logging_value = os.getenv("APP_LOGGING_ENABLED", "").strip().lower()
    if logging_value not in {"1", "0", "true", "false", "yes", "no", "on", "off"}:
        raise RuntimeError("Set APP_LOGGING_ENABLED to true or false in .env.")
    logging_enabled = logging_value in {"1", "true", "yes", "on"}
    if logging_enabled:
        logging.disable(logging.NOTSET)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )

        for logger_name in ("httpx", "httpx2", "httpcore", "google_genai", "google.genai", "urllib3"):
            lg = logging.getLogger(logger_name)
            lg.setLevel(logging.WARNING)
            lg.propagate = False
        
    else:
        logging.disable(logging.CRITICAL)

    tz = get_app_timezone()
    ctx = GuestContext(guest_id="G-101", room="305")
    model_name = get_gemini_model()
    orchestrator = HostelOrchestrator(
        specialists=build_specialists(model=model_name),
        model=model_name,
        max_model_calls=get_max_model_calls(),
        max_tool_calls_per_tool=get_max_tool_calls_per_tool(),
    )
    log_path = Path("demo_session_log.jsonl")

    if logging_enabled:
        print("[System] Preparing MCP connections...", flush=True)
    await orchestrator.warmup()

    print("=== Sunrise Hostel Concierge — Interactive Demo (Gemini) ===")
    print(
        f"Model: {model_name} | Timezone={tz.key} | Guest={ctx.guest_id}, Room={ctx.room}"
    )
    print(
        "Commands: '/limit <model_calls> <tool_calls>' to test loop caps, '/quit' to exit.\n"
    )

    try:
        while True:
            try:
                user_msg = input("Guest (Room 305)> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nSession ended.")
                break

            if not user_msg:
                continue
            if user_msg.lower() == "/quit":
                break
            if user_msg.lower().startswith("/limit"):
                parts = user_msg.split()
                if (
                    len(parts) == 3
                    and parts[1].isdigit()
                    and parts[2].isdigit()
                    and int(parts[1]) >= 1
                    and int(parts[2]) >= 1
                ):
                    orchestrator.max_model_calls = int(parts[1])
                    orchestrator.max_tool_calls_per_tool = int(parts[2])
                    print(
                        f"[System] Updated limits -> max_model_calls={orchestrator.max_model_calls}, "
                        f"max_tool_calls_per_tool={orchestrator.max_tool_calls_per_tool}\n"
                    )
                else:
                    print("[System] Usage: /limit <max_model_calls> <max_tool_calls> (both >= 1)\n")
                continue

            if logging_enabled:
                print("[System] Processing request...", flush=True)
            started_at = time.perf_counter()
            result = await orchestrator.handle_turn(user_msg, ctx)
            if logging_enabled:
                print(
                    f"[System] Request finished in {time.perf_counter() - started_at:.1f}s"
                )
            print(f"\nConcierge [{result['status']}]: {result['reply']}\n")

            entry = {
                "timestamp": datetime.now(tz).isoformat(),
                "model": model_name,
                "timezone": tz.key,
                "guest_id": ctx.guest_id,
                "room": ctx.room,
                "input": user_msg,
                "output": result,
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
    finally:
        await orchestrator.close()


if __name__ == "__main__":
    asyncio.run(main())