import asyncio
import json
import logging
import os
from datetime import datetime
from pathlib import Path
import time

from agent.context import GuestContext
from agent.gemini_config import get_gemini_model
from agent.orchestrator import HostelOrchestrator
from agent.specialists import build_specialists


async def main() -> None:
    logging_value = os.getenv("APP_LOGGING_ENABLED", "").strip().lower()
    if logging_value not in {"1", "0", "true", "false", "yes", "no", "on", "off"}:
        raise RuntimeError("Set APP_LOGGING_ENABLED to true or false in .env.")
    logging_enabled = logging_value in {
        "1",
        "true",
        "yes",
        "on",
    }
    if logging_enabled:
        logging.disable(logging.NOTSET)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    else:
        logging.disable(logging.CRITICAL)
    ctx = GuestContext(guest_id="G-101", room="305")
    model_name = get_gemini_model()
    orchestrator = HostelOrchestrator(
        specialists=build_specialists(model=model_name),
        model=model_name,
    )
    log_path = Path("demo_session_log.jsonl")

    if logging_enabled:
        print("[System] Preparing MCP connections...", flush=True)
    await orchestrator.warmup()

    print("=== Sunrise Hostel Concierge — Interactive Demo (Gemini) ===")
    print(f"Model: {model_name} | Guest={ctx.guest_id}, Room={ctx.room}")
    print("Commands: '/quit' to exit.\n")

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


            if logging_enabled:
                print("[System] Processing request...", flush=True)
            started_at = time.perf_counter()
            result = await orchestrator.handle_turn(user_msg, ctx)
            if logging_enabled:
                print(f"[System] Request finished in {time.perf_counter() - started_at:.1f}s")
            print(f"\nConcierge [{result['status']}]: {result['reply']}\n")

            entry = {
                "timestamp": datetime.now().isoformat(),
                "model": model_name,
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