import asyncio
import logging
import os
from pathlib import Path
import time
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ServerError

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=False)

logger = logging.getLogger(__name__)


def _require_env(name: str) -> str:
    val = os.getenv(name, "").strip()
    if not val:
        raise RuntimeError(f"Set {name} in {ENV_PATH}.")
    return val


def _require_positive_int(name: str) -> int:
    raw = _require_env(name)
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid {name}='{raw}' in {ENV_PATH}; expected a positive integer."
        ) from exc
    if value < 1:
        raise RuntimeError(
            f"Invalid {name}={value} in {ENV_PATH}; expected >= 1."
        )
    return value


def _require_positive_float(name: str) -> float:
    raw = _require_env(name)
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid {name}='{raw}' in {ENV_PATH}; expected a positive number."
        ) from exc
    if value <= 0:
        raise RuntimeError(
            f"Invalid {name}={value} in {ENV_PATH}; expected > 0."
        )
    return value


GEMINI_TIMEOUT_SECONDS = _require_positive_float("GEMINI_TIMEOUT_SECONDS")


def get_app_timezone() -> ZoneInfo:
    tz_name = _require_env("APP_TIMEZONE")
    try:
        return ZoneInfo(tz_name)
    except ZoneInfoNotFoundError as exc:
        raise RuntimeError(
            f"Invalid APP_TIMEZONE='{tz_name}' in {ENV_PATH}; use a valid IANA timezone (e.g. Asia/Kolkata)."
        ) from exc


def get_gemini_model() -> str:
    return _require_env("GEMINI_MODEL")


def get_fallback_model() -> str | None:
    val = os.getenv("GEMINI_FALLBACK_MODEL", "").strip()
    return val or None


def get_max_model_calls() -> int:
    return _require_positive_int("MAX_MODEL_CALLS")


def get_max_tool_calls_per_tool() -> int:
    return _require_positive_int("MAX_TOOL_CALLS_PER_TOOL")


def get_gemini_client() -> genai.Client:
    api_key = _require_env("GEMINI_API_KEY")
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=int((GEMINI_TIMEOUT_SECONDS + 2) * 1000)),
    )


async def generate_with_retry(
    client: genai.Client,
    model: str,
    contents: Any,
    config: types.GenerateContentConfig,
    max_retries: int = 1,
    base_delay: float = 1.5,
):
    fallback = get_fallback_model()
    models_to_try = [model] + ([fallback] if fallback and fallback != model else [])

    for m in models_to_try:
        for attempt in range(max_retries + 1):
            started_at = time.perf_counter()
            try:
                logger.info(
                    "Gemini request started (model=%s, attempt=%d/%d)",
                    m,
                    attempt + 1,
                    max_retries + 1,
                )
                response = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=m,
                        contents=contents,
                        config=config,
                    ),
                    timeout=GEMINI_TIMEOUT_SECONDS,
                )
                logger.info(
                    "Gemini request completed (model=%s, elapsed=%.1fs)",
                    m,
                    time.perf_counter() - started_at,
                )
                return response
            except TimeoutError as exc:
                logger.warning(
                    "Gemini request timed out (model=%s, elapsed=%.1fs)",
                    m,
                    time.perf_counter() - started_at,
                )
                raise TimeoutError(
                    f"Gemini did not respond within {GEMINI_TIMEOUT_SECONDS:g} seconds."
                ) from exc
            except ServerError as exc:
                is_transient = exc.code == 503 or "UNAVAILABLE" in str(exc)
                if not is_transient or attempt == max_retries:
                    if m == models_to_try[-1]:
                        raise
                    break
                sleep_for = base_delay * (2 ** attempt)
                await asyncio.sleep(sleep_for)