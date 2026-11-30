import asyncio
import logging
import os
from pathlib import Path
import time
from typing import Any
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ServerError

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=False)
logger = logging.getLogger(__name__)
timeout_value = os.getenv("GEMINI_TIMEOUT_SECONDS", "").strip()
if not timeout_value:
    raise RuntimeError(f"Set GEMINI_TIMEOUT_SECONDS in {ENV_PATH}.")
GEMINI_TIMEOUT_SECONDS = float(timeout_value)


def get_gemini_model() -> str:
    model = os.getenv("GEMINI_MODEL", "").strip()
    if not model:
        raise RuntimeError(f"Set GEMINI_MODEL in {ENV_PATH}.")
    return model


def get_fallback_model() -> str | None:
    val = os.getenv("GEMINI_FALLBACK_MODEL", "").strip()
    return val or None


def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            f"GEMINI_API_KEY is missing. Add it to {ENV_PATH} before running the concierge."
        )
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