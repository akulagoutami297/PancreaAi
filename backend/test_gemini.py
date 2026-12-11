"""Quick diagnostic script to verify GEMINI_API_KEY, model, and generate_content()."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

try:
    from dotenv import load_dotenv

    load_dotenv(BACKEND_DIR / ".env")
except ImportError:
    pass


def main() -> int:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
    timeout_ms = int(os.getenv("GEMINI_TIMEOUT_MS", "30000") or "30000")

    print(f"GEMINI_API_KEY set: {bool(api_key)}")
    print(f"GEMINI_API_KEY length: {len(api_key)}")
    print(f"GEMINI_MODEL: {model}")
    print(f"GEMINI_TIMEOUT_MS: {timeout_ms}")

    if not api_key:
        print("Error: GEMINI_API_KEY is not set.")
        return 1

    started = time.perf_counter()
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=timeout_ms))
        response = client.models.generate_content(
            model=model,
            contents="Reply with exact plain text: OK",
            config=types.GenerateContentConfig(temperature=0.0),
        )
        elapsed = time.perf_counter() - started
        print(f"Elapsed: {elapsed:.3f}s")
        print(f"Response text: {getattr(response, 'text', None)!r}")
        return 0
    except Exception as exc:
        elapsed = time.perf_counter() - started
        print(f"Elapsed: {elapsed:.3f}s")
        print(f"Exception: {type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
