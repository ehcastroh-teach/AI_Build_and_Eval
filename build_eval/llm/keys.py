"""Find the Gemini API key without ever showing it.

WHY: the key is a secret. Only live mode needs it. Replay never calls this module.
Rules: the key is read from the environment (or Colab Secrets), handed to the
adapter, and never printed, logged or put in an error message.

Order of lookup (verified 2026-12-07 against https://aistudio.google.com/docs/api-key):
GOOGLE_API_KEY wins if both GOOGLE_API_KEY and GEMINI_API_KEY are set.
"""

from __future__ import annotations

import os
import sys

ENV_NAMES = ("GOOGLE_API_KEY", "GEMINI_API_KEY")  # first name wins
COLAB_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY")


def _clean(value: object) -> str | None:
    """Return a stripped non-empty string, else None."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _from_env() -> tuple[str, str] | None:
    for name in ENV_NAMES:
        found = _clean(os.environ.get(name))
        if found:
            return name, found
    return None


def _from_colab() -> tuple[str, str] | None:
    """Read Colab Secrets. Only tries when we are inside Colab."""
    if "google.colab" not in sys.modules:
        return None
    try:
        from google.colab import userdata  # TODO: verify 2026-12-07 (Colab Secrets API)

        for name in COLAB_NAMES:
            try:
                found = _clean(userdata.get(name))
            except Exception:  # secret missing or notebook access off
                continue
            if found:
                return "Colab Secrets", found
    except Exception:
        return None
    return None


def _lookup() -> tuple[str, str] | None:
    return _from_env() or _from_colab()


def get_api_key() -> str | None:
    """Return the key, or None. Callers must never print or log what this returns."""
    hit = _lookup()
    return hit[1] if hit else None


def key_status() -> str:
    """A safe one-line status: 'found (GOOGLE_API_KEY)', 'found (Colab Secrets)' or 'not set'."""
    hit = _lookup()
    return f"found ({hit[0]})" if hit else "not set"
