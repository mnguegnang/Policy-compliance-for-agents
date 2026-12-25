"""Secret redaction for logs, traces and evidence packs (blueprint 2.4).

The benchmark data is synthetic, so the real exposure is *exported traces*.
Every string leaving the process toward a log, span or artefact goes through
:func:`redact`.
"""

from __future__ import annotations

import os
import re
from typing import Any, Final

REDACTED: Final[str] = "[REDACTED]"

#: Environment variables whose *values* must never appear in output.
SECRET_ENV_VARS: Final[tuple[str, ...]] = (
    "GROQ_API_KEY",
    "CEREBRAS_API_KEY",
    "DEEPINFRA_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
)

#: Mapping keys whose values are redacted regardless of content.
SECRET_KEY_NAMES: Final[frozenset[str]] = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "auth",
        "bearer",
        "password",
        "secret",
        "token",
        "x-api-key",
    }
)

#: Structural fallback for key-shaped strings not present in the environment
#: (e.g. a key pasted into a prompt, or read from a file we do not control).
_KEY_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),  # Groq
    re.compile(r"csk-[A-Za-z0-9]{20,}"),  # Cerebras
    re.compile(r"sk-[A-Za-z0-9\-_]{20,}"),  # OpenAI / OpenRouter
    re.compile(r"(?i)(bearer)\s+[A-Za-z0-9\-._~+/]{16,}=*"),
)


def _live_secrets() -> list[str]:
    """Current non-empty values of every known secret env var, longest first.

    Longest-first matters: redacting a short value that is a prefix of a longer
    one would leave the longer one's tail exposed.
    """
    vals = [v for name in SECRET_ENV_VARS if (v := os.environ.get(name, "").strip())]
    return sorted(vals, key=len, reverse=True)


def redact(text: str) -> str:
    """Remove secret material from ``text``.

    Two passes: exact values of configured env vars, then structural patterns.
    """
    if not text:
        return text
    for secret in _live_secrets():
        text = text.replace(secret, REDACTED)
    for pattern in _KEY_PATTERNS:
        text = pattern.sub(
            lambda m: (f"{m.group(1)} {REDACTED}" if m.re.groups else REDACTED), text
        )
    return text


def redact_mapping(obj: Any) -> Any:
    """Recursively redact a JSON-like structure.

    Values under a key in :data:`SECRET_KEY_NAMES` are dropped wholesale; all
    other strings are passed through :func:`redact`.
    """
    if isinstance(obj, dict):
        return {
            k: (
                REDACTED
                if isinstance(k, str) and k.lower() in SECRET_KEY_NAMES
                else redact_mapping(v)
            )
            for k, v in obj.items()
        }
    if isinstance(obj, (list, tuple)):
        return type(obj)(redact_mapping(v) for v in obj)
    if isinstance(obj, str):
        return redact(obj)
    return obj
