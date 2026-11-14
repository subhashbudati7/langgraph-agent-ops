"""Environment-driven settings for serving and demos.

One place reads every env var the scripts use, with defaults and
clear errors on bad values, so `serve_api.py` and `demo_llm.py` stop
parsing `os.environ` ad hoc. The API key is never shown in repr.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field


def _int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = env.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _optional_int(env: Mapping[str, str], name: str) -> int | None:
    raw = env.get(name)
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """All env-driven knobs, with the defaults the scripts used before."""

    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str | None = field(default=None, repr=False)
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    max_cost_usd: float = 1.0
    max_tokens: int = 10_000
    retry_max_attempts: int = 3
    max_steps: int | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from `env` (default: the real environment)."""
        source = os.environ if env is None else env
        return cls(
            llm_model=source.get("LLM_MODEL", "gpt-4o-mini"),
            llm_base_url=source.get("LLM_BASE_URL", "https://api.openai.com/v1"),
            llm_api_key=source.get("LLM_API_KEY"),
            api_host=source.get("API_HOST", "127.0.0.1"),
            api_port=_int(source, "API_PORT", 8000),
            max_cost_usd=_float(source, "MAX_COST_USD", 1.0),
            max_tokens=_int(source, "MAX_TOKENS", 10_000),
            retry_max_attempts=_int(source, "RETRY_MAX_ATTEMPTS", 3),
            max_steps=_optional_int(source, "MAX_STEPS"),
        )
