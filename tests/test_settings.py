"""Tests for environment-driven settings (agent_ops/settings.py)."""

import pytest

from agent_ops.settings import Settings


def test_defaults_match_the_old_hardcoded_values():
    settings = Settings.from_env({})
    assert settings == Settings(
        llm_model="gpt-4o-mini",
        llm_base_url="https://api.openai.com/v1",
        llm_api_key=None,
        api_host="127.0.0.1",
        api_port=8000,
        max_cost_usd=1.0,
        max_tokens=10_000,
        retry_max_attempts=3,
        max_steps=None,
    )


def test_from_env_overrides_each_knob():
    settings = Settings.from_env(
        {
            "LLM_MODEL": "gpt-4o",
            "LLM_BASE_URL": "https://example.test/v1",
            "LLM_API_KEY": "sk-test",
            "API_HOST": "0.0.0.0",
            "API_PORT": "9000",
            "MAX_COST_USD": "2.5",
            "MAX_TOKENS": "500",
            "RETRY_MAX_ATTEMPTS": "5",
            "MAX_STEPS": "7",
        }
    )
    assert settings.llm_model == "gpt-4o"
    assert settings.llm_base_url == "https://example.test/v1"
    assert settings.llm_api_key == "sk-test"
    assert settings.api_host == "0.0.0.0"
    assert settings.api_port == 9000
    assert settings.max_cost_usd == 2.5
    assert settings.max_tokens == 500
    assert settings.retry_max_attempts == 5
    assert settings.max_steps == 7


def test_bad_integer_names_the_variable():
    with pytest.raises(ValueError, match="API_PORT"):
        Settings.from_env({"API_PORT": "eighty"})
    with pytest.raises(ValueError, match="MAX_TOKENS"):
        Settings.from_env({"MAX_TOKENS": "lots"})
    with pytest.raises(ValueError, match="MAX_STEPS"):
        Settings.from_env({"MAX_STEPS": "many"})


def test_bad_float_names_the_variable():
    with pytest.raises(ValueError, match="MAX_COST_USD"):
        Settings.from_env({"MAX_COST_USD": "free"})


def test_api_key_never_shown_in_repr():
    settings = Settings.from_env({"LLM_API_KEY": "sk-secret-value"})
    assert "sk-secret-value" not in repr(settings)
