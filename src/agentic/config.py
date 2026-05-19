"""Environment-driven runtime configuration for the agentic workspace."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

DEFAULT_OPENAI_MODEL = "gpt-5-mini"
DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"


@dataclass(frozen=True, slots=True)
class AgenticConfig:
    """Runtime configuration loaded from environment variables."""

    openai_api_key: str | None
    openai_model: str
    openai_embedding_model: str
    openai_timeout_seconds: float
    openai_max_retries: int
    openai_max_output_tokens: int
    openai_max_tool_rounds: int
    openai_temperature: float | None
    openai_reasoning_effort: str | None
    openai_org_id: str | None
    openai_project_id: str | None
    openweather_api_key: str | None
    openweather_base_url: str
    openweather_timeout_seconds: float

    @classmethod
    def from_env(cls) -> AgenticConfig:
        """Load configuration from `.env` and the process environment."""
        load_dotenv()
        openai_model = _env_string("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        return cls(
            openai_api_key=_env_optional_string("OPENAI_API_KEY"),
            openai_model=openai_model,
            openai_embedding_model=_env_string(
                "OPENAI_EMBEDDING_MODEL",
                DEFAULT_OPENAI_EMBEDDING_MODEL,
            ),
            openai_timeout_seconds=_env_float("OPENAI_TIMEOUT_SECONDS", 30.0),
            openai_max_retries=_env_int("OPENAI_MAX_RETRIES", 2),
            openai_max_output_tokens=_env_int("OPENAI_MAX_OUTPUT_TOKENS", 512),
            openai_max_tool_rounds=_env_int("OPENAI_MAX_TOOL_ROUNDS", 3),
            openai_temperature=_env_optional_float("OPENAI_TEMPERATURE"),
            openai_reasoning_effort=_env_optional_string("OPENAI_REASONING_EFFORT"),
            openai_org_id=_env_optional_string("OPENAI_ORG_ID"),
            openai_project_id=_env_optional_string("OPENAI_PROJECT_ID"),
            openweather_api_key=_env_optional_string("OPENWEATHER_API_KEY"),
            openweather_base_url=_env_string(
                "OPENWEATHER_BASE_URL",
                "https://api.openweathermap.org/data/2.5/weather",
            ),
            openweather_timeout_seconds=_env_float("OPENWEATHER_TIMEOUT_SECONDS", 10.0),
        )

    @property
    def active_model(self) -> str:
        """Return the default model used by local examples."""
        return self.openai_model

    @property
    def has_openai_key(self) -> bool:
        """Return whether direct OpenAI credentials are configured."""
        return self.openai_api_key is not None


def refresh_config() -> AgenticConfig:
    """Reload configuration after environment variables change."""
    return AgenticConfig.from_env()


def _env_optional_string(name: str) -> str | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    return value.strip()


def _env_string(name: str, default: str) -> str:
    value = _env_optional_string(name)
    return default if value is None else value


def _env_int(name: str, default: int) -> int:
    value = _env_optional_string(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = _env_optional_string(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_optional_float(name: str) -> float | None:
    value = _env_optional_string(name)
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


CONFIG = refresh_config()
