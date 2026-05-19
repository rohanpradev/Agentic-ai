"""Embedding helpers for notebook retrieval and semantic-search examples."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import OpenAI

from agentic.config import DEFAULT_OPENAI_EMBEDDING_MODEL

DEFAULT_OFFLINE_EMBEDDING_DIMENSIONS = 64


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    """Runtime settings for OpenAI embedding calls."""

    model: str = DEFAULT_OPENAI_EMBEDDING_MODEL
    dimensions: int | None = None
    timeout_seconds: float = 30.0
    max_retries: int = 2

    @classmethod
    def from_env(cls) -> EmbeddingConfig:
        """Build embedding settings from environment variables."""
        load_dotenv()
        return cls(
            model=_env_string("OPENAI_EMBEDDING_MODEL", DEFAULT_OPENAI_EMBEDDING_MODEL),
            dimensions=_env_optional_int("OPENAI_EMBEDDING_DIMENSIONS"),
            timeout_seconds=_env_float("OPENAI_TIMEOUT_SECONDS", 30.0),
            max_retries=_env_int("OPENAI_MAX_RETRIES", 2),
        )


class EmbeddingClient:
    """Small OpenAI embeddings wrapper with an offline fallback."""

    def __init__(self, config: EmbeddingConfig | None = None) -> None:
        """Initialize the embedding client only when credentials are configured."""
        load_dotenv()
        self.config = config or EmbeddingConfig.from_env()
        self.api_key = _env_optional_string("OPENAI_API_KEY")
        self._client = self._build_client()

    @property
    def openai_available(self) -> bool:
        """Return whether live OpenAI embedding calls are available."""
        return self._client is not None

    def embed_text(self, text: str) -> list[float]:
        """Embed one text string."""
        return self.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple text strings in one API call when possible."""
        normalized = [text.strip() for text in texts]
        if not normalized:
            return []
        if self._client is None:
            return [_offline_embedding(text, self.config.dimensions) for text in normalized]

        if self.config.dimensions is None:
            response = self._client.embeddings.create(
                model=self.config.model,
                input=normalized,
            )
        else:
            response = self._client.embeddings.create(
                model=self.config.model,
                input=normalized,
                dimensions=self.config.dimensions,
            )
        return [list(item.embedding) for item in response.data]

    def _build_client(self) -> OpenAI | None:
        if not self.api_key:
            return None
        return OpenAI(
            api_key=self.api_key,
            organization=_env_optional_string("OPENAI_ORG_ID"),
            project=_env_optional_string("OPENAI_PROJECT_ID"),
            timeout=self.config.timeout_seconds,
            max_retries=self.config.max_retries,
        )


def create_embedding_client() -> EmbeddingClient:
    """Create the default embedding client for notebooks and examples."""
    return EmbeddingClient()


def embed_text(text: str) -> list[float]:
    """Embed one text string with the default embedding client."""
    return create_embedding_client().embed_text(text)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed multiple text strings with the default embedding client."""
    return create_embedding_client().embed_texts(texts)


def _offline_embedding(text: str, dimensions: int | None) -> list[float]:
    size = dimensions or DEFAULT_OFFLINE_EMBEDDING_DIMENSIONS
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    values: list[float] = []

    while len(values) < size:
        digest = hashlib.sha256(digest).digest()
        values.extend(((byte / 127.5) - 1.0) for byte in digest)

    return values[:size]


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


def _env_optional_int(name: str) -> int | None:
    value = _env_optional_string(name)
    if value is None:
        return None
    try:
        parsed = int(value)
    except ValueError:
        return None
    return parsed if parsed > 0 else None


def _env_float(name: str, default: float) -> float:
    value = _env_optional_string(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default
