from __future__ import annotations

import pytest

from agentic.config import AgenticConfig
from agentic.embeddings import EmbeddingClient, EmbeddingConfig


def test_embedding_config_defaults_to_small_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Embedding config uses the intended notebook default model."""
    monkeypatch.delenv("OPENAI_EMBEDDING_MODEL", raising=False)

    config = EmbeddingConfig.from_env()

    assert config.model == "text-embedding-3-small"


def test_agentic_config_includes_embedding_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shared config exposes the notebook embedding model."""
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    config = AgenticConfig.from_env()

    assert config.openai_embedding_model == "text-embedding-3-small"


def test_embedding_client_uses_offline_fallback_without_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Embeddings remain deterministic when no API key is configured."""
    monkeypatch.setenv("OPENAI_API_KEY", "")
    client = EmbeddingClient(config=EmbeddingConfig(dimensions=8))

    first = client.embed_text("agentic retrieval")
    second = client.embed_text("agentic retrieval")

    assert first == second
    assert len(first) == 8
    assert all(-1.0 <= value <= 1.0 for value in first)
