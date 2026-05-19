"""Agentic AI engineering helpers for notebooks, tools, and examples."""

from agentic.config import (
    CONFIG,
    DEFAULT_OPENAI_EMBEDDING_MODEL,
    DEFAULT_OPENAI_MODEL,
    AgenticConfig,
    refresh_config,
)
from agentic.embeddings import (
    EmbeddingClient,
    EmbeddingConfig,
    create_embedding_client,
    embed_text,
    embed_texts,
)
from agentic.llm import (
    LLMClient,
    LLMConfig,
    LLMPerformance,
    OfflineChatModel,
    create_crewai_llm,
    create_dspy_lm,
    create_llm,
    create_llm_auto,
    timed_llm_call,
)
from agentic.tools import (
    ToolDefinition,
    ToolRegistry,
    default_tool_registry,
    get_current_utc_time,
    get_weather,
    search_flights,
    search_hotels,
)

__all__ = [
    "CONFIG",
    "DEFAULT_OPENAI_EMBEDDING_MODEL",
    "DEFAULT_OPENAI_MODEL",
    "AgenticConfig",
    "EmbeddingClient",
    "EmbeddingConfig",
    "LLMClient",
    "LLMConfig",
    "LLMPerformance",
    "OfflineChatModel",
    "ToolDefinition",
    "ToolRegistry",
    "create_crewai_llm",
    "create_dspy_lm",
    "create_embedding_client",
    "create_llm",
    "create_llm_auto",
    "default_tool_registry",
    "embed_text",
    "embed_texts",
    "get_current_utc_time",
    "get_weather",
    "refresh_config",
    "search_flights",
    "search_hotels",
    "timed_llm_call",
]
