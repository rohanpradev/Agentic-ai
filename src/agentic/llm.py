"""OpenAI Responses API setup with env-driven settings and optional tools."""

from __future__ import annotations

import os
import sys
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter
from typing import Any, get_args, get_origin

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from agentic.config import DEFAULT_OPENAI_MODEL, AgenticConfig
from agentic.tools import ToolPayload, ToolRegistry, default_tool_registry


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """Runtime settings for the OpenAI Responses client."""

    model: str = DEFAULT_OPENAI_MODEL
    max_output_tokens: int = 512
    timeout_seconds: float = 30.0
    max_retries: int = 2
    max_tool_rounds: int = 3
    temperature: float | None = None
    reasoning_effort: str | None = None
    raise_on_error: bool = False

    @classmethod
    def from_env(cls) -> LLMConfig:
        """Build config from environment variables and a local .env file."""
        load_dotenv()
        return cls(
            model=os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
            max_output_tokens=_env_int("OPENAI_MAX_OUTPUT_TOKENS", 512),
            timeout_seconds=_env_float("OPENAI_TIMEOUT_SECONDS", 30.0),
            max_retries=_env_int("OPENAI_MAX_RETRIES", 2),
            max_tool_rounds=_env_int("OPENAI_MAX_TOOL_ROUNDS", 3),
            temperature=_env_optional_float("OPENAI_TEMPERATURE"),
            reasoning_effort=_env_optional_string("OPENAI_REASONING_EFFORT"),
            raise_on_error=_env_bool("OPENAI_RAISE_ON_ERROR", False),
        )

    @classmethod
    def from_agentic_config(cls, config: AgenticConfig) -> LLMConfig:
        """Build LLM settings from the shared workspace config."""
        return cls(
            model=config.openai_model,
            max_output_tokens=config.openai_max_output_tokens,
            timeout_seconds=config.openai_timeout_seconds,
            max_retries=config.openai_max_retries,
            max_tool_rounds=config.openai_max_tool_rounds,
            temperature=config.openai_temperature,
            reasoning_effort=config.openai_reasoning_effort,
        )


class LLMSetupError(RuntimeError):
    """Raised when an LLM request cannot be completed in strict mode."""


class LLMClient:
    """Small production-style wrapper around the OpenAI Responses API."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        tool_registry: ToolRegistry | None = None,
    ) -> None:
        """Initialize the OpenAI client only when credentials are configured."""
        load_dotenv()
        self.config = config or LLMConfig.from_env()
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.tool_registry = tool_registry or default_tool_registry()
        self._client = self._build_client()

    @property
    def openai_available(self) -> bool:
        """Return whether the client can make OpenAI API calls."""
        return self._client is not None

    @staticmethod
    @lru_cache(maxsize=256)
    def normalize_prompt(prompt: str) -> str:
        """Normalize repeated prompts before sending them to the model."""
        return prompt.strip()

    def call(self, prompt: str, *, instructions: str | None = None) -> str:
        """Return a text response without exposing local tools."""
        normalized_prompt = self.normalize_prompt(prompt)
        if self._client is None:
            return self._offline_fallback(normalized_prompt, tool_names=[])

        try:
            response = self._create_response(
                input_items=normalized_prompt,
                instructions=instructions,
                tools=[],
            )
            return self._response_text(response)
        except Exception as exc:  # pragma: no cover
            return self._handle_error(exc)

    def call_with_tools(
        self,
        prompt: str,
        *,
        instructions: str | None = None,
        tool_registry: ToolRegistry | None = None,
    ) -> str:
        """Return a text response after completing any model-requested tool calls."""
        normalized_prompt = self.normalize_prompt(prompt)
        registry = tool_registry or self.tool_registry
        if self._client is None:
            tool_names = [str(tool.get("name", "")) for tool in registry.openai_tools()]
            return self._offline_fallback(normalized_prompt, tool_names=tool_names)

        try:
            return self._run_tool_loop(normalized_prompt, instructions, registry)
        except Exception as exc:  # pragma: no cover
            return self._handle_error(exc)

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

    def _run_tool_loop(
        self,
        prompt: str,
        instructions: str | None,
        registry: ToolRegistry,
    ) -> str:
        input_items: list[Any] = [{"role": "user", "content": prompt}]
        tools = registry.openai_tools()
        response = self._create_response(
            input_items=input_items,
            instructions=instructions,
            tools=tools,
        )

        for _ in range(self.config.max_tool_rounds):
            tool_calls = self._tool_calls(response)
            if not tool_calls:
                return self._response_text(response)

            output_items = getattr(response, "output", [])
            if isinstance(output_items, list):
                input_items.extend(output_items)

            for tool_call in tool_calls:
                name = str(getattr(tool_call, "name", ""))
                arguments = getattr(tool_call, "arguments", None)
                call_id = str(getattr(tool_call, "call_id", ""))
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": registry.run(name, arguments),
                    }
                )

            response = self._create_response(
                input_items=input_items,
                instructions=instructions,
                tools=tools,
            )

        return self._response_text(response)

    def _create_response(
        self,
        input_items: str | list[Any],
        instructions: str | None,
        tools: list[ToolPayload],
    ) -> object:
        if self._client is None:
            raise LLMSetupError("OpenAI client is not configured")

        request: dict[str, Any] = {
            "model": self.config.model,
            "input": input_items,
            "max_output_tokens": self.config.max_output_tokens,
        }
        if instructions:
            request["instructions"] = instructions
        if tools:
            request["tools"] = tools
        if self.config.temperature is not None:
            request["temperature"] = self.config.temperature
        if self.config.reasoning_effort:
            request["reasoning"] = {"effort": self.config.reasoning_effort}

        return self._client.responses.create(**request)

    @staticmethod
    def _tool_calls(response: object) -> list[object]:
        output_items = getattr(response, "output", [])
        if not isinstance(output_items, list):
            return []
        return [item for item in output_items if getattr(item, "type", None) == "function_call"]

    @staticmethod
    def _response_text(response: object) -> str:
        output_text = getattr(response, "output_text", None)
        if isinstance(output_text, str):
            return output_text
        return str(response)

    def _offline_fallback(self, prompt: str, tool_names: Sequence[str]) -> str:
        summary = prompt if len(prompt) <= 256 else f"{prompt[:256]}..."
        tools = ", ".join(name for name in tool_names if name) or "none"
        return (
            "[offline-fallback] "
            f"model={self.config.model} prompt_len={len(prompt)} tools={tools} "
            f"summary={summary}"
        )

    def _handle_error(self, exc: Exception) -> str:
        if self.config.raise_on_error:
            raise LLMSetupError(str(exc)) from exc
        return f"[llm-error] {type(exc).__name__}: {exc}"


@dataclass(frozen=True, slots=True)
class LLMPerformance:
    """Timing metadata for a single LLM call."""

    prompt: str
    duration_seconds: float
    output_length: int
    source: str


@dataclass(frozen=True, slots=True)
class OfflineMessage:
    """Minimal async chat message used when external credentials are absent."""

    content: str


class OfflineChatModel:
    """Small LangChain-like fallback used by notebooks without paid API keys."""

    def __init__(self, model: str = DEFAULT_OPENAI_MODEL) -> None:
        """Initialize a deterministic offline model."""
        self.model = model

    async def ainvoke(self, messages: object, **_: object) -> OfflineMessage:
        """Return a deterministic offline response."""
        return OfflineMessage(content=_offline_content(messages, self.model))

    async def astream(self, messages: object, **_: object) -> AsyncIterator[OfflineMessage]:
        """Yield a deterministic response in chunks."""
        for token in _offline_content(messages, self.model).split():
            yield OfflineMessage(content=f"{token} ")

    def with_structured_output(self, schema: type[BaseModel]) -> OfflineStructuredModel:
        """Return a deterministic structured-output wrapper."""
        return OfflineStructuredModel(schema)


class OfflineStructuredModel:
    """Minimal structured output wrapper for offline notebooks."""

    def __init__(self, schema: type[BaseModel]) -> None:
        """Store the Pydantic schema used for deterministic output."""
        self.schema = schema

    async def ainvoke(self, _: object, **__: object) -> BaseModel:
        """Return a deterministic instance of the requested schema."""
        return _build_model(self.schema)


async def create_llm_auto() -> object:
    """Return a notebook-friendly LLM with OpenAI first and offline fallback second."""
    return create_llm()


def create_llm() -> object:
    """Return a LangChain chat model when installed, otherwise an offline model."""
    config = AgenticConfig.from_env()
    if not config.has_openai_key:
        return OfflineChatModel(config.active_model)

    try:
        from langchain_openai import ChatOpenAI  # type: ignore[import-not-found]
    except ImportError:
        return OfflineChatModel(config.active_model)

    kwargs: dict[str, object] = {
        "model": config.active_model,
        "timeout": config.openai_timeout_seconds,
        "max_retries": config.openai_max_retries,
    }
    if config.openai_temperature is not None:
        kwargs["temperature"] = config.openai_temperature
    return ChatOpenAI(**kwargs)


async def create_crewai_llm() -> object:
    """Return a CrewAI LLM when CrewAI is installed, otherwise an offline model."""
    config = AgenticConfig.from_env()
    try:
        from crewai import LLM  # type: ignore[import-not-found]
    except ImportError:
        return OfflineChatModel(config.active_model)
    return LLM(model=config.active_model)


async def create_dspy_lm() -> object:
    """Return a DSPy language model when DSPy is installed, otherwise offline fallback."""
    config = AgenticConfig.from_env()
    try:
        import dspy  # type: ignore[import-not-found]
    except ImportError:
        return OfflineChatModel(config.active_model)

    if config.has_openai_key:
        return dspy.LM(f"openai/{config.active_model}", api_key=config.openai_api_key)
    return OfflineChatModel(config.active_model)


def timed_llm_call(client: LLMClient, prompt: str, *, use_tools: bool = False) -> LLMPerformance:
    """Run an LLM call and return lightweight performance metadata."""
    start = perf_counter()
    output = client.call_with_tools(prompt) if use_tools else client.call(prompt)
    end = perf_counter()
    source = "openai-tools" if client.openai_available and use_tools else "openai"
    if not client.openai_available:
        source = "offline-fallback"
    return LLMPerformance(
        prompt=prompt,
        duration_seconds=end - start,
        output_length=len(output),
        source=source,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run a tiny CLI smoke test for the LLM setup."""
    args = list(sys.argv[1:] if argv is None else argv)
    use_tools = "--tools" in args
    args = [arg for arg in args if arg != "--tools"]
    prompt = " ".join(args) or "Say hello in one short sentence."

    client = LLMClient()
    output = client.call_with_tools(prompt) if use_tools else client.call(prompt)
    print(output)
    return 0


def _build_model(schema: type[BaseModel]) -> BaseModel:
    values = {
        name: _sample_value(name, field.annotation) for name, field in schema.model_fields.items()
    }
    return schema(**values)


def _sample_value(name: str, annotation: object) -> object:
    origin = get_origin(annotation)
    args = get_args(annotation)
    lowered_name = name.lower()

    if lowered_name in {"code", "fixed_code"}:
        return (
            "def flatten(value):\n"
            "    if isinstance(value, (list, tuple)):\n"
            "        result = []\n"
            "        for item in value:\n"
            "            result.extend(flatten(item))\n"
            "        return result\n"
            "    return [value]\n\n"
            "result = flatten([1, [2, [3, [4, [5]]]]])\n"
        )
    if lowered_name == "specialist":
        return "coder"
    if lowered_name == "description":
        return "Offline placeholder task."
    if "score" in lowered_name or "confidence" in lowered_name:
        return 8.0
    if lowered_name in {"meets_criteria", "accepted"}:
        return True
    if lowered_name in {"dependencies"}:
        return []
    if lowered_name == "id":
        return 1
    if origin is list:
        item_type = args[0] if args else str
        if isinstance(item_type, type) and issubclass(item_type, BaseModel):
            return [_build_model(item_type)]
        return ["Offline placeholder."]
    if annotation is bool:
        return True
    if annotation is int:
        return 1
    if annotation is float:
        return 8.0
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return _build_model(annotation)
    return "Offline placeholder."


def _offline_content(messages: object, model: str) -> str:
    text = str(messages)
    if len(text) > 160:
        text = f"{text[:160]}..."
    return f"[offline-llm:{model}] {text}"


def _env_optional_string(name: str) -> str | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    return value.strip()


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


def _env_bool(name: str, default: bool) -> bool:
    value = _env_optional_string(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


if __name__ == "__main__":
    raise SystemExit(main())
