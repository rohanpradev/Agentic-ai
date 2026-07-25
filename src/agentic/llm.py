"""OpenAI Responses API setup with env-driven settings and optional tools."""

from __future__ import annotations

import os
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Literal, cast, get_args, get_origin
from uuid import uuid4

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from agentic.config import DEFAULT_OPENAI_MODEL, AgenticConfig
from agentic.tools import (
    ToolCaller,
    ToolExecutionContext,
    ToolPayload,
    ToolRegistry,
    default_tool_registry,
)


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """Runtime settings for the OpenAI Responses client."""

    model: str = DEFAULT_OPENAI_MODEL
    max_output_tokens: int = 512
    timeout_seconds: float = 30.0
    max_retries: int = 2
    max_tool_rounds: int = 3
    max_tool_calls: int | None = None
    parallel_tool_calls: bool | None = None
    temperature: float | None = None
    reasoning_effort: str | None = None
    reasoning_mode: str | None = None
    reasoning_context: str | None = None
    text_verbosity: str | None = None
    prompt_cache_key: str | None = None
    prompt_cache_mode: str | None = None
    prompt_cache_ttl: str | None = None
    safety_identifier: str | None = None
    previous_response_id: str | None = None
    store: bool | None = None
    include_encrypted_reasoning: bool = False
    raise_on_error: bool = False

    @classmethod
    def from_env(cls) -> LLMConfig:
        """Build config from environment variables and a local .env file."""
        shared = AgenticConfig.from_env()
        base = cls.from_agentic_config(shared)
        return replace(base, raise_on_error=_env_bool("OPENAI_RAISE_ON_ERROR", False))

    @classmethod
    def from_agentic_config(cls, config: AgenticConfig) -> LLMConfig:
        """Build LLM settings from the shared workspace config."""
        return cls(
            model=config.openai_model,
            max_output_tokens=config.openai_max_output_tokens,
            timeout_seconds=config.openai_timeout_seconds,
            max_retries=config.openai_max_retries,
            max_tool_rounds=config.openai_max_tool_rounds,
            max_tool_calls=config.openai_max_tool_calls,
            parallel_tool_calls=config.openai_parallel_tool_calls,
            temperature=config.openai_temperature,
            reasoning_effort=config.openai_reasoning_effort,
            reasoning_mode=config.openai_reasoning_mode,
            reasoning_context=config.openai_reasoning_context,
            text_verbosity=config.openai_text_verbosity,
            prompt_cache_key=config.openai_prompt_cache_key,
            prompt_cache_mode=config.openai_prompt_cache_mode,
            prompt_cache_ttl=config.openai_prompt_cache_ttl,
            safety_identifier=config.openai_safety_identifier,
            store=config.openai_store,
            include_encrypted_reasoning=config.openai_include_encrypted_reasoning,
        )


class LLMSetupError(RuntimeError):
    """Raised when an LLM request cannot be completed in strict mode."""


BackgroundStatus = Literal[
    "queued",
    "in_progress",
    "completed",
    "failed",
    "cancelled",
    "incomplete",
]
BackgroundSource = Literal["openai-background", "offline-fallback"]
TERMINAL_BACKGROUND_STATUSES = frozenset({"completed", "failed", "cancelled", "incomplete"})


@dataclass(frozen=True, slots=True)
class BackgroundResponse:
    """Provider-neutral snapshot of a long-running Responses API request."""

    id: str
    status: BackgroundStatus
    model: str
    output: str | None
    error: str | None
    source: BackgroundSource

    @property
    def terminal(self) -> bool:
        """Return whether the response has reached a terminal state."""
        return self.status in TERMINAL_BACKGROUND_STATUSES


class LLMClient:
    """Small production-style wrapper around the OpenAI Responses API."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        tool_registry: ToolRegistry | None = None,
        *,
        offline: bool = False,
    ) -> None:
        """Initialize the OpenAI client only when credentials are configured."""
        load_dotenv()
        self.config = config or LLMConfig.from_env()
        self.api_key = None if offline else _env_optional_string("OPENAI_API_KEY")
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

    def call(
        self,
        prompt: str,
        *,
        instructions: str | None = None,
        hosted_tools: Sequence[ToolPayload] | None = None,
    ) -> str:
        """Return a text response without exposing local tools."""
        return self.call_with_hosted_tools(
            prompt,
            instructions=instructions,
            hosted_tools=hosted_tools,
        )

    def call_with_hosted_tools(
        self,
        prompt: str,
        *,
        instructions: str | None = None,
        hosted_tools: Sequence[ToolPayload] | None = None,
    ) -> str:
        """Return a text response with optional OpenAI-hosted tools."""
        normalized_prompt = self.normalize_prompt(prompt)
        tools = list(hosted_tools or [])
        if self._client is None:
            tool_names = [str(tool.get("type", "")) for tool in tools]
            return self._offline_fallback(normalized_prompt, tool_names=tool_names)

        try:
            response = self._create_response(
                input_items=normalized_prompt,
                instructions=instructions,
                tools=tools,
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
        hosted_tools: Sequence[ToolPayload] | None = None,
    ) -> str:
        """Return a text response after completing any model-requested tool calls."""
        normalized_prompt = self.normalize_prompt(prompt)
        registry = tool_registry or self.tool_registry
        hosted_tool_payloads = list(hosted_tools or [])
        if self._client is None:
            tool_names = [str(tool.get("name", "")) for tool in registry.openai_tools()]
            tool_names.extend(str(tool.get("type", "")) for tool in hosted_tool_payloads)
            return self._offline_fallback(normalized_prompt, tool_names=tool_names)

        try:
            return self._run_tool_loop(
                normalized_prompt,
                instructions,
                registry,
                hosted_tool_payloads,
            )
        except Exception as exc:  # pragma: no cover
            return self._handle_error(exc)

    def start_background(
        self,
        prompt: str,
        *,
        instructions: str | None = None,
        hosted_tools: Sequence[ToolPayload] | None = None,
    ) -> BackgroundResponse:
        """Start a stored background response for long-running hosted work."""
        normalized_prompt = self.normalize_prompt(prompt)
        tools = list(hosted_tools or [])
        if self._client is None:
            fingerprint = repr(
                (
                    self.config.model,
                    normalized_prompt,
                    instructions,
                    tuple(sorted(str(tool) for tool in tools)),
                    self.config.previous_response_id,
                )
            )
            digest = sha256(fingerprint.encode()).hexdigest()[:24]
            return BackgroundResponse(
                id=f"offline_{digest}",
                status="completed",
                model=self.config.model,
                output=self._offline_fallback(
                    normalized_prompt,
                    [str(tool.get("type", "")) for tool in tools],
                ),
                error=None,
                source="offline-fallback",
            )

        response = self._create_response(
            input_items=normalized_prompt,
            instructions=instructions,
            tools=tools,
            background=True,
        )
        return self._background_snapshot(response, source="openai-background")

    def retrieve_background(self, response_id: str) -> BackgroundResponse:
        """Retrieve the latest state of an OpenAI background response."""
        if self._client is None:
            raise LLMSetupError("OpenAI client is required to retrieve a background response")
        response = self._client.responses.retrieve(response_id)
        return self._background_snapshot(response, source="openai-background")

    def cancel_background(self, response_id: str) -> BackgroundResponse:
        """Idempotently request cancellation of an OpenAI background response."""
        if self._client is None:
            raise LLMSetupError("OpenAI client is required to cancel a background response")
        response = self._client.responses.cancel(response_id)
        return self._background_snapshot(response, source="openai-background")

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
        hosted_tools: list[ToolPayload],
    ) -> str:
        input_items: list[Any] = [{"role": "user", "content": prompt}]
        tools = [*registry.openai_tools(), *hosted_tools]
        local_tool_budget = self.config.max_tool_calls or self.config.max_tool_rounds * 8
        execution_context = ToolExecutionContext(
            run_id=f"llm:{uuid4().hex}",
            principal_id=self.config.safety_identifier or "llm-client",
            max_tool_calls=local_tool_budget,
        )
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
                caller = _tool_caller(getattr(tool_call, "caller", None))
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": registry.run(
                            name,
                            arguments,
                            execution_context=replace(
                                execution_context,
                                caller=caller,
                                call_id=call_id or None,
                            ),
                        ),
                    }
                )

            response = self._create_response(
                input_items=input_items,
                instructions=instructions,
                tools=tools,
                include_previous_response=False,
            )

        return self._response_text(response)

    def _create_response(
        self,
        input_items: str | list[Any],
        instructions: str | None,
        tools: list[ToolPayload],
        *,
        background: bool = False,
        include_previous_response: bool = True,
    ) -> object:
        if self._client is None:
            raise LLMSetupError("OpenAI client is not configured")

        request = self._build_response_request(
            input_items=input_items,
            instructions=instructions,
            tools=tools,
            background=background,
            include_previous_response=include_previous_response,
        )
        return self._client.responses.create(**request)

    def _build_response_request(
        self,
        *,
        input_items: str | list[Any],
        instructions: str | None,
        tools: list[ToolPayload],
        background: bool = False,
        include_previous_response: bool = True,
    ) -> dict[str, Any]:
        """Build one Responses API payload from validated runtime configuration."""
        request_input = input_items
        request_instructions = instructions
        if self.config.prompt_cache_mode == "explicit":
            if not instructions:
                raise LLMSetupError(
                    "explicit prompt caching requires stable instructions to mark as a breakpoint"
                )
            request_input = self._with_instruction_cache_breakpoint(input_items, instructions)
            request_instructions = None

        request: dict[str, Any] = {
            "model": self.config.model,
            "input": request_input,
            "max_output_tokens": self.config.max_output_tokens,
        }
        if request_instructions:
            request["instructions"] = request_instructions
        if tools:
            request["tools"] = tools
        if self.config.temperature is not None:
            request["temperature"] = self.config.temperature
        reasoning = self._reasoning_options()
        if reasoning:
            request["reasoning"] = reasoning
        if self.config.text_verbosity:
            request["text"] = {"verbosity": self.config.text_verbosity}
        if self.config.prompt_cache_key:
            request["prompt_cache_key"] = self.config.prompt_cache_key
        prompt_cache_options = self._prompt_cache_options()
        if prompt_cache_options:
            request["prompt_cache_options"] = prompt_cache_options
        if self.config.safety_identifier:
            request["safety_identifier"] = self.config.safety_identifier
        if self.config.max_tool_calls is not None:
            request["max_tool_calls"] = self.config.max_tool_calls
        if self.config.parallel_tool_calls is not None:
            request["parallel_tool_calls"] = self.config.parallel_tool_calls
        if include_previous_response and self.config.previous_response_id:
            request["previous_response_id"] = self.config.previous_response_id
        if self.config.store is not None:
            request["store"] = self.config.store
        if self.config.include_encrypted_reasoning:
            request["include"] = ["reasoning.encrypted_content"]
        if background:
            request["background"] = True
            request["store"] = True

        return request

    def _reasoning_options(self) -> dict[str, str]:
        return {
            key: value
            for key, value in (
                ("effort", self.config.reasoning_effort),
                ("mode", self.config.reasoning_mode),
                ("context", self.config.reasoning_context),
            )
            if value
        }

    def _prompt_cache_options(self) -> dict[str, str]:
        return {
            key: value
            for key, value in (
                ("mode", self.config.prompt_cache_mode),
                ("ttl", self.config.prompt_cache_ttl),
            )
            if value
        }

    @staticmethod
    def _with_instruction_cache_breakpoint(
        input_items: str | list[Any],
        instructions: str,
    ) -> list[Any]:
        user_items: list[Any]
        if isinstance(input_items, str):
            user_items = [{"role": "user", "content": input_items}]
        else:
            user_items = list(input_items)
        developer_message = {
            "role": "developer",
            "content": [
                {
                    "type": "input_text",
                    "text": instructions,
                    "prompt_cache_breakpoint": {"mode": "explicit"},
                }
            ],
        }
        return [developer_message, *user_items]

    @classmethod
    def _background_snapshot(
        cls,
        response: object,
        *,
        source: BackgroundSource,
    ) -> BackgroundResponse:
        status = cls._background_status(getattr(response, "status", None))
        output = cls._response_text(response) if status == "completed" else None
        error_object = getattr(response, "error", None)
        error = None
        if error_object is not None:
            error = str(getattr(error_object, "message", None) or error_object)
        return BackgroundResponse(
            id=str(getattr(response, "id", "")),
            status=status,
            model=str(getattr(response, "model", "")),
            output=output,
            error=error,
            source=source,
        )

    @staticmethod
    def _background_status(value: object) -> BackgroundStatus:
        supported = {
            "queued",
            "in_progress",
            "completed",
            "failed",
            "cancelled",
            "incomplete",
        }
        normalized = str(value)
        if normalized in supported:
            return cast("BackgroundStatus", normalized)
        return "failed"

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


def hash_safety_identifier(value: str) -> str:
    """Return a stable, privacy-preserving identifier accepted by the Responses API."""
    normalized = value.strip()
    if not normalized:
        raise ValueError("user identifier is required")
    return sha256(normalized.encode()).hexdigest()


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
        module = import_module("langchain_openai")
    except ImportError:
        return OfflineChatModel(config.active_model)

    chat_openai = cast(Callable[..., object], vars(module)["ChatOpenAI"])
    kwargs: dict[str, Any] = {
        "model": config.active_model,
        "timeout": config.openai_timeout_seconds,
        "max_retries": config.openai_max_retries,
    }
    if config.openai_temperature is not None:
        kwargs["temperature"] = config.openai_temperature
    return chat_openai(**kwargs)


async def create_dspy_lm() -> object:
    """Configure and return a DSPy language model or deterministic offline fallback."""
    config = AgenticConfig.from_env()
    try:
        module = import_module("dspy")
    except ImportError:
        return OfflineChatModel(config.active_model)

    if config.has_openai_key:
        dspy_lm = cast(Callable[..., object], vars(module)["LM"])
        lm = dspy_lm(f"openai/{config.active_model}", api_key=config.openai_api_key)
    else:
        base_lm = cast(type, vars(module)["BaseLM"])
        lm = _build_offline_dspy_lm(base_lm, config.active_model)

    configure = cast(Callable[..., None], vars(module)["configure"])
    configure(lm=lm)
    return lm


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


def _build_offline_dspy_lm(base_lm: type, model: str) -> object:
    class OfflineDSPyLM(base_lm):  # type: ignore[misc]
        """Minimal DSPy BaseLM implementation for credential-free notebooks."""

        def forward(
            self,
            prompt: str | None = None,
            messages: list[dict[str, Any]] | None = None,
            **_: object,
        ) -> object:
            content = _offline_dspy_content(prompt=prompt, messages=messages)
            choice = SimpleNamespace(message=SimpleNamespace(content=content))
            return SimpleNamespace(model=self.model, choices=[choice], usage={})

    return OfflineDSPyLM(f"offline/{model}", cache=False)


def _offline_dspy_content(
    prompt: str | None,
    messages: list[dict[str, Any]] | None,
) -> str:
    request_text = "\n".join(str(message.get("content", "")) for message in messages or [])
    if prompt:
        request_text = f"{request_text}\n{prompt}"

    fields = _dspy_output_fields(request_text)
    if not fields:
        fields = [("answer", "str")]

    sections: list[str] = []
    for name, annotation in fields:
        sections.append(f"[[ ## {name} ## ]]")
        sections.append(_dspy_sample_value(name, annotation, request_text))
        sections.append("")
    sections.append("[[ ## completed ## ]]")
    return "\n".join(sections)


def _tool_caller(value: object) -> ToolCaller:
    """Map provider caller linkage to the strict local caller vocabulary."""
    if value is None or value == "direct":
        return "direct"
    return "programmatic"


def _dspy_output_fields(request_text: str) -> list[tuple[str, str]]:
    marker = "Your output fields are:"
    start = request_text.find(marker)
    if start == -1:
        return []

    end = request_text.find("All interactions will be structured", start)
    block = request_text[start : end if end != -1 else len(request_text)]
    fields: list[tuple[str, str]] = []
    for line in block.splitlines():
        stripped = line.strip()
        if ". `" not in stripped:
            continue
        name_start = stripped.find("`") + 1
        name_end = stripped.find("`", name_start)
        if name_start <= 0 or name_end <= name_start:
            continue
        name = stripped[name_start:name_end]
        annotation = "str"
        if "(" in stripped and "):" in stripped:
            annotation = stripped.split("(", 1)[1].split("):", 1)[0].strip()
        fields.append((name, annotation))
    return fields


def _dspy_sample_value(name: str, annotation: str, request_text: str) -> str:
    lowered = name.lower()
    lowered_request = request_text.lower()

    if "bool" in annotation:
        return "True"
    if "float" in annotation or lowered in {"confidence"}:
        return "0.8"
    if "list" in annotation or lowered.endswith("queries"):
        return '["offline perspective", "implementation tradeoffs", "evaluation criteria"]'
    if lowered == "intent":
        return _offline_intent(lowered_request)
    if lowered == "severity":
        return "high"
    if lowered == "bugs":
        return "SQL query construction is unsafe and should be parameterized."
    if lowered == "security_issues":
        return "Possible SQL injection from interpolated user input."
    if lowered == "suggestions":
        return "Use parameterized queries, secret handling, and tests around authentication."
    if lowered == "reasoning":
        return "Offline DSPy fallback generated a deterministic reasoning trace."
    if lowered == "answer":
        if "float" in annotation:
            return "42.0"
        return "Offline DSPy fallback answer for the requested learning example."
    if lowered == "is_accurate" or lowered == "verified":
        return "True"
    if lowered == "issues":
        return "No offline issues detected."
    return f"Offline {name.replace('_', ' ')}."


def _offline_intent(request_text: str) -> str:
    if any(term in request_text for term in ["cancel", "subscription", "price", "billing"]):
        return "billing"
    if any(term in request_text for term in ["crash", "wrong", "doesn't work", "bug", "export"]):
        return "bug_report"
    if any(term in request_text for term in ["feature", "add", "integration", "dark mode"]):
        return "feature_request"
    return "account_support"


def _env_optional_string(name: str) -> str | None:
    value = os.getenv(name)
    if value is None or not value.strip():
        return None
    return value.strip()


def _env_bool(name: str, default: bool) -> bool:
    value = _env_optional_string(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


if __name__ == "__main__":
    raise SystemExit(main())
