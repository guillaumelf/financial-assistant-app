"""Ollama model discovery and the streaming tool-calling agent loop.

The loop yields UI-agnostic events (:class:`TextDelta`, :class:`ToolCallStarted`, ...) so
the Streamlit sidebar can render them incrementally and tests can drive it with a fake
client. If the model rejects the ``tools`` parameter, the runner switches to
context-injection mode (app data in the system prompt) and emits :class:`ModeFallback`.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
import ollama

from src.agent.openrouter_client import ProviderError

logger = logging.getLogger(__name__)

DEFAULT_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_NUM_CTX = 8192
DEFAULT_MAX_TOOL_ROUNDS = 5
DEFAULT_TEMPERATURE = 0.2
PREFERRED_MODELS = ("qwen3.5:4b", "phi4-mini", "qwen3", "qwen2.5", "llama3.1", "llama3.2")
_CONNECTION_ERRORS = (ConnectionError, httpx.HTTPError)


class OllamaUnavailableError(RuntimeError):
    """The Ollama server cannot be reached."""


@dataclass(frozen=True)
class ModelInfo:
    name: str
    size_gb: float
    parameter_size: str = ""
    capabilities: tuple[str, ...] = ()

    @property
    def supports_tools(self) -> bool:
        # Unknown capabilities (old servers): try tools and rely on the runtime fallback.
        return not self.capabilities or "tools" in self.capabilities

    @property
    def supports_thinking(self) -> bool:
        return "thinking" in self.capabilities

    @property
    def label(self) -> str:
        size = self.parameter_size or f"{self.size_gb:.1f} GB"
        return f"{self.name} · {size}" + ("" if self.supports_tools else " · no tools")


def make_client(host: str = DEFAULT_HOST) -> ollama.Client:
    return ollama.Client(host=host, timeout=httpx.Timeout(300.0, connect=3.0))


def list_models(client: ollama.Client) -> list[ModelInfo]:
    """Installed models with their capabilities (``/api/tags`` + ``/api/show``)."""
    try:
        listed = client.list()
    except _CONNECTION_ERRORS as exc:
        raise OllamaUnavailableError(f"Ollama is not reachable: {exc}") from exc
    models = []
    for m in listed.models:
        name = m.model or ""
        if not name or "embed" in name:
            continue
        try:
            caps = tuple(client.show(name).capabilities or ())
        except (ollama.ResponseError, *_CONNECTION_ERRORS) as exc:
            logger.info("Could not read capabilities of %s: %s", name, exc)
            caps = ()
        if caps and "completion" not in caps:
            continue  # embedding-only models
        details = m.details
        models.append(
            ModelInfo(
                name=name,
                size_gb=(m.size or 0) / 1e9,
                parameter_size=(details.parameter_size or "") if details else "",
                capabilities=caps,
            )
        )
    return models


def default_model_index(models: Sequence[ModelInfo]) -> int:
    """Index of the preferred model: known good tool callers first, else first tool model."""
    for preferred in PREFERRED_MODELS:
        for i, m in enumerate(models):
            if m.name.startswith(preferred) and m.supports_tools:
                return i
    return next((i for i, m in enumerate(models) if m.supports_tools), 0)


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolCallStarted:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolCallFinished:
    name: str
    ok: bool
    preview: str


@dataclass(frozen=True)
class ModeFallback:
    reason: str


@dataclass(frozen=True)
class AgentError:
    message: str


@dataclass(frozen=True)
class ProviderSwitched:
    reason: str
    target: str


AgentEvent = (
    TextDelta | ToolCallStarted | ToolCallFinished | ModeFallback | ProviderSwitched | AgentError
)


class ChatClient(Protocol):
    def chat(self, *args: Any, **kwargs: Any) -> Any: ...


def is_tools_unsupported(exc: Exception) -> bool:
    if isinstance(exc, ProviderError):
        return exc.kind == "tools_unsupported"
    text = str(exc).lower()
    return "does not support tools" in text or ("tool" in text and "not support" in text)


def _is_error_result(text: str) -> bool:
    return text.startswith('{"error"')


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FallbackTarget:
    """Local model used when the cloud provider fails (credits, quota, key, network)."""

    client: ChatClient
    model: str
    label: str
    use_tools: bool = True
    supports_thinking: bool = False
    num_ctx: int = DEFAULT_NUM_CTX


@dataclass
class AgentRunner:
    client: ChatClient
    model: str
    tool_prompt: str
    context_prompt_factory: Callable[[], str]
    tools: list[dict[str, Any]] = field(default_factory=list)
    execute: Callable[[str, dict[str, Any]], str] = lambda name, args: "{}"
    use_tools: bool = True
    supports_thinking: bool = False
    num_ctx: int = DEFAULT_NUM_CTX
    max_tool_rounds: int = DEFAULT_MAX_TOOL_ROUNDS
    temperature: float = DEFAULT_TEMPERATURE
    label: str = ""
    fallback: FallbackTarget | None = None
    served_by: str = field(default="", init=False)
    switched: bool = field(default=False, init=False)

    def _activate_fallback(self) -> None:
        fb = self.fallback
        assert fb is not None
        self.client, self.model, self.label = fb.client, fb.model, fb.label
        self.use_tools, self.supports_thinking, self.num_ctx = (
            fb.use_tools,
            fb.supports_thinking,
            fb.num_ctx,
        )
        self.switched = True

    def _chat_kwargs(self, tools: list[dict[str, Any]] | None) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "stream": True,
            "options": {"num_ctx": self.num_ctx, "temperature": self.temperature},
        }
        if tools:
            kwargs["tools"] = tools
        if self.supports_thinking:
            kwargs["think"] = False  # keep answers fast on small local hardware
        return kwargs

    def _stream(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> Iterator[AgentEvent]:
        """Stream one model turn; the generator's return value is ``(content, tool_calls)``."""
        content, calls = "", []
        for chunk in self.client.chat(messages=messages, **self._chat_kwargs(tools)):
            self.served_by = getattr(chunk, "model", "") or self.model
            message = chunk.message
            if message.content:
                content += message.content
                yield TextDelta(message.content)
            if message.tool_calls:
                calls.extend(message.tool_calls)
        return content, calls

    def run(self, history: list[dict[str, str]]) -> Iterator[AgentEvent]:
        """Answer the last user message of ``history`` (list of role/content dicts)."""
        try:
            yield from self._run(history)
        except ollama.ResponseError as exc:
            yield AgentError(f"Ollama error: {exc.error}")
        except _CONNECTION_ERRORS as exc:
            yield AgentError(f"Lost connection to Ollama: {exc}")
        except ProviderError as exc:
            yield AgentError(f"{exc.user_message}: {str(exc)[:200]}")

    def _run(self, history: list[dict[str, str]]) -> Iterator[AgentEvent]:
        tool_mode = self.use_tools and bool(self.tools)
        system = self.tool_prompt if tool_mode else self.context_prompt_factory()
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}, *history]
        seen: dict[str, str] = {}

        for round_ in range(self.max_tool_rounds + 1):
            # Last round: no tools, so the model must write its answer.
            tools = self.tools if tool_mode and round_ < self.max_tool_rounds else None
            try:
                content, calls = yield from self._stream(messages, tools)
            except (ollama.ResponseError, ProviderError) as exc:
                if tools and is_tools_unsupported(exc):
                    yield ModeFallback(f"{self.model} does not support tool calling")
                    tool_mode = False
                    messages[0] = {"role": "system", "content": self.context_prompt_factory()}
                    content, calls = yield from self._stream(messages, None)
                elif (
                    isinstance(exc, ProviderError)
                    and exc.can_failover
                    and self.fallback is not None
                    and not self.switched
                ):
                    yield ProviderSwitched(exc.user_message, self.fallback.label)
                    self._activate_fallback()
                    tool_mode = self.use_tools and bool(self.tools)
                    if not tool_mode:
                        messages[0] = {"role": "system", "content": self.context_prompt_factory()}
                    tools = self.tools if tool_mode and round_ < self.max_tool_rounds else None
                    content, calls = yield from self._stream(messages, tools)
                else:
                    raise

            messages.append({"role": "assistant", "content": content, "tool_calls": calls})
            if not calls:
                return
            for call in calls:
                name = call.function.name
                args = dict(call.function.arguments or {})
                yield ToolCallStarted(name, args)
                key = f"{name}:{json.dumps(args, sort_keys=True, default=str)}"
                if key in seen:
                    result = seen[key] + "\n(Note: identical call already made; answer now.)"
                else:
                    result = seen[key] = self.execute(name, args)
                ok = not _is_error_result(result)
                yield ToolCallFinished(name, ok, result[:300])
                messages.append({"role": "tool", "content": result, "tool_name": name})
