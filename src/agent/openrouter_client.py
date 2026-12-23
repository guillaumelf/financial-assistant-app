"""OpenRouter (OpenAI-compatible) chat client, exposed through the Ollama ``chat`` interface.

:class:`OpenRouterChatClient.chat` accepts the same arguments as ``ollama.Client.chat``
(``model``, ``messages``, ``tools``, ``stream``, ``options``, ``think``) and yields/returns
``ollama.ChatResponse`` objects, so :class:`~src.agent.ollama_client.AgentRunner` drives
both providers with the same loop. Failures are raised as :class:`ProviderError` with a
``kind`` used to decide whether to fail over to local Ollama.

Secrets: the API key is read from ``OPENROUTER_API_KEY`` (environment, or ``.env`` loaded
by ``app.py``) or from Streamlit secrets; it is never logged.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import ollama
import openai

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "llm_providers.json"
MODELS_URL = "https://openrouter.ai/api/v1/models"
MAX_ROUTED_MODELS = 3

# Error kinds that justify switching to the local fallback model.
FAILOVER_KINDS = frozenset({"credits", "rate_limit", "auth", "unavailable", "timeout"})


class ProviderError(RuntimeError):
    """Cloud provider failure. ``kind``: credits | rate_limit | auth | unavailable | timeout |
    tools_unsupported | bad_request."""

    def __init__(self, kind: str, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.status = status

    @property
    def can_failover(self) -> bool:
        return self.kind in FAILOVER_KINDS

    @property
    def user_message(self) -> str:
        return {
            "credits": "OpenRouter credits or free quota exhausted",
            "rate_limit": "OpenRouter rate limit reached or free models busy",
            "auth": "OpenRouter API key rejected",
            "unavailable": "OpenRouter unavailable",
            "timeout": "OpenRouter timed out",
            "tools_unsupported": "model does not support tool calling",
        }.get(self.kind, "OpenRouter request failed")


# ---------------------------------------------------------------------------
# Configuration & discovery
# ---------------------------------------------------------------------------


def load_provider_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def get_api_key(config: Mapping[str, Any] | None = None) -> str | None:
    """API key from the environment (or ``.env``), else Streamlit secrets."""
    env_name = (config or load_provider_config())["openrouter"].get(
        "api_key_env", "OPENROUTER_API_KEY"
    )
    key = os.environ.get(env_name, "").strip()
    if key:
        return key
    try:
        import streamlit as st

        return str(st.secrets.get(env_name, "")).strip() or None
    except FileNotFoundError, KeyError, AttributeError, RuntimeError:
        return None  # no secrets file / no Streamlit runtime


@dataclass(frozen=True)
class CloudModel:
    id: str
    name: str
    context_length: int
    supports_tools: bool
    free: bool
    supports_images: bool = False

    @property
    def label(self) -> str:
        ctx = f"{self.context_length // 1000}K" if self.context_length else "?"
        return (
            f"{self.id} · {ctx}"
            + (" · free" if self.free else "")
            + (" · 🖼️" if self.supports_images else "")
        )


def _is_free(model: Mapping[str, Any]) -> bool:
    pricing = model.get("pricing") or {}
    return str(model.get("id", "")).endswith(":free") or (
        str(pricing.get("prompt")) == "0" and str(pricing.get("completion")) == "0"
    )


def parse_models(payload: Mapping[str, Any], free_only: bool = True) -> list[CloudModel]:
    """Tool-capable models from the ``/models`` payload, newest first."""
    models = []
    for m in sorted(payload.get("data", []), key=lambda m: -(m.get("created") or 0)):
        tools = "tools" in (m.get("supported_parameters") or [])
        free = _is_free(m)
        if not tools or (free_only and not free):
            continue
        models.append(
            CloudModel(
                id=m["id"],
                name=m.get("name", m["id"]),
                context_length=int(m.get("context_length") or 0),
                supports_tools=tools,
                free=free,
                supports_images="image"
                in ((m.get("architecture") or {}).get("input_modalities") or []),
            )
        )
    return models


def fetch_models(free_only: bool = True, timeout: float = 15.0) -> list[CloudModel]:
    """Public model list (no API key needed)."""
    try:
        response = httpx.get(MODELS_URL, timeout=timeout)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise ProviderError("unavailable", f"Could not list OpenRouter models: {exc}") from exc
    return parse_models(response.json(), free_only)


# ---------------------------------------------------------------------------
# Message conversion (Ollama-style <-> OpenAI-style)
# ---------------------------------------------------------------------------


def _as_dict(message: Any) -> dict[str, Any]:
    if isinstance(message, Mapping):
        return dict(message)
    return message.model_dump(exclude_none=True)


def _call_parts(call: Any) -> tuple[str, Any]:
    fn = call["function"] if isinstance(call, Mapping) else call.function
    name = fn["name"] if isinstance(fn, Mapping) else fn.name
    args = fn.get("arguments") if isinstance(fn, Mapping) else fn.arguments
    return name, args or {}


def to_openai_messages(messages: Sequence[Any]) -> list[dict[str, Any]]:
    """Convert the runner's messages. Ollama tool calls have no ids: ids are generated per
    assistant turn and matched, in order, to the following ``tool`` messages."""
    out: list[dict[str, Any]] = []
    pending: list[str] = []
    for turn, raw in enumerate(messages):
        m = _as_dict(raw)
        role = m.get("role")
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for i, call in enumerate(m["tool_calls"]):
                name, args = _call_parts(call)
                call_id = f"call_{turn}_{i}"
                calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": args if isinstance(args, str) else json.dumps(args),
                        },
                    }
                )
            pending = [c["id"] for c in calls]
            out.append(
                {"role": "assistant", "content": m.get("content") or "", "tool_calls": calls}
            )
        elif role == "tool":
            call_id = pending.pop(0) if pending else f"call_orphan_{turn}"
            out.append({"role": "tool", "tool_call_id": call_id, "content": m.get("content", "")})
        elif m.get("images"):  # OpenAI multimodal content parts (data URLs)
            from src.agent.vision import sniff_mime

            parts: list[dict[str, Any]] = [{"type": "text", "text": m.get("content") or ""}]
            for img in m["images"]:
                b64 = img if isinstance(img, str) else getattr(img, "value", str(img))
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{sniff_mime(b64)};base64,{b64}"},
                    }
                )
            out.append({"role": role, "content": parts})
        else:
            out.append({"role": role, "content": m.get("content") or ""})
    return out


def _parse_arguments(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        logger.info("Unparseable tool arguments: %.200s", raw)
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _response(content: str = "", calls: list | None = None, model: str = "", done=False):
    tool_calls = [
        ollama.Message.ToolCall(
            function=ollama.Message.ToolCall.Function(name=name, arguments=args)
        )
        for name, args in calls or []
    ]
    return ollama.ChatResponse(
        model=model,
        done=done,
        message=ollama.Message(role="assistant", content=content, tool_calls=tool_calls or None),
    )


def classify_error(exc: Exception) -> ProviderError:
    if isinstance(exc, openai.APITimeoutError):
        return ProviderError("timeout", str(exc))
    if isinstance(exc, openai.APIConnectionError):
        return ProviderError("unavailable", str(exc))
    if isinstance(exc, openai.APIStatusError):
        status, text = exc.status_code, str(exc)
        lowered = text.lower()
        body = exc.body if isinstance(exc.body, dict) else {}
        metadata = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
        upstream = "provider returned error" in lowered or bool(metadata.get("provider_name"))
        previous = [
            e.get("code") for e in metadata.get("previous_errors") or [] if isinstance(e, dict)
        ]
        if upstream and status not in (401, 402, 403):
            # The model host failed (overloaded / degraded), not our request: after OpenRouter's
            # own fallbacks the last status may be a misleading 400.
            kind = "rate_limit" if status == 429 or 429 in previous else "unavailable"
            return ProviderError(kind, text, status)
        if status == 402:
            kind = "credits"
        elif status == 429:
            kind = "rate_limit"
        elif status in (401, 403):
            kind = "auth"
        elif status == 404 and "tool" in lowered:
            kind = "tools_unsupported"
        elif status >= 500 or status == 404:
            kind = "unavailable"
        else:
            kind = "bad_request"
        return ProviderError(kind, text, status)
    return ProviderError("unavailable", str(exc))


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class OpenRouterChatClient:
    """``ollama.Client.chat``-compatible wrapper around the OpenRouter chat API."""

    def __init__(
        self,
        api_key: str,
        config: Mapping[str, Any] | None = None,
        sdk_client: Any | None = None,
        fallback_models: Sequence[str] | None = None,
    ) -> None:
        cfg = (config or load_provider_config())["openrouter"]
        self.fallback_models: list[str] = list(
            cfg.get("fallback_models", []) if fallback_models is None else fallback_models
        )
        self.reasoning_effort: str | None = cfg.get("reasoning_effort")
        self._client = sdk_client or openai.OpenAI(
            api_key=api_key,
            base_url=cfg["base_url"],
            timeout=float(cfg.get("timeout_s", 120)),
            max_retries=1,
            default_headers={"X-Title": cfg.get("app_title", "Investment Decision Support")},
        )

    def _request(self, model: str, messages, tools, stream: bool, options) -> dict[str, Any]:
        options = dict(options or {})
        extra: dict[str, Any] = {}
        fallbacks = [m for m in self.fallback_models if m != model]
        if fallbacks:
            # OpenRouter-side model fallback (the API accepts at most 3 models).
            extra["models"] = [model, *fallbacks][:MAX_ROUTED_MODELS]
        if self.reasoning_effort:
            extra["reasoning"] = {"effort": self.reasoning_effort, "exclude": True}
        request: dict[str, Any] = {
            "model": model,
            "messages": to_openai_messages(messages),
            "stream": stream,
            "extra_body": extra,
        }
        if tools:
            request["tools"] = list(tools)
        if "temperature" in options:
            request["temperature"] = options["temperature"]
        if "num_predict" in options:
            request["max_tokens"] = options["num_predict"]
        return request

    def chat(
        self,
        model: str = "",
        messages: Sequence[Any] | None = None,
        *,
        tools: Sequence[Mapping[str, Any]] | None = None,
        stream: bool = False,
        options: Mapping[str, Any] | None = None,
        think: Any = None,
        **_: Any,
    ) -> Any:
        request = self._request(model, messages or [], tools, stream, options)
        if stream:
            return self._stream(request)
        try:
            completion = self._client.chat.completions.create(**request)
        except openai.OpenAIError as exc:
            raise classify_error(exc) from exc
        message = completion.choices[0].message
        calls = [
            (c.function.name, _parse_arguments(c.function.arguments))
            for c in message.tool_calls or []
        ]
        return _response(message.content or "", calls, completion.model or model, done=True)

    def _stream(self, request: dict[str, Any]) -> Iterator[ollama.ChatResponse]:
        try:
            chunks = self._client.chat.completions.create(**request)
            served_by = request["model"]
            partial: dict[int, dict[str, str]] = {}
            for chunk in chunks:
                served_by = chunk.model or served_by
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    yield _response(delta.content, model=served_by)
                for tc in delta.tool_calls or []:
                    slot = partial.setdefault(tc.index, {"name": "", "arguments": ""})
                    if tc.function and tc.function.name:
                        slot["name"] = tc.function.name
                    if tc.function and tc.function.arguments:
                        slot["arguments"] += tc.function.arguments
        except openai.OpenAIError as exc:
            raise classify_error(exc) from exc
        calls = [
            (slot["name"], _parse_arguments(slot["arguments"]))
            for _, slot in sorted(partial.items())
            if slot["name"]
        ]
        yield _response("", calls, served_by, done=True)
