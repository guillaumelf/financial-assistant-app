import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from src.agent import openrouter_client as orc
from src.agent.ollama_client import (
    AgentError,
    AgentRunner,
    FallbackTarget,
    ModeFallback,
    ProviderSwitched,
    TextDelta,
)

CONFIG = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "default_model": "main:free",
        "fallback_models": ["backup:free", "main:free", "b2:free", "b3:free"],
        "reasoning_effort": "low",
    }
}


def status_error(code: int, message: str = "error", body=None) -> openai.APIStatusError:
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx.Response(code, request=request)
    return openai.APIStatusError(message, response=response, body=body)


# --- discovery & config ------------------------------------------------------


def test_parse_models_keeps_free_tool_models_newest_first():
    payload = {
        "data": [
            {
                "id": "old:free",
                "created": 1,
                "context_length": 8000,
                "supported_parameters": ["tools"],
            },
            {
                "id": "new:free",
                "created": 9,
                "context_length": 1_000_000,
                "supported_parameters": ["tools"],
            },
            {"id": "notools:free", "created": 5, "supported_parameters": ["temperature"]},
            {
                "id": "paid",
                "created": 7,
                "pricing": {"prompt": "0.000001", "completion": "0.000002"},
                "supported_parameters": ["tools"],
            },
            {
                "id": "zero-priced",
                "created": 3,
                "pricing": {"prompt": "0", "completion": "0"},
                "supported_parameters": ["tools"],
            },
        ]
    }
    assert [m.id for m in orc.parse_models(payload)] == ["new:free", "zero-priced", "old:free"]
    assert [m.id for m in orc.parse_models(payload, free_only=False)][:2] == ["new:free", "paid"]
    assert orc.parse_models(payload)[0].label == "new:free · 1000K · free"


def test_project_config_default_model():
    cfg = orc.load_provider_config()
    assert cfg["openrouter"]["default_model"].endswith(":free")
    assert cfg["default_provider"] == "auto"


def test_get_api_key_from_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "  sk-test  ")
    assert orc.get_api_key(CONFIG) == "sk-test"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert orc.get_api_key(CONFIG) is None  # no secrets file either


# --- message conversion -------------------------------------------------------


def test_to_openai_messages_pairs_tool_ids_in_order():
    import ollama

    call = lambda n, **a: ollama.Message.ToolCall(  # noqa: E731
        function=ollama.Message.ToolCall.Function(name=n, arguments=a)
    )
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [call("a", x=1), call("b")]},
        {"role": "tool", "content": "ra", "tool_name": "a"},
        {"role": "tool", "content": "rb", "tool_name": "b"},
    ]
    out = orc.to_openai_messages(msgs)
    calls = out[2]["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["a", "b"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"x": 1}
    assert out[3] == {"role": "tool", "tool_call_id": calls[0]["id"], "content": "ra"}
    assert out[4]["tool_call_id"] == calls[1]["id"]
    assert out[0] == {"role": "system", "content": "sys"}


# --- error classification ------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "message", "kind", "failover"),
    [
        (402, "Insufficient credits", "credits", True),
        (429, "Rate limit exceeded: free-models-per-day", "rate_limit", True),
        (401, "No auth credentials found", "auth", True),
        (503, "Provider down", "unavailable", True),
        (404, "No endpoints found that support tool use", "tools_unsupported", False),
        (400, "Bad request", "bad_request", False),
    ],
)
def test_classify_status_errors(code, message, kind, failover):
    err = orc.classify_error(status_error(code, message))
    assert err.kind == kind and err.can_failover is failover and err.status == code


def test_upstream_provider_errors_trigger_failover():
    # Real case: primary rate-limited upstream, fallback model degraded -> final 400.
    body = {
        "message": "Provider returned error",
        "code": 400,
        "metadata": {
            "provider_name": "Nvidia",
            "raw": "DEGRADED function cannot be invoked",
            "previous_errors": [{"code": 429, "message": "Provider returned error"}],
        },
    }
    err = orc.classify_error(status_error(400, "Error code: 400 - Provider returned error", body))
    assert err.kind == "rate_limit" and err.can_failover
    body = {"message": "Provider returned error", "metadata": {"provider_name": "Nvidia"}}
    assert (
        orc.classify_error(status_error(400, "Provider returned error", body)).kind == "unavailable"
    )
    assert orc.classify_error(status_error(402, "Provider returned error", body)).kind == "credits"


def test_classify_connection_error():
    request = httpx.Request("POST", "https://openrouter.ai")
    assert orc.classify_error(openai.APIConnectionError(request=request)).kind == "unavailable"


# --- client --------------------------------------------------------------------


def chunk(content=None, tool_calls=None, model="main:free"):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(model=model, choices=[SimpleNamespace(delta=delta)])


def tc(index, name=None, args=None):
    return SimpleNamespace(
        index=index, id=None, function=SimpleNamespace(name=name, arguments=args)
    )


class FakeSdk:
    def __init__(self, result):
        self.result = result
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_stream_yields_text_and_assembles_tool_calls():
    stream = [
        chunk("Hel"),
        chunk("lo"),
        chunk(tool_calls=[tc(0, "get_ticker_news", '{"tick')]),
        chunk(
            tool_calls=[tc(0, None, 'er": "MSFT"}'), tc(1, "get_macro_regime", "{}")],
            model="backup:free",
        ),
        SimpleNamespace(model="backup:free", choices=[]),  # usage-only chunk
    ]
    sdk = FakeSdk(iter(stream))
    client = orc.OpenRouterChatClient("k", CONFIG, sdk_client=sdk)
    out = list(
        client.chat(
            model="main:free",
            messages=[{"role": "user", "content": "q"}],
            tools=[{"type": "function", "function": {"name": "x"}}],
            stream=True,
            options={"num_ctx": 8192, "temperature": 0.2},
            think=False,
        )
    )
    assert [o.message.content for o in out[:2]] == ["Hel", "lo"]
    final = out[-1]
    assert final.model == "backup:free"  # OpenRouter-side fallback is reported
    assert [(c.function.name, c.function.arguments) for c in final.message.tool_calls] == [
        ("get_ticker_news", {"ticker": "MSFT"}),
        ("get_macro_regime", {}),
    ]
    req = sdk.requests[0]
    assert req["extra_body"]["models"] == ["main:free", "backup:free", "b2:free"]  # max 3
    assert req["extra_body"]["reasoning"] == {"effort": "low", "exclude": True}
    assert req["temperature"] == 0.2 and "num_ctx" not in req and req["tools"]


def test_non_stream_and_error_mapping():
    message = SimpleNamespace(content="résumé", tool_calls=None)
    completion = SimpleNamespace(model="main:free", choices=[SimpleNamespace(message=message)])
    client = orc.OpenRouterChatClient("k", CONFIG, sdk_client=FakeSdk(completion))
    resp = client.chat(model="main:free", messages=[], options={"num_predict": 400})
    assert resp.message.content == "résumé"

    failing = orc.OpenRouterChatClient("k", CONFIG, sdk_client=FakeSdk(status_error(402)))
    with pytest.raises(orc.ProviderError) as info:
        list(failing.chat(model="m", messages=[], stream=True))
    assert info.value.kind == "credits"


# --- runner failover -------------------------------------------------------------


class ScriptedClient:
    def __init__(self, turns):
        self.turns = list(turns)
        self.requests: list[dict] = []

    def chat(self, **kwargs):
        self.requests.append(kwargs)
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return iter(turn)


def text_chunk(text, model="local"):
    import ollama

    return ollama.ChatResponse(model=model, message=ollama.Message(role="assistant", content=text))


def runner_with(cloud, local=None, local_tools=True):
    fallback = (
        FallbackTarget(
            local, "qwen3.5:4b", "💻 Ollama · qwen3.5:4b", use_tools=local_tools, num_ctx=4096
        )
        if local
        else None
    )
    return AgentRunner(
        client=cloud,
        model="main:free",
        tool_prompt="TOOLS",
        context_prompt_factory=lambda: "CONTEXT",
        tools=[{"type": "function", "function": {"name": "t"}}],
        label="☁️ OpenRouter · main:free",
        fallback=fallback,
    )


def test_failover_to_local_on_exhausted_credits():
    cloud = ScriptedClient([orc.ProviderError("credits", "402")])
    local = ScriptedClient([[text_chunk("local answer")]])
    runner = runner_with(cloud, local)
    events = list(runner.run([{"role": "user", "content": "q"}]))
    assert isinstance(events[0], ProviderSwitched) and "credits" in events[0].reason
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["local answer"]
    assert runner.switched and runner.label.startswith("💻") and runner.served_by == "local"
    assert local.requests[0]["model"] == "qwen3.5:4b"
    assert local.requests[0]["options"]["num_ctx"] == 4096


def test_failover_to_tool_less_local_model_uses_context_prompt():
    cloud = ScriptedClient([orc.ProviderError("rate_limit", "429")])
    local = ScriptedClient([[text_chunk("ctx answer")]])
    list(runner_with(cloud, local, local_tools=False).run([{"role": "user", "content": "q"}]))
    req = local.requests[0]
    assert "tools" not in req and req["messages"][0]["content"] == "CONTEXT"


def test_no_fallback_or_non_failover_errors_surface_as_agent_error():
    cloud = ScriptedClient([orc.ProviderError("credits", "402")])
    events = list(runner_with(cloud).run([{"role": "user", "content": "q"}]))
    assert len(events) == 1 and isinstance(events[0], AgentError)

    cloud = ScriptedClient([orc.ProviderError("bad_request", "400")])
    local = ScriptedClient([])
    events = list(runner_with(cloud, local).run([{"role": "user", "content": "q"}]))
    assert isinstance(events[0], AgentError) and local.requests == []


def test_cloud_model_without_tools_falls_back_to_context_mode():
    cloud = ScriptedClient(
        [orc.ProviderError("tools_unsupported", "404"), [text_chunk("ok", "main:free")]]
    )
    events = list(runner_with(cloud).run([{"role": "user", "content": "q"}]))
    assert isinstance(events[0], ModeFallback)
    assert cloud.requests[1]["messages"][0]["content"] == "CONTEXT"
