from types import SimpleNamespace

import ollama
import pytest

from src.agent.ollama_client import (
    AgentError,
    AgentRunner,
    ModeFallback,
    ModelInfo,
    OllamaUnavailableError,
    TextDelta,
    ToolCallFinished,
    ToolCallStarted,
    default_model_index,
    list_models,
)

TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {}}}]


def chunk(content: str = "", calls: list | None = None) -> ollama.ChatResponse:
    return ollama.ChatResponse(
        model="m", message=ollama.Message(role="assistant", content=content, tool_calls=calls)
    )


def call(name: str, **args) -> ollama.Message.ToolCall:
    return ollama.Message.ToolCall(
        function=ollama.Message.ToolCall.Function(name=name, arguments=args)
    )


class FakeClient:
    """Replays scripted turns; each turn is a list of chunks or an exception."""

    def __init__(self, turns: list) -> None:
        self.turns = list(turns)
        self.requests: list[dict] = []

    def chat(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return iter(turn)


def make_runner(client: FakeClient, **overrides) -> tuple[AgentRunner, list]:
    executed: list = []

    def execute(name: str, args: dict) -> str:
        executed.append((name, args))
        return '{"value": 42}'

    params = {
        "client": client,
        "model": "m",
        "tool_prompt": "TOOL PROMPT",
        "context_prompt_factory": lambda: "CONTEXT PROMPT",
        "tools": TOOLS,
        "execute": execute,
    } | overrides
    return AgentRunner(**params), executed


USER = [{"role": "user", "content": "hi"}]


def test_plain_answer_streams_text():
    client = FakeClient([[chunk("Hel"), chunk("lo")]])
    runner, executed = make_runner(client)
    events = list(runner.run(USER))
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Hel", "lo"]
    assert executed == []
    req = client.requests[0]
    assert req["tools"] == TOOLS and req["stream"] is True
    assert req["messages"][0] == {"role": "system", "content": "TOOL PROMPT"}
    assert req["options"]["num_ctx"] == 8192
    assert "think" not in req


def test_tool_round_then_answer():
    client = FakeClient([[chunk(calls=[call("lookup", ticker="ASML.AS")])], [chunk("Done")]])
    runner, executed = make_runner(client)
    events = list(runner.run(USER))
    assert executed == [("lookup", {"ticker": "ASML.AS"})]
    assert isinstance(events[0], ToolCallStarted) and events[0].arguments == {"ticker": "ASML.AS"}
    assert isinstance(events[1], ToolCallFinished) and events[1].ok
    second = client.requests[1]["messages"]
    assert second[-1] == {"role": "tool", "content": '{"value": 42}', "tool_name": "lookup"}
    assert second[-2]["role"] == "assistant" and second[-2]["tool_calls"]


def test_duplicate_calls_are_not_reexecuted():
    same = [chunk(calls=[call("lookup", t="A")])]
    client = FakeClient([same, same, [chunk("ok")]])
    runner, executed = make_runner(client)
    list(runner.run(USER))
    assert len(executed) == 1
    assert "already made" in client.requests[2]["messages"][-1]["content"]


def test_last_round_disables_tools():
    looping = [chunk(calls=[call("lookup", n=1)])]
    client = FakeClient([looping, [chunk(calls=[call("lookup", n=2)])], [chunk("final")]])
    runner, _ = make_runner(client, max_tool_rounds=2)
    events = list(runner.run(USER))
    assert "tools" in client.requests[1] and "tools" not in client.requests[2]
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["final"]


def test_fallback_to_context_mode_when_tools_unsupported():
    error = ollama.ResponseError("registry.ollama.ai/library/x does not support tools", 400)
    client = FakeClient([error, [chunk("from context")]])
    runner, executed = make_runner(client)
    events = list(runner.run(USER))
    assert isinstance(events[0], ModeFallback)
    retry = client.requests[1]
    assert "tools" not in retry
    assert retry["messages"][0] == {"role": "system", "content": "CONTEXT PROMPT"}
    assert executed == []


def test_context_mode_when_model_has_no_tools():
    client = FakeClient([[chunk("x")]])
    runner, _ = make_runner(client, use_tools=False)
    list(runner.run(USER))
    assert "tools" not in client.requests[0]
    assert client.requests[0]["messages"][0]["content"] == "CONTEXT PROMPT"


def test_other_errors_become_agent_error_events():
    client = FakeClient([ollama.ResponseError("model not found", 404)])
    runner, _ = make_runner(client)
    events = list(runner.run(USER))
    assert len(events) == 1 and isinstance(events[0], AgentError)
    client = FakeClient([ConnectionError("refused")])
    runner, _ = make_runner(client)
    assert isinstance(next(iter(runner.run(USER))), AgentError)


def test_thinking_disabled_only_for_thinking_models():
    client = FakeClient([[chunk("x")]])
    runner, _ = make_runner(client, supports_thinking=True)
    list(runner.run(USER))
    assert client.requests[0]["think"] is False


def test_default_model_index_prefers_known_tool_callers():
    models = [
        ModelInfo("mistral:7b", 4.1, capabilities=("completion",)),
        ModelInfo("llama3.2:latest", 2.0, capabilities=("completion", "tools")),
        ModelInfo("qwen3.5:4b", 3.4, capabilities=("completion", "tools", "thinking")),
    ]
    assert default_model_index(models) == 2
    assert default_model_index(models[:2]) == 1
    assert default_model_index(models[:1]) == 0
    assert not models[0].supports_tools and "no tools" in models[0].label
    assert ModelInfo("old", 1.0).supports_tools  # unknown capabilities -> try tools


def test_list_models_filters_embeddings_and_reads_capabilities():
    entry = lambda name: SimpleNamespace(  # noqa: E731
        model=name, size=3_400_000_000, details=SimpleNamespace(parameter_size="4.2B")
    )
    caps = {"qwen3.5:4b": ["completion", "tools"], "nomic-embed-text": ["embedding"]}
    client = SimpleNamespace(
        list=lambda: SimpleNamespace(models=[entry("qwen3.5:4b"), entry("nomic-embed-text")]),
        show=lambda name: SimpleNamespace(capabilities=caps[name]),
    )
    models = list_models(client)
    assert [m.name for m in models] == ["qwen3.5:4b"]
    assert models[0].parameter_size == "4.2B" and models[0].supports_tools


def test_list_models_unreachable():
    def refuse():
        raise ConnectionError("Failed to connect to Ollama")

    with pytest.raises(OllamaUnavailableError):
        list_models(SimpleNamespace(list=refuse))
