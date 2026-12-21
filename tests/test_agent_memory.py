from types import SimpleNamespace

import ollama

from src.agent import memory as mem


def conversation(n: int, size: int = 700) -> list[dict]:
    """n messages alternating user/assistant, each ~size chars (~200 tokens)."""
    roles = ("user", "assistant")
    return [{"role": roles[i % 2], "content": f"m{i} " + "x" * size, "tools": []} for i in range(n)]


class Recorder:
    def __init__(self, result: str = "SUMMARY") -> None:
        self.calls: list[tuple[str, list]] = []
        self.result = result

    def __call__(self, previous, messages):
        self.calls.append((previous, list(messages)))
        return self.result


def test_estimate_and_budget():
    assert mem.estimate_tokens("x" * 350) == 101
    budget = mem.history_budget(8192, "s" * 3500, [{"a": "b" * 3500}])
    assert 8192 - 1000 - 1000 - mem.TURN_RESERVE_TOKENS - 10 < budget < 8192
    assert mem.history_budget(2048, "s" * 35_000, []) == mem.MIN_HISTORY_TOKENS


def test_short_history_is_untouched():
    msgs = conversation(4)
    summarize = Recorder()
    history, memory = mem.fit_history(msgs, mem.ConversationMemory(), 5000, summarize)
    assert [h["content"] for h in history] == [m["content"] for m in msgs]
    assert "tools" not in history[0]  # UI-only fields are stripped
    assert memory == mem.ConversationMemory() and summarize.calls == []


def test_long_history_is_summarized_keeping_recent_messages():
    msgs = conversation(12)
    summarize = Recorder()
    history, memory = mem.fit_history(msgs, mem.ConversationMemory(), 1200, summarize)
    assert memory == mem.ConversationMemory("SUMMARY", 8)
    assert len(summarize.calls[0][1]) == 8  # the 8 oldest messages were folded
    assert history[0]["role"] == "system" and "SUMMARY" in history[0]["content"]
    assert [h["content"][:3] for h in history[1:]] == ["m8 ", "m9 ", "m10", "m11"]


def test_existing_summary_is_reused_then_extended():
    msgs = conversation(12)
    previous = mem.ConversationMemory("OLD", 8)
    summarize = Recorder("NEW")
    history, memory = mem.fit_history(msgs, previous, 5000, summarize)
    assert memory is previous and summarize.calls == []  # fits: no new summary
    assert "OLD" in history[0]["content"] and len(history) == 5

    msgs += conversation(4)
    history, memory = mem.fit_history(msgs, previous, 1200, summarize)
    assert summarize.calls[0][0] == "OLD"  # previous summary passed for merging
    assert memory == mem.ConversationMemory("NEW", 12)


def test_summarization_failure_falls_back_to_sliding_window():
    def broken(previous, messages):
        raise ollama.ResponseError("boom", 500)

    history, memory = mem.fit_history(conversation(12), mem.ConversationMemory(), 1200, broken)
    assert memory == mem.ConversationMemory("", 8)
    assert len(history) == 4 and history[0]["role"] == "user"


def test_oversized_recent_messages_are_truncated():
    msgs = conversation(2, size=20_000)
    history, _ = mem.fit_history(msgs, mem.ConversationMemory(), 1000, Recorder())
    assert all(h["content"].endswith("[truncated]") for h in history)
    assert mem.messages_tokens(history) <= 1000 + 50


def test_ollama_summarizer_request():
    captured = {}

    def chat(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(message=SimpleNamespace(content=" résumé "))

    summarize = mem.ollama_summarizer(SimpleNamespace(chat=chat), "qwen3.5:4b", 8192, True)
    out = summarize("prev", [{"role": "user", "content": "Analyse MSFT"}])
    assert out == " résumé "
    assert captured["think"] is False and captured["stream"] is False
    assert "tools" not in captured
    assert "prev" in captured["messages"][1]["content"]
    assert "USER: Analyse MSFT" in captured["messages"][1]["content"]
