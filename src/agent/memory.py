"""Conversation memory: keep the chat history within the model's context window.

Ollama silently drops the *oldest* tokens when a prompt exceeds ``num_ctx`` — including the
system prompt. To avoid that, the history sent to the model is budgeted:

    budget = num_ctx - system prompt - tool schemas - reserve for this turn

When the stored history exceeds the budget, the oldest messages (all but the most recent
ones) are folded into a running summary by the model itself, and only the summary + the
recent messages are sent. If summarization fails, the oldest messages are simply dropped.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
import ollama

from src.agent.openrouter_client import ProviderError

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 3.5  # conservative for English/French text and JSON
TURN_RESERVE_TOKENS = 3000  # tool results + answer generated during the current turn
MIN_HISTORY_TOKENS = 800
KEEP_RECENT_MESSAGES = 4  # never summarized: the last two exchanges (incl. the new question)
MAX_MESSAGE_TOKENS_FALLBACK = 1500  # hard cap per message if even recent ones overflow
SUMMARY_MAX_TOKENS = 400

SUMMARY_PROMPT = """You maintain the memory of a conversation between a user and a \
financial research assistant. Merge the previous summary and the new messages into one \
updated summary of at most 200 words, in the user's language. Keep: tickers and companies \
discussed, key figures quoted, conclusions and verdicts, user preferences (horizon, risk, \
watchlist changes), open questions, and source URLs that were cited. Drop greetings and \
repetition. Output only the summary."""

SummarizeFn = Callable[[str, Sequence[dict[str, str]]], str]


def estimate_tokens(value: Any) -> int:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return int(len(text) / CHARS_PER_TOKEN) + 1


def messages_tokens(messages: Sequence[dict[str, str]]) -> int:
    return sum(estimate_tokens(m.get("content", "")) + 4 for m in messages)


def history_budget(num_ctx: int, system_prompt: str, tools: Sequence[dict[str, Any]]) -> int:
    used = estimate_tokens(system_prompt) + (estimate_tokens(list(tools)) if tools else 0)
    return max(MIN_HISTORY_TOKENS, num_ctx - used - TURN_RESERVE_TOKENS)


@dataclass(frozen=True)
class ConversationMemory:
    """Running summary of ``messages[:summarized_upto]``."""

    summary: str = ""
    summarized_upto: int = 0


def summary_message(summary: str) -> dict[str, str]:
    return {
        "role": "system",
        "content": f"Summary of the earlier conversation (older messages were condensed):\n"
        f"{summary}",
    }


def _text_content(message: dict[str, Any]) -> str:
    """Message text; attached images become a placeholder (they are sent only once, on
    their own turn: see :func:`src.agent.vision.attach_images`)."""
    names = [a.name for a in message.get("attachments") or []]
    if not names:
        return message["content"]
    from src.agent.vision import placeholder

    return f"{message['content']}\n{placeholder(names)}".strip()


def build_history(
    messages: Sequence[dict[str, Any]], memory: ConversationMemory
) -> list[dict[str, str]]:
    history = [{"role": m["role"], "content": _text_content(m)} for m in messages]
    recent = history[memory.summarized_upto :]
    return [summary_message(memory.summary), *recent] if memory.summary else recent


def _truncate_message(message: dict[str, str], max_tokens: int) -> dict[str, str]:
    max_chars = int(max_tokens * CHARS_PER_TOKEN)
    content = message["content"]
    if len(content) <= max_chars:
        return message
    return {**message, "content": content[:max_chars] + "\n… [truncated]"}


def fit_history(
    messages: Sequence[dict[str, Any]],
    memory: ConversationMemory,
    budget: int,
    summarize: SummarizeFn | None,
    keep_recent: int = KEEP_RECENT_MESSAGES,
) -> tuple[list[dict[str, str]], ConversationMemory]:
    """History that fits ``budget`` tokens, compacting older messages when needed.

    Returns the history to send and the (possibly updated) memory to store.
    """
    history = build_history(messages, memory)
    if messages_tokens(history) <= budget:
        return history, memory

    cut = max(memory.summarized_upto, len(messages) - keep_recent)
    if cut > memory.summarized_upto:
        to_fold = [
            {"role": m["role"], "content": _text_content(m)}
            for m in messages[memory.summarized_upto : cut]
        ]
        summary = ""
        if summarize is not None:
            try:
                summary = summarize(memory.summary, to_fold).strip()
            except (ollama.ResponseError, ProviderError, ConnectionError, httpx.HTTPError) as exc:
                logger.warning("History summarization failed, dropping old messages: %s", exc)
        if not summary:  # fallback: sliding window, keep the previous summary if any
            summary = memory.summary
        memory = ConversationMemory(summary=summary, summarized_upto=cut)
        history = build_history(messages, memory)

    if messages_tokens(history) > budget:  # recent messages alone are too long
        per_message = max(200, min(MAX_MESSAGE_TOKENS_FALLBACK, budget // max(len(history), 1)))
        history = [_truncate_message(m, per_message) for m in history]
    return history, memory


def ollama_summarizer(
    client: Any, model: str, num_ctx: int, supports_thinking: bool = False
) -> SummarizeFn:
    """Summarize with the chat model itself (non-streaming, no tools)."""

    def summarize(previous: str, messages: Sequence[dict[str, str]]) -> str:
        transcript = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        max_chars = int(max(num_ctx - SUMMARY_MAX_TOKENS - 600, 500) * CHARS_PER_TOKEN)
        if len(transcript) > max_chars:
            transcript = transcript[:max_chars] + "\n… [truncated]"
        user = f"Previous summary:\n{previous or '(none)'}\n\nNew messages:\n{transcript}"
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": SUMMARY_PROMPT},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"num_ctx": num_ctx, "temperature": 0.1, "num_predict": SUMMARY_MAX_TOKENS},
        }
        if supports_thinking:
            kwargs["think"] = False
        return client.chat(**kwargs).message.content or ""

    return summarize
