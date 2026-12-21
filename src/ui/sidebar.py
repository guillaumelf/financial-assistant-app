"""Sidebar: universe selector, personal watchlist editor, cache control and Ollama agent.

The agent panel is rendered *after* the tabs (see ``app.py``) so that it reads the freshly
computed screener tables and a long agent turn never delays the main views.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.agent import mcp_client
from src.agent.memory import ConversationMemory, fit_history, history_budget, ollama_summarizer
from src.agent.ollama_client import (
    DEFAULT_HOST,
    DEFAULT_MAX_TOOL_ROUNDS,
    DEFAULT_NUM_CTX,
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
    make_client,
)
from src.agent.prompts import context_system_prompt, tool_system_prompt
from src.agent.tools import AgentContext, Toolbox
from src.data import universes
from src.data.universes import Universe, UniverseName
from src.data.yf_client import TICKER_ERRORS, fetch_info
from src.ui.common import (
    STATE_MACRO_SUMMARY,
    STATE_OPPORTUNITY_TABLE,
    STATE_QUALITY_TABLE,
    STATE_RISK_FREE_PCT,
    STATE_UNIVERSE,
    STATE_WATCHLIST_OVERRIDE,
)

STATE_AGENT_MESSAGES = "agent_messages"
STATE_AGENT_MEMORY = "agent_memory"  # ConversationMemory (running summary of old messages)
SUGGESTED_MODEL = "qwen3.5:4b"
STATE_UNIVERSE_CHOICE = "universe_choice"
STATE_SWITCH_TO_PERSONAL = "switch_to_personal"  # set after an agent watchlist change
BASKET_HELP = (
    "**Personal Watchlist** can also be changed by the AI agent for this session only, e.g. "
    '*"screen NVDA, ASML.AS and MC.PA"* or *"add Novo Nordisk to my watchlist"*. '
    "Session changes are not saved unless you click **Save** under the basket."
)


def _add_tickers(raw: str, current: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """Validate comma/space-separated tickers against Yahoo and add them. Returns errors."""
    updated = dict(current)
    errors: list[str] = []
    for token in raw.replace(",", " ").split():
        try:
            ticker = universes.normalize_ticker(token)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if ticker in updated:
            continue
        try:
            info = fetch_info(ticker)
        except TICKER_ERRORS as exc:
            errors.append(f"{ticker}: not found on Yahoo Finance ({type(exc).__name__})")
            continue
        updated[ticker] = str(info.get("shortName") or info.get("longName") or ticker)
    return updated, errors


def _render_watchlist_editor(tickers: dict[str, str], source: str) -> None:
    with st.expander(f"Edit watchlist ({len(tickers)} tickers)", expanded=False):
        with st.form("add_tickers", clear_on_submit=True, border=False):
            raw = st.text_input(
                "Add tickers",
                placeholder="e.g. NVO, MC.PA, 7203.T",
                help="Yahoo Finance symbols, separated by commas or spaces.",
            )
            if st.form_submit_button("Add", width="stretch") and raw.strip():
                with st.spinner("Checking tickers on Yahoo Finance..."):
                    updated, errors = _add_tickers(raw, tickers)
                for err in errors:
                    st.error(err)
                if updated != tickers:
                    universes.save_personal_watchlist(updated)
                    st.rerun()

        to_remove = st.multiselect(
            "Remove tickers",
            options=list(tickers),
            format_func=lambda t: f"{t} — {tickers[t]}",
        )
        col_remove, col_reset = st.columns(2)
        if col_remove.button("Remove", disabled=not to_remove, width="stretch"):
            universes.save_personal_watchlist(
                {t: n for t, n in tickers.items() if t not in to_remove}
            )
            st.rerun()
        if col_reset.button(
            "Reset to default",
            disabled=source == "default",
            width="stretch",
            help="Restore the notebook's default watchlist.",
        ):
            universes.reset_personal_watchlist()
            st.rerun()
        if source == "user":
            st.caption("Custom watchlist saved in `config/user_watchlist.json`.")


def _render_session_override(override: dict[str, str]) -> None:
    st.info(
        f"🤖 Session watchlist set by the AI agent ({len(override)} tickers). Not saved.",
        icon=None,
    )
    with st.expander("Session tickers", expanded=False):
        st.caption(" · ".join(f"{t} ({n})" for t, n in override.items()))
    col_restore, col_save = st.columns(2)
    if col_restore.button("↩️ Restore", width="stretch", help="Back to the saved watchlist."):
        st.session_state.pop(STATE_WATCHLIST_OVERRIDE, None)
        st.rerun()
    if col_save.button("💾 Save", width="stretch", help="Make it your saved watchlist."):
        universes.save_personal_watchlist(override)
        st.session_state.pop(STATE_WATCHLIST_OVERRIDE, None)
        st.rerun()


def render_sidebar() -> Universe:
    """Draw the sidebar and return the selected universe."""
    if st.session_state.pop(STATE_SWITCH_TO_PERSONAL, False):
        st.session_state[STATE_UNIVERSE_CHOICE] = UniverseName.PERSONAL.value
    override: dict[str, str] | None = st.session_state.get(STATE_WATCHLIST_OVERRIDE)
    with st.sidebar:
        st.header("Universe")
        choice = st.radio(
            "Stock basket",
            options=[u.value for u in UniverseName],
            key=STATE_UNIVERSE_CHOICE,
            help=BASKET_HELP,
        )
        is_personal = UniverseName(choice) is UniverseName.PERSONAL
        if is_personal and override:
            universe = Universe(UniverseName.PERSONAL.value, dict(override), "session")
        else:
            with st.spinner("Loading constituents..."):
                universe = universes.get_universe(choice)

        if universe.warning:
            st.warning(universe.warning, icon="⚠️")
        else:
            source_label = {
                "live": "live from Wikipedia",
                "user": "custom",
                "default": "default",
                "session": "session (AI agent)",
            }.get(universe.source, universe.source)
            st.caption(f"{len(universe.tickers)} tickers · {source_label}")

        if is_personal and override:
            _render_session_override(override)
        elif is_personal:
            _render_watchlist_editor(universe.tickers, universe.source)

        st.divider()
        if st.button(
            "🔄 Refresh market data",
            width="stretch",
            help="Clear cached Yahoo Finance data (1h TTL) and reload.",
        ):
            st.cache_data.clear()
            st.rerun()

    st.session_state[STATE_UNIVERSE] = universe
    return universe


# ---------------------------------------------------------------------------
# Ollama agent panel
# ---------------------------------------------------------------------------


@st.cache_data(ttl=30, show_spinner=False)
def _ollama_models(host: str) -> list[ModelInfo]:
    return list_models(make_client(host))


@st.cache_resource(ttl=3600, show_spinner="Starting MCP servers...")
def _mcp_toolbox() -> mcp_client.McpToolbox:
    return mcp_client.discover_toolbox()


def _agent_context() -> AgentContext:
    universe = st.session_state.get(STATE_UNIVERSE)
    personal = st.session_state.get(STATE_WATCHLIST_OVERRIDE)
    if not personal:
        personal, _ = universes.load_personal_watchlist()
    return AgentContext(
        quality_table=st.session_state.get(STATE_QUALITY_TABLE),
        opportunity_table=st.session_state.get(STATE_OPPORTUNITY_TABLE),
        macro_summary=st.session_state.get(STATE_MACRO_SUMMARY),
        universe_name=universe.name if universe else "",
        risk_free_rate=float(st.session_state.get(STATE_RISK_FREE_PCT, 4.0)) / 100,
        personal_watchlist=dict(personal),
    )


def _render_message(message: dict[str, Any]) -> None:
    with st.chat_message(message["role"]):
        if message.get("tools"):
            st.caption("🔧 " + " · ".join(message["tools"]))
        if message.get("notice"):
            st.caption(message["notice"])
        st.markdown(message["content"] or "_(no answer)_")


def _format_call(name: str, args: dict[str, Any]) -> str:
    rendered = ", ".join(f"{k}={v!r}" for k, v in args.items())
    return f"`{name}({rendered})`"


def _run_turn(runner: AgentRunner, history: list[dict[str, str]]) -> dict[str, Any]:
    """Stream one agent answer into an assistant chat bubble and return the stored message."""
    text, tools_used, notice = "", [], None
    with st.chat_message("assistant"):
        status_slot = st.container()
        placeholder = st.empty()
        placeholder.markdown("_Thinking..._")
        status = None
        for event in runner.run(history):
            match event:
                case TextDelta(text=delta):
                    text += delta
                    placeholder.markdown(text + " ▌")
                case ToolCallStarted(name=name, arguments=args):
                    if status is None:
                        status = status_slot.status("Using tools...", expanded=False)
                    status.update(label=f"🔧 {name}...")
                    status.markdown(_format_call(name, args))
                    tools_used.append(name)
                    if text and not text.endswith("\n"):
                        text += "\n\n"
                case ToolCallFinished(name=name, ok=ok, preview=preview):
                    if status is not None:
                        status.caption(("✅ " if ok else "⚠️ ") + preview[:160])
                case ModeFallback(reason=reason):
                    notice = f"ℹ️ {reason}: answered from the screener data only."
                    status_slot.caption(notice)
                case AgentError(message=message):
                    st.error(message, icon="🚨")
        if status is not None:
            status.update(label=f"Used {len(tools_used)} tool call(s)", state="complete")
        placeholder.markdown(text or "_(no answer)_")
    return {"role": "assistant", "content": text, "tools": tools_used, "notice": notice}


def _agent_settings() -> tuple[int, int]:
    with st.expander("Agent settings"):
        num_ctx = st.select_slider(
            "Context window (tokens)",
            options=[4096, 8192, 16384, 32768],
            value=DEFAULT_NUM_CTX,
            key="agent_num_ctx",
            help="Larger windows use more (V)RAM and are slower on small GPUs.",
        )
        max_rounds = st.slider(
            "Max tool rounds per question",
            min_value=1,
            max_value=8,
            value=DEFAULT_MAX_TOOL_ROUNDS,
            key="agent_max_rounds",
        )
        if st.button("Restart MCP servers", width="stretch"):
            _mcp_toolbox.clear()
    return int(num_ctx), int(max_rounds)


def render_agent_panel() -> None:
    """Ollama model picker, web-search toggle and the chat (rendered at the end of the run)."""
    with st.sidebar:
        st.divider()
        st.header("🤖 AI Agent")
        try:
            models = _ollama_models(DEFAULT_HOST)
        except OllamaUnavailableError:
            st.error("Ollama is offline", icon="🔌")
            st.caption(
                f"Start it with `ollama serve`, then install a model: "
                f"`ollama pull {SUGGESTED_MODEL}`."
            )
            if st.button("Retry connection", width="stretch"):
                _ollama_models.clear()
                st.rerun()
            return
        if not models:
            st.warning(f"No local chat model. Install one: `ollama pull {SUGGESTED_MODEL}`")
            return

        by_name = {m.name: m for m in models}
        name = st.selectbox(
            "Model",
            options=list(by_name),
            index=default_model_index(models),
            format_func=lambda n: by_name[n].label,
            key="agent_model",
        )
        model = by_name[name]
        web = st.toggle(
            "🌐 Web search (DuckDuckGo)",
            value=True,
            key="agent_web",
            disabled=not model.supports_tools,
            help="Lets the agent search the web and read pages through the MCP server. "
            "Only queries (company names, tickers, topics) leave your machine.",
        )
        num_ctx, max_rounds = _agent_settings()

        mcp = _mcp_toolbox() if web and model.supports_tools else None
        if not model.supports_tools:
            st.caption("ℹ️ No tool support: context-injection mode (screener data only).")
        elif mcp is not None and mcp.errors:
            st.caption("⚠️ Web search unavailable: " + "; ".join(mcp.errors.values()))
        else:
            st.caption(
                "🛠️ Tools: screeners, ticker analysis, macro, news, performance"
                + (", web search" if mcp is not None and mcp.tools else "")
            )

        messages: list[dict[str, Any]] = st.session_state.setdefault(STATE_AGENT_MESSAGES, [])
        chat = st.container()
        with chat:
            for message in messages:
                _render_message(message)
        prompt = st.chat_input(
            "Ask about a stock, the screeners or the macro...", key="agent_input"
        )
        memory: ConversationMemory = st.session_state.get(STATE_AGENT_MEMORY, ConversationMemory())
        if memory.summary:
            st.caption(
                f"🧠 {memory.summarized_upto} earlier messages condensed into a summary",
                help=memory.summary,
            )
        if messages and st.button("🗑️ Clear chat", width="stretch"):
            messages.clear()
            st.session_state.pop(STATE_AGENT_MEMORY, None)
            st.rerun()
        if not prompt:
            return

        messages.append({"role": "user", "content": prompt})
        ctx = _agent_context()
        toolbox = Toolbox(context=ctx, mcp=mcp if mcp is not None and mcp.tools else None)
        client = make_client(DEFAULT_HOST)
        runner = AgentRunner(
            client=client,
            model=model.name,
            tool_prompt=tool_system_prompt(ctx, toolbox.has_web),
            context_prompt_factory=lambda: context_system_prompt(ctx),
            tools=toolbox.ollama_tools(),
            execute=toolbox.execute,
            use_tools=model.supports_tools,
            supports_thinking=model.supports_thinking,
            num_ctx=num_ctx,
            max_tool_rounds=max_rounds,
        )
        system = runner.tool_prompt if runner.use_tools else runner.context_prompt_factory()
        budget = history_budget(num_ctx, system, runner.tools if runner.use_tools else [])
        with chat:
            _render_message(messages[-1])
            with st.spinner("Condensing earlier conversation..."):
                history, memory = fit_history(
                    messages,
                    memory,
                    budget,
                    ollama_summarizer(client, model.name, num_ctx, model.supports_thinking),
                )
            st.session_state[STATE_AGENT_MEMORY] = memory
            reply = _run_turn(runner, history)
        if ctx.watchlist_changed:
            _apply_watchlist_change(ctx.watchlist_override, reply)
        messages.append(reply)
        if ctx.watchlist_changed:
            st.rerun()  # reload the screeners on the new session watchlist


def _apply_watchlist_change(override: dict[str, str] | None, reply: dict[str, Any]) -> None:
    if override is None:
        st.session_state.pop(STATE_WATCHLIST_OVERRIDE, None)
        reply["notice"] = "🔄 Saved personal watchlist restored."
    else:
        st.session_state[STATE_WATCHLIST_OVERRIDE] = override
        reply["notice"] = f"🔄 Session watchlist updated ({len(override)} tickers)."
    st.session_state[STATE_SWITCH_TO_PERSONAL] = True
