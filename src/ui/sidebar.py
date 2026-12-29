"""Sidebar: universe selector, watchlist editor, cache control and the AI agent.

The agent panel is rendered *after* the tabs (see ``app.py``) so that it reads the freshly
computed screener tables and a long agent turn never delays the main views.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from src.agent import mcp_client
from src.agent.prompts import context_system_prompt, tool_system_prompt
from src.agent.tools import AgentContext, Toolbox
from src.data import universes
from src.data.universes import Universe, UniverseName
from src.data.yf_client import TICKER_ERRORS, fetch_info
from src.ui import tab_picking
from src.ui.agent_chat import AgentTools, ChatSpec, render_chat_panel
from src.ui.common import (
    STATE_MACRO_SUMMARY,
    STATE_OPPORTUNITY_TABLE,
    STATE_QUALITY_TABLE,
    STATE_RISK_FREE_PCT,
    STATE_UNIVERSE,
    STATE_WATCHLIST_OVERRIDE,
)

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
# AI agent (generic chat panel in src/ui/agent_chat.py)
# ---------------------------------------------------------------------------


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
        picking_settings=tab_picking.current_settings(),
        picking_results=st.session_state.get(tab_picking.RESULTS_KEY),
    )


def _apply_watchlist_change(override: dict[str, str] | None, reply: dict[str, Any]) -> None:
    if override is None:
        st.session_state.pop(STATE_WATCHLIST_OVERRIDE, None)
        reply["notice"] = "🔄 Saved personal watchlist restored."
    else:
        st.session_state[STATE_WATCHLIST_OVERRIDE] = override
        reply["notice"] = f"🔄 Session watchlist updated ({len(override)} tickers)."
    st.session_state[STATE_SWITCH_TO_PERSONAL] = True


def _apply_picking_change(override: Any, reply: dict[str, Any]) -> None:
    tab_picking.request_settings_change(override)
    notice = (
        "🔄 Stock picking strategy reset to the default."
        if override is None
        else "🔄 Stock picking strategy updated: see the 💎 tab."
    )
    reply["notice"] = f"{reply['notice']} {notice}" if reply.get("notice") else notice


def _build_agent(mcp: mcp_client.McpToolbox | None) -> AgentTools:
    ctx = _agent_context()
    toolbox = Toolbox(context=ctx, mcp=mcp)

    def after_turn(reply: dict[str, Any]) -> bool:
        if ctx.watchlist_changed:
            _apply_watchlist_change(ctx.watchlist_override, reply)
        if ctx.picking_changed:
            _apply_picking_change(ctx.picking_override, reply)
        # Reload the screeners / re-run the stock picking simulation.
        return ctx.watchlist_changed or ctx.picking_changed

    return AgentTools(
        tool_prompt=tool_system_prompt(ctx, toolbox.has_web),
        context_prompt_factory=lambda: context_system_prompt(ctx),
        tools=toolbox.ollama_tools(),
        execute=toolbox.execute,
        after_turn=after_turn,
    )


AGENT_SPEC = ChatSpec(
    title="🤖 AI Agent",
    placeholder="Ask about a stock, the screeners or the macro...",
    empty_hint="💬 Ask e.g. *Why has ASML fallen over 3 months?* · *Analyse MSFT* · "
    "*Best quality stocks at a fair price?*",
    tools_caption="screeners, ticker analysis, macro, news, performance, watchlist",
    context_label="screener data only",
    build=_build_agent,
)


def render_agent_panel() -> None:
    """The main app's agent (rendered at the end of the run, after the tabs)."""
    render_chat_panel(AGENT_SPEC)
