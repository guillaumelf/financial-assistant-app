"""Portfolio Tracker agent in the sidebar: record transactions from an activity report.

Same provider / model set-up as the main app (``src/ui/agent_chat.py``). The agent's
``propose_transactions`` tool only fills an approval card; the rows reach the database when
the user clicks *Add* — never from the chat itself.
"""

from __future__ import annotations

import logging
from typing import Any

import streamlit as st

from src.agent.portfolio_tools import PortfolioToolbox, Proposal, reference_markdown
from src.agent.prompts import portfolio_context_prompt, portfolio_tool_prompt
from src.portfolio.db import PortfolioDataError
from src.ui.agent_chat import AgentTools, ChatSpec, render_chat_panel
from src.ui.portfolio.common import EURO, flash, get_db

logger = logging.getLogger(__name__)

STATE_PROPOSAL = "pf_agent_proposal"
CLOUD_NOTICE = (
    "☁️ With OpenRouter, your messages and the reports you paste or attach are sent to "
    "OpenRouter and the model provider (free models may keep prompts). The agent itself only "
    "reads account, sleeve and instrument names — no balances. Choose **Ollama** to keep "
    "everything on this computer."
)


def _build(_mcp: Any) -> AgentTools:
    toolbox = PortfolioToolbox(get_db())

    def after_turn(reply: dict[str, Any]) -> bool:
        if toolbox.proposal is None:
            return False
        st.session_state[STATE_PROPOSAL] = toolbox.proposal
        notice = "📝 Proposal waiting for your approval below the chat."
        reply["notice"] = f"{reply['notice']} {notice}" if reply.get("notice") else notice
        return True  # show the approval card

    return AgentTools(
        tool_prompt=portfolio_tool_prompt(),
        context_prompt_factory=lambda: portfolio_context_prompt(
            reference_markdown(toolbox.reference())
        ),
        tools=toolbox.ollama_tools(),
        execute=toolbox.execute,
        after_turn=after_turn,
    )


def _summary(proposal: Proposal) -> str:
    return "; ".join(
        f"{r.date:%d/%m/%Y} {r.kind} {r.instrument} € {r.amount:,.2f}" for r in proposal.rows
    )


def _approval_card(messages: list[dict[str, Any]]) -> None:
    proposal: Proposal | None = st.session_state.get(STATE_PROPOSAL)
    if proposal is None:
        return
    with st.container(border=True):
        n = len(proposal.rows)
        st.markdown(f"**📝 {n} transaction(s) to approve**")
        st.dataframe(
            proposal.table(),
            hide_index=True,
            width="stretch",
            column_config={
                "date": st.column_config.DateColumn("Date", format="DD/MM/YYYY"),
                "type": "Type",
                "instrument": "Instrument",
                "quantity": st.column_config.NumberColumn("Qty", format="%.6g"),
                "amount": st.column_config.NumberColumn("Amount", format=EURO),
                "account": "Account",
                "sleeve": "Sleeve",
                "comment": "Comment",
                "warnings": "⚠️",
            },
        )
        warned = [r for r in proposal.rows if r.warnings]
        if warned:
            st.warning(
                "\n".join(f"- {r.instrument}: {', '.join(r.warnings)}" for r in warned), icon="⚠️"
            )
        if proposal.new_instruments:
            st.caption(
                "New instrument(s) created on approval: "
                + ", ".join(i["name"] for i in proposal.new_instruments)
                + " (check them in ⚙️ Parameters afterwards)."
            )
        add, discard = st.columns(2)
        if add.button(f"✅ Add {n}", type="primary", width="stretch", key="pf_agent_add"):
            try:
                proposal.apply(get_db())
            except PortfolioDataError as exc:
                logger.warning("Agent proposal rejected by the database: %s", exc)
                st.error(f"Not added: {exc}")
                return
            st.session_state.pop(STATE_PROPOSAL, None)
            text = f"✅ Added {n} transaction(s): {_summary(proposal)}."
            messages.append({"role": "assistant", "content": text, "tools": []})
            flash(text)
            st.rerun()
        if discard.button("❌ Discard", width="stretch", key="pf_agent_discard"):
            st.session_state.pop(STATE_PROPOSAL, None)
            messages.append(
                {
                    "role": "assistant",
                    "content": "❌ Proposal discarded: nothing added.",
                    "tools": [],
                }
            )
            st.rerun()


SPEC = ChatSpec(
    title="🤖 Bookkeeping agent",
    placeholder="Paste an activity report, or ask to record a trade...",
    empty_hint="💬 Paste a broker activity report or trade confirmation and ask e.g. *Add "
    "this transaction*. The agent prepares the rows; nothing is saved until you click ✅ Add.",
    tools_caption="portfolio reference, transaction proposals (approval required)",
    context_label="reference only, no proposals",
    build=_build,
    web_search=False,
    cloud_notice=CLOUD_NOTICE,
    before_input=_approval_card,
)


def render() -> None:
    render_chat_panel(SPEC)
