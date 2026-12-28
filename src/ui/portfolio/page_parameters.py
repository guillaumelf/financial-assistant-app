"""Parameters: sleeves and target weights, instruments, accounts, budget (monthly DCA), import."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data.yf_client import fetch_quote_currency
from src.portfolio.db import (
    BUDGET_KINDS,
    ENVELOPES,
    PRICING,
    RISKS,
    ROLES,
    PortfolioDataError,
    PortfolioDB,
)
from src.portfolio.importer import import_stock_dashboard, import_tracker
from src.ui.portfolio.common import editor_key, flash, get_db, reset_editor, show_flash


def _resolve_yahoo(candidates: list[str]) -> str | None:
    """First Yahoo symbol that has a quote currency (i.e. exists)."""
    return next((c for c in candidates if fetch_quote_currency(c)), None)


def _render_sleeves(db: PortfolioDB) -> None:
    st.subheader("🎯 Sleeves and target allocation")
    st.caption(
        "A sleeve carries the target weight; every instrument attached to it (old lines kept "
        "without selling, new ones) counts towards it, and new purchases go to its active "
        "instrument. The total may not exceed 100%. Sleeves outside the portfolio (savings "
        "accounts) only appear in the financial wealth."
    )
    sleeves = db.sleeves()
    view = sleeves[["id", "name", "target", "risk", "role", "asset_class", "in_portfolio"]].copy()
    view["target"] = view["target"] * 100
    view["in_portfolio"] = view["in_portfolio"].astype(bool)
    edited = st.data_editor(
        view,
        key=editor_key("sleeves"),
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_order=["name", "target", "risk", "role", "asset_class", "in_portfolio"],
        column_config={
            "name": st.column_config.TextColumn("Sleeve", required=True),
            "target": st.column_config.NumberColumn(
                "Target", min_value=0.0, max_value=100.0, step=0.5, format="%.1f %%"
            ),
            "risk": st.column_config.SelectboxColumn("Strategic type", options=list(RISKS)),
            "role": st.column_config.SelectboxColumn("Tactical type", options=list(ROLES)),
            "asset_class": st.column_config.TextColumn("Asset class"),
            "in_portfolio": st.column_config.CheckboxColumn("In portfolio", default=True),
        },
    )
    total = float(edited["target"].fillna(0).sum())
    c1, c2 = st.columns([1, 3])
    c1.metric("Total target", f"{total:.1f} %")
    if total > 100 + 1e-9:
        c2.error(f"The targets add up to {total:.1f}%: lower them to 100% or less to save.")
    elif total < 100 - 1e-9:
        c2.warning(f"{100 - total:.1f}% of the portfolio has no target yet.")
    if st.button("💾 Save sleeves", disabled=total > 100 + 1e-9):
        rows = edited.copy()
        rows["target"] = rows["target"].fillna(0) / 100
        try:
            db.save_sleeves(rows)
        except PortfolioDataError as exc:
            st.error(str(exc))
        else:
            reset_editor("sleeves")
            flash("Sleeves saved.")
            st.rerun()


def _render_active(db: PortfolioDB) -> None:
    sleeves = db.sleeves()
    instruments = db.instruments()
    title = "🛒 Active instrument of each sleeve (receives new purchases)"
    with st.expander(title), st.form("pf_active"):
        choices: dict[int, int | None] = {}
        for s in sleeves.itertuples(index=False):
            own = instruments[instruments["sleeve_id"] == s.id]
            options = [None, *own["id"].astype(int)]
            names = dict(zip(own["id"].astype(int), own["name"], strict=True))
            current = None if pd.isna(s.active_instrument_id) else int(s.active_instrument_id)
            choices[int(s.id)] = st.selectbox(
                s.name,
                options,
                index=options.index(current) if current in options else 0,
                format_func=lambda i, n=names: "— none (split by hand) —" if i is None else n[i],
                key=f"pf_active_{s.id}",
            )
        if st.form_submit_button("💾 Save active instruments"):
            try:
                for sleeve_id, instrument_id in choices.items():
                    db.set_active_instrument(sleeve_id, instrument_id)
            except PortfolioDataError as exc:
                st.error(str(exc))
            else:
                flash("Active instruments saved.")
                st.rerun()


def _render_instruments(db: PortfolioDB) -> None:
    st.subheader("🧾 Instruments")
    st.caption(
        "Yahoo Finance ticker for automatic prices (e.g. VGLA.DE, NRGW.PA); *manual* pricing "
        "for the SCPI, the euro fund and savings accounts (valued in the Transactions page)."
    )
    sleeves = db.sleeves()
    ids = dict(zip(sleeves["name"], sleeves["id"].astype(int), strict=True))
    view = db.instruments()[["id", "name", "isin", "ticker", "exchange", "sleeve", "pricing"]]
    edited = st.data_editor(
        view,
        key=editor_key("instruments"),
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_order=["name", "isin", "ticker", "exchange", "sleeve", "pricing"],
        column_config={
            "name": st.column_config.TextColumn("Instrument", required=True),
            "isin": st.column_config.TextColumn("ISIN"),
            "ticker": st.column_config.TextColumn("Yahoo ticker"),
            "exchange": st.column_config.TextColumn("Exchange"),
            "sleeve": st.column_config.SelectboxColumn("Sleeve", options=list(ids), required=True),
            "pricing": st.column_config.SelectboxColumn(
                "Pricing", options=list(PRICING), default="yahoo", required=True
            ),
        },
    )
    if st.button("💾 Save instruments"):
        try:
            db.save_instruments(edited, ids)
        except PortfolioDataError as exc:
            st.error(str(exc))
        else:
            reset_editor("instruments")
            flash("Instruments saved.")
            st.rerun()


def _render_accounts(db: PortfolioDB) -> None:
    st.subheader("🏦 Accounts")
    accounts = db.accounts()
    if accounts.empty:
        st.info("No account yet: add one below or import the former spreadsheet.")
    else:
        st.dataframe(
            accounts[["name", "envelope", "broker"]],
            hide_index=True,
            width="stretch",
            column_config={"name": "Account", "envelope": "Envelope", "broker": "Broker"},
        )
    with st.form("pf_account", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        envelope = c1.selectbox("Envelope", ENVELOPES)
        broker = c2.text_input("Broker / bank")
        name = c3.text_input("Name (default: envelope · broker)")
        if st.form_submit_button("➕ Add account"):
            name = name.strip() or (f"{envelope} · {broker.strip()}" if broker.strip() else "")
            if not name:
                st.error("Give the account a name or a broker.")
            else:
                db.get_or_create_account(name, envelope, broker.strip())
                flash(f"Account {name} added.")
                st.rerun()


def _render_budget(db: PortfolioDB) -> None:
    st.subheader("💶 Monthly budget → DCA")
    st.caption("Monthly DCA = income − expenses. It feeds the next DCA in the Rebalancing page.")
    edited = st.data_editor(
        db.budget()[["id", "label", "kind", "amount"]],
        key=editor_key("budget"),
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_order=["label", "kind", "amount"],
        column_config={
            "label": st.column_config.TextColumn("Line", required=True),
            "kind": st.column_config.SelectboxColumn(
                "Type", options=list(BUDGET_KINDS), required=True
            ),
            "amount": st.column_config.NumberColumn(
                "Monthly amount", min_value=0.0, step=10.0, format="€ %.2f"
            ),
        },
    )
    sign = edited["kind"].map({"Income": 1.0, "Expense": -1.0}).fillna(0.0)
    dca = float((sign * edited["amount"].fillna(0.0)).sum())
    c1, c2 = st.columns([1, 3])
    c1.metric("Monthly DCA", f"€ {dca:,.2f}")
    if dca < 0:
        c2.warning("Expenses exceed income: nothing to invest this month.")
    if st.button("💾 Save budget"):
        try:
            db.save_budget(edited)
        except PortfolioDataError as exc:
            st.error(str(exc))
        else:
            reset_editor("budget")
            flash("Budget saved.")
            st.rerun()


def _render_import(db: PortfolioDB) -> None:
    with st.expander("📥 Import the former spreadsheets (.xlsx)"):
        st.caption(
            "Portfolio tracker: the transaction log becomes sleeve-level cash flows (old labels "
            "mapped to sleeves; quantities are not imported because one label often covered "
            "several successive instruments) and the budget table fills the budget. Stock "
            "picking dashboard: each stock becomes an instrument of the Stock Picking sleeve, "
            "held lines become opening positions in a *to assign* account. Nothing leaves "
            "this computer."
        )
        c1, c2 = st.columns(2)
        tracker = c1.file_uploader("Portfolio tracker", type="xlsx", key="pf_up_tracker")
        stocks = c2.file_uploader("Stock picking dashboard", type="xlsx", key="pf_up_stocks")
        imported = (db.transactions()["source"] == "import").sum()
        if imported:
            st.warning(
                f"{imported} imported transactions already exist: importing again would "
                "duplicate them. Delete them first."
            )
        b1, b2, b3 = st.columns(3)
        if b1.button("Import tracker", disabled=tracker is None):
            try:
                report = import_tracker(db, tracker)
            except PortfolioDataError as exc:
                st.error(str(exc))
            else:
                flash(
                    f"{report.transactions} transactions, {report.budget_lines} budget lines, "
                    f"{len(report.accounts)} accounts imported; {len(report.skipped)} rows "
                    f"skipped {report.skipped[:5]}"
                )
                st.rerun()
        if b2.button("Import stock dashboard", disabled=stocks is None):
            with st.spinner("Checking the tickers on Yahoo Finance…"):
                try:
                    report = import_stock_dashboard(db, stocks, _resolve_yahoo)
                except PortfolioDataError as exc:
                    st.error(str(exc))
                else:
                    flash(
                        f"{report.instruments} stocks, {report.openings} opening positions "
                        f"imported; skipped: {report.skipped or 'none'}"
                    )
                    st.rerun()
        if b3.button("🗑️ Delete imported transactions", disabled=not imported):
            n = db.delete_imported()
            flash(f"{n} imported transactions deleted.")
            st.rerun()


def render() -> None:
    db = get_db()
    show_flash()
    _render_sleeves(db)
    _render_active(db)
    st.divider()
    _render_budget(db)
    st.divider()
    _render_instruments(db)
    st.divider()
    _render_accounts(db)
    _render_import(db)
