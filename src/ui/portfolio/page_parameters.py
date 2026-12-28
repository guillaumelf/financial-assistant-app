"""Parameters: sleeves and target weights, instruments, accounts, budget (monthly DCA), import."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data.justetf_client import fetch_eur_quote, is_isin
from src.data.yf_client import fetch_info, fetch_quote_currency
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
from src.portfolio.prices import price_table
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
        "*Market* pricing: euro price from justETF by ISIN, Yahoo Finance ticker as the "
        "fallback (e.g. VGLA.DE, NRGW.PA). *Manual* pricing for the SCPI, the euro fund and "
        "savings accounts (valued in the Transactions page)."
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
                "Pricing", options=list(PRICING), default="market", required=True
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
    _render_prices(db)


def _render_prices(db: PortfolioDB) -> None:
    if not st.toggle("💶 Show latest prices", key="pf_show_prices"):
        return
    instruments = db.instruments()
    with st.spinner("Fetching prices (justETF, then Yahoo Finance)…"):
        table = price_table(instruments)
    shown = table.merge(instruments[["id", "name", "isin", "ticker"]], on="id")
    missing = shown["price"].isna().sum()
    if missing:
        st.warning(f"{missing} instrument(s) without a price: check the ISIN or the ticker.")
    st.dataframe(
        shown[["name", "isin", "ticker", "price", "price_date", "source"]],
        hide_index=True,
        width="stretch",
        column_config={
            "name": "Instrument",
            "isin": "ISIN",
            "ticker": "Yahoo ticker",
            "price": st.column_config.NumberColumn("Price", format="€ %.4g"),
            "price_date": st.column_config.DateColumn("Date", format="DD/MM/YYYY"),
            "source": "Source",
        },
    )


def _render_accounts(db: PortfolioDB) -> None:
    st.subheader("🏦 Accounts")
    st.caption(
        "Edit a name, envelope or broker in place, add a row for a new account; an account that "
        "still has transactions cannot be deleted (move them in the transaction log first)."
    )
    edited = st.data_editor(
        db.accounts()[["id", "name", "envelope", "broker"]],
        key=editor_key("accounts"),
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_order=["name", "envelope", "broker"],
        column_config={
            "name": st.column_config.TextColumn("Account", required=True),
            "envelope": st.column_config.SelectboxColumn(
                "Envelope", options=list(ENVELOPES), required=True
            ),
            "broker": st.column_config.TextColumn("Broker / bank"),
        },
    )
    if st.button("💾 Save accounts"):
        try:
            db.save_accounts(edited)
        except PortfolioDataError as exc:
            st.error(str(exc))
        else:
            reset_editor("accounts")
            flash("Accounts saved.")
            st.rerun()


def _budget_lines(db: PortfolioDB) -> list[dict]:
    key = editor_key("budget_lines")
    if key not in st.session_state:
        st.session_state[key] = db.budget()[["label", "kind", "amount"]].to_dict("records")
    return st.session_state[key]


def _render_budget(db: PortfolioDB) -> None:
    st.subheader("💶 Monthly budget → DCA")
    st.caption("Monthly DCA = income − expenses. It feeds the next DCA in the Rebalancing page.")
    lines = _budget_lines(db)
    version = editor_key("budget_lines")
    kept: list[dict] = []
    for i, line in enumerate(lines):
        c1, c2, c3, c4 = st.columns([3, 1.4, 1.6, 0.5], vertical_alignment="bottom")
        label = c1.text_input("Line", value=line["label"], key=f"{version}_label_{i}")
        kind = c2.selectbox(
            "Type",
            BUDGET_KINDS,
            index=BUDGET_KINDS.index(line["kind"]) if line["kind"] in BUDGET_KINDS else 1,
            key=f"{version}_kind_{i}",
        )
        amount = c3.number_input(
            "Monthly amount (€)",
            min_value=0.0,
            value=float(line["amount"] or 0.0),
            step=10.0,
            format="%.2f",
            key=f"{version}_amount_{i}",
        )
        removed = c4.checkbox("🗑️", key=f"{version}_del_{i}", help="Remove this line")
        if not removed:
            kept.append({"label": label, "kind": kind, "amount": amount})
    sign = {"Income": 1.0, "Expense": -1.0}
    dca = sum(sign[x["kind"]] * x["amount"] for x in kept)
    c1, c2, c3, c4 = st.columns([1, 1, 1, 2], vertical_alignment="center")
    c1.metric("Monthly DCA", f"€ {dca:,.2f}")
    if c2.button("➕ Add a line"):
        lines.append({"label": "", "kind": "Expense", "amount": 0.0})
        st.rerun()
    if c3.button("💾 Save budget", type="primary"):
        try:
            db.save_budget(pd.DataFrame(kept, columns=["label", "kind", "amount"]))
        except PortfolioDataError as exc:
            st.error(str(exc))
        else:
            reset_editor("budget_lines")
            flash("Budget saved.")
            st.rerun()
    if dca < 0:
        c4.warning("Expenses exceed income: nothing to invest this month.")


def _render_add_instrument(db: PortfolioDB) -> None:
    sleeves = db.sleeves()
    with st.expander("➕ Add an asset", expanded=False), st.form("pf_add_instrument"):
        st.caption(
            "*Market* pricing needs an ISIN known by justETF (euro prices) or a Yahoo Finance "
            "ticker (fallback; European listings carry a suffix: `.DE` Xetra, `.PA` Paris, "
            "`.AS` Amsterdam, `.MI` Milan; US stocks none). *Manual* pricing for an asset "
            "without a quote (SCPI, euro fund)."
        )
        c1, c2, c3 = st.columns(3)
        isin = c1.text_input("ISIN", placeholder="e.g. IE000VAHT5T0")
        ticker = c2.text_input("Yahoo ticker", placeholder="e.g. MSFT, ASML.AS, VGLA.DE")
        name = c3.text_input("Name (default: Yahoo's name)")
        c1, c2, c3 = st.columns(3)
        sleeve_id = c1.selectbox(
            "Sleeve",
            sleeves["id"].astype(int),
            format_func=dict(zip(sleeves["id"], sleeves["name"], strict=True)).get,
        )
        pricing = c2.selectbox("Pricing", PRICING)
        exchange = c3.text_input("Exchange", placeholder="e.g. Nasdaq, Euronext Paris")
        if st.form_submit_button("➕ Add asset"):
            ticker, isin = ticker.strip().upper(), isin.strip().upper()
            error = _check_new_asset(db, isin, ticker, pricing)
            if not error and not name.strip() and ticker:
                info = fetch_info(ticker)
                name = info.get("longName") or info.get("shortName") or ticker
            if not error and not name.strip():
                error = "Give the asset a name."
            if error:
                st.error(error)
            else:
                db.add_instrument(
                    name=name.strip(),
                    sleeve_id=int(sleeve_id),
                    ticker=ticker or None,
                    isin=isin or None,
                    exchange=exchange.strip(),
                    pricing=pricing,
                )
                reset_editor("instruments")
                flash(f"{name.strip()} added.")
                st.rerun()


def _check_new_asset(db: PortfolioDB, isin: str, ticker: str, pricing: str) -> str | None:
    """Error message for an asset that cannot be added, else None."""
    if ticker and ticker in set(db.instruments()["ticker"].dropna()):
        return f"{ticker} is already an instrument."
    if isin and not is_isin(isin):
        return f"{isin} is not a valid ISIN (2 letters, 9 characters, 1 digit)."
    if pricing != "market":
        return None
    if not isin and not ticker:
        return "A market-priced asset needs an ISIN or a Yahoo ticker (or choose manual)."
    if isin and fetch_eur_quote(isin):
        return None
    if ticker and fetch_quote_currency(ticker):
        return None
    return "No price found on justETF (ISIN) nor Yahoo Finance (ticker): check them."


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
    _render_add_instrument(db)
    st.divider()
    _render_accounts(db)
    _render_import(db)
