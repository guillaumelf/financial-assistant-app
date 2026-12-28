"""Parameters: sleeves and target weights, instruments, accounts, budget (monthly DCA), import."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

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
from src.portfolio.prices import MAX_WORKERS, price_table, yahoo_eur_price
from src.ui.portfolio.common import Field, flash, get_db, reset_editor, row_editor, show_flash

PRICE_GAP_ALERT = 0.10  # justETF vs Yahoo: a bigger gap means a wrong ISIN or ticker


def _resolve_yahoo(candidates: list[str]) -> str | None:
    """First Yahoo symbol that has a quote currency (i.e. exists)."""
    return next((c for c in candidates if fetch_quote_currency(c)), None)


def _render_sleeves(db: PortfolioDB) -> None:
    st.subheader("🎯 Sleeves and target allocation")
    st.caption(
        "A sleeve carries the target weight; every instrument attached to it (old lines kept "
        "without selling, new ones) counts towards it, and new purchases go to its active "
        "instrument. The total may not exceed 100%. Sleeves outside the portfolio (savings "
        "accounts) only appear in the financial wealth. A sleeve that still has instruments "
        "or transactions cannot be removed (move them first)."
    )

    def load() -> list[dict]:
        rows = db.sleeves()[["id", "name", "target", "risk", "role", "asset_class", "in_portfolio"]]
        rows = rows.assign(target=rows["target"] * 100, in_portfolio=rows["in_portfolio"] == 1)
        return rows.to_dict("records")

    kept = row_editor(
        "sleeves",
        load,
        [
            Field("name", "Sleeve", width=2.2),
            Field(
                "target",
                "Target (%)",
                "number",
                width=1.1,
                min_value=0.0,
                max_value=100.0,
                step=0.5,
                fmt="%.1f",
            ),
            Field("risk", "Strategic type", "select", RISKS, width=1.2),
            Field("role", "Tactical type", "select", ROLES, width=1.2),
            Field("asset_class", "Asset class", width=1.4),
            Field("in_portfolio", "In portfolio", "checkbox", width=0.8),
        ],
        {
            "name": "",
            "target": 0.0,
            "risk": "Offensive",
            "role": "Satellite",
            "asset_class": "",
            "in_portfolio": True,
        },
        add_label="➕ Add a sleeve",
    )
    total = sum(float(r["target"] or 0.0) for r in kept)
    c1, c2, c3 = st.columns([1, 1, 3], vertical_alignment="center")
    c1.metric("Total target", f"{total:.1f} %")
    over = total > 100 + 1e-9
    if over:
        c3.error(f"The targets add up to {total:.1f}%: lower them to 100% or less to save.")
    elif total < 100 - 1e-9:
        c3.warning(f"{100 - total:.1f}% of the portfolio has no target yet.")
    if c2.button("💾 Save sleeves", type="primary", disabled=over):
        rows = pd.DataFrame(
            kept, columns=["id", "name", "target", "risk", "role", "asset_class", "in_portfolio"]
        )
        rows["target"] = rows["target"].fillna(0) / 100
        try:
            db.save_sleeves(rows)
        except PortfolioDataError as exc:
            st.error(str(exc))
        else:
            reset_editor("sleeves")
            reset_editor("instruments")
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
        "savings accounts (valued in the Transactions page). An instrument that has "
        "transactions cannot be removed. *Add an asset* below checks the ISIN / ticker first."
    )
    sleeves = db.sleeves()
    ids = dict(zip(sleeves["name"], sleeves["id"].astype(int), strict=True))

    def load() -> list[dict]:
        cols = ["id", "name", "isin", "ticker", "exchange", "sleeve", "pricing"]
        return db.instruments()[cols].to_dict("records")

    kept = row_editor(
        "instruments",
        load,
        [
            Field("name", "Instrument", width=2.4),
            Field("isin", "ISIN", width=1.3),
            Field("ticker", "Yahoo ticker", width=1.0),
            Field("exchange", "Exchange", width=1.1),
            Field("sleeve", "Sleeve", "select", tuple(ids), width=1.7),
            Field("pricing", "Pricing", "select", PRICING, width=0.9),
        ],
        {
            "name": "",
            "isin": "",
            "ticker": "",
            "exchange": "",
            "sleeve": next(iter(ids)),
            "pricing": "market",
        },
        add_label="➕ Add a row (unchecked)",
    )
    if st.button("💾 Save instruments", type="primary"):
        rows = pd.DataFrame(
            kept, columns=["id", "name", "isin", "ticker", "exchange", "sleeve", "pricing"]
        )
        for col in ("isin", "ticker"):
            rows[col] = rows[col].fillna("").astype(str).str.strip().str.upper()
        bad = [i for i in rows["isin"] if i and not is_isin(i)]
        try:
            if bad:
                raise PortfolioDataError(f"Not a valid ISIN: {', '.join(bad)}")
            db.save_instruments(rows, ids)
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
        tickers = [t for t in shown["ticker"].dropna() if t]
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            yahoo = dict(zip(tickers, pool.map(yahoo_eur_price, tickers), strict=True))
    shown["yahoo"] = shown["ticker"].map(lambda t: yahoo[t].value if yahoo.get(t) else None)
    shown["gap"] = shown["price"] / shown["yahoo"] - 1
    missing = shown["price"].isna().sum()
    if missing:
        st.warning(f"{missing} instrument(s) without a price: check the ISIN or the ticker.")
    suspect = shown[shown["gap"].abs() > PRICE_GAP_ALERT]
    if not suspect.empty:
        st.warning(
            "justETF and Yahoo disagree by more than "
            f"{PRICE_GAP_ALERT:.0%} for {', '.join(suspect['name'])}: the ISIN or the ticker "
            "probably points to another security."
        )
    st.dataframe(
        shown[["name", "isin", "ticker", "price", "price_date", "source", "yahoo", "gap"]],
        hide_index=True,
        width="stretch",
        column_config={
            "name": "Instrument",
            "isin": "ISIN",
            "ticker": "Yahoo ticker",
            "price": st.column_config.NumberColumn("Price", format="€ %.4g"),
            "price_date": st.column_config.DateColumn("Date", format="DD/MM/YYYY"),
            "source": "Source",
            "yahoo": st.column_config.NumberColumn("Yahoo check", format="€ %.4g"),
            "gap": st.column_config.NumberColumn(
                "Gap", format="percent", help="Price used vs Yahoo close in euros"
            ),
        },
    )


def _render_accounts(db: PortfolioDB) -> None:
    st.subheader("🏦 Accounts")
    st.caption(
        "An account that still has transactions cannot be removed (move them to another "
        "account in the transaction log first)."
    )
    kept = row_editor(
        "accounts",
        lambda: db.accounts()[["id", "name", "envelope", "broker"]].to_dict("records"),
        [
            Field("name", "Account", width=2.5),
            Field("envelope", "Envelope", "select", ENVELOPES, width=1.2),
            Field("broker", "Broker / bank", width=2.0),
        ],
        {"name": "", "envelope": "CTO", "broker": ""},
        add_label="➕ Add an account",
    )
    if st.button("💾 Save accounts", type="primary"):
        try:
            db.save_accounts(pd.DataFrame(kept, columns=["id", "name", "envelope", "broker"]))
        except PortfolioDataError as exc:
            st.error(str(exc))
        else:
            reset_editor("accounts")
            flash("Accounts saved.")
            st.rerun()


def _render_budget(db: PortfolioDB) -> None:
    st.subheader("💶 Monthly budget → DCA")
    st.caption("Monthly DCA = income − expenses. It feeds the next DCA in the Rebalancing page.")
    kept = row_editor(
        "budget",
        lambda: db.budget()[["id", "label", "kind", "amount"]].to_dict("records"),
        [
            Field("label", "Line", width=3.0),
            Field("kind", "Type", "select", BUDGET_KINDS, width=1.4),
            Field(
                "amount",
                "Monthly amount (€)",
                "number",
                width=1.6,
                min_value=0.0,
                step=10.0,
                fmt="%.2f",
            ),
        ],
        {"label": "", "kind": "Expense", "amount": 0.0},
        add_label="➕ Add a line",
    )
    sign = {"Income": 1.0, "Expense": -1.0}
    dca = sum(sign[r["kind"]] * float(r["amount"] or 0.0) for r in kept)
    c1, c2, c3 = st.columns([1, 1, 3], vertical_alignment="center")
    c1.metric("Monthly DCA", f"€ {dca:,.2f}")
    if c2.button("💾 Save budget", type="primary"):
        try:
            db.save_budget(pd.DataFrame(kept, columns=["id", "label", "kind", "amount"]))
        except PortfolioDataError as exc:
            st.error(str(exc))
        else:
            reset_editor("budget")
            flash("Budget saved.")
            st.rerun()
    if dca < 0:
        c3.warning("Expenses exceed income: nothing to invest this month.")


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
