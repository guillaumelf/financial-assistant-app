"""Transactions: log a trade / flow, browse and delete, manual valuations."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from src.portfolio.db import KINDS, PortfolioDataError, PortfolioDB, Transaction
from src.ui.portfolio.common import EURO, editor_key, flash, get_db, reset_editor, show_flash

KIND_HELP = (
    "Buy / Sell: amount paid or received (fees included), quantity of the instrument "
    "(optional on manually valued lines: euro fund, SCPI, a global sleeve line). "
    "Dividend: income paid out to you (stock dividend, SCPI rent) — counted in the sleeve's "
    "gain. Interest: income credited to the line itself (euro fund, savings account). Fee: "
    "fee taken from the position. Deposit / Withdrawal: savings accounts. Opening: a "
    "position held before the log starts (quantity and total cost), not a cash flow."
)


def _render_form(db: PortfolioDB) -> None:
    st.subheader("➕ Log a transaction")
    accounts, sleeves, instruments = db.accounts(), db.sleeves(), db.instruments()
    if accounts.empty:
        st.info("Add an account in Parameters first.")
        return
    c1, c2, c3 = st.columns(3)
    sleeve_id = c1.selectbox(
        "Sleeve",
        sleeves["id"].astype(int),
        format_func=dict(zip(sleeves["id"], sleeves["name"], strict=True)).get,
        key="pf_tx_sleeve",
    )
    own = instruments[instruments["sleeve_id"] == sleeve_id]
    active = sleeves.set_index("id").loc[sleeve_id, "active_instrument_id"]
    options = [None, *own["id"].astype(int)]
    default = int(active) if pd.notna(active) and int(active) in options else None
    names = dict(zip(own["id"].astype(int), own["name"], strict=True))
    instrument_id = c2.selectbox(
        "Instrument",
        options,
        index=options.index(default),
        format_func=lambda i: "— whole sleeve (no instrument) —" if i is None else names[i],
        key=f"pf_tx_instrument_{sleeve_id}",
    )
    account_id = c3.selectbox(
        "Account",
        accounts["id"].astype(int),
        format_func=dict(zip(accounts["id"], accounts["name"], strict=True)).get,
        key="pf_tx_account",
    )
    with st.form("pf_tx_form", clear_on_submit=True):
        c1, c2, c3, c4 = st.columns(4)
        day = c1.date_input("Date", value=date.today(), format="DD/MM/YYYY")
        kind = c2.selectbox("Type", KINDS, help=KIND_HELP)
        amount = c3.number_input("Amount (€)", min_value=0.0, step=10.0, format="%.2f")
        quantity = c4.number_input(
            "Quantity",
            min_value=0.0,
            step=1.0,
            format="%.6f",
            help="Units bought or sold (leave 0 on a manually valued line)",
        )
        comment = st.text_input("Comment", placeholder="DCA, arbitrage…")
        if st.form_submit_button("💾 Save transaction"):
            tx = Transaction(
                date=day,
                account_id=int(account_id),
                sleeve_id=int(sleeve_id),
                instrument_id=instrument_id,
                kind=kind,
                amount=float(amount),
                quantity=float(quantity) if quantity else None,
                comment=comment.strip(),
            )
            try:
                db.add_transaction(tx)
            except PortfolioDataError as exc:
                st.error(str(exc))
            else:
                flash(f"{kind} of € {amount:,.2f} saved.")
                st.rerun()


def _render_log(db: PortfolioDB) -> None:
    st.subheader("📖 Transaction log")
    tx = db.transactions()
    if tx.empty:
        st.info("No transaction yet.")
        return
    c1, c2, c3, c4 = st.columns(4)
    sleeves = c1.multiselect("Sleeves", sorted(tx["sleeve"].unique()), key="pf_f_sleeve")
    accounts = c2.multiselect("Accounts", sorted(tx["account"].unique()), key="pf_f_account")
    kinds = c3.multiselect("Types", [k for k in KINDS if k in set(tx["kind"])], key="pf_f_kind")
    first, last = tx["date"].min(), tx["date"].max()
    period = c4.date_input(
        "Period", value=(first, last), min_value=first, max_value=last, format="DD/MM/YYYY"
    )
    mask = pd.Series(True, index=tx.index)
    if sleeves:
        mask &= tx["sleeve"].isin(sleeves)
    if accounts:
        mask &= tx["account"].isin(accounts)
    if kinds:
        mask &= tx["kind"].isin(kinds)
    if isinstance(period, tuple) and len(period) == 2:
        mask &= (tx["date"] >= period[0]) & (tx["date"] <= period[1])
    shown = tx[mask].copy()
    shown.insert(0, "delete", False)
    account_names = dict(zip(db.accounts()["name"], db.accounts()["id"].astype(int), strict=True))
    st.caption(
        f"{len(shown)} of {len(tx)} transactions · edit the date, type, account, amount, "
        "quantity or comment in place, or tick rows to delete them."
    )
    edited = st.data_editor(
        shown,
        key=editor_key("log"),
        hide_index=True,
        width="stretch",
        disabled=["sleeve", "instrument", "source"],
        column_order=[
            "delete",
            "date",
            "kind",
            "sleeve",
            "instrument",
            "account",
            "amount",
            "quantity",
            "comment",
            "source",
        ],
        column_config={
            "delete": st.column_config.CheckboxColumn("Delete", width="small"),
            "date": st.column_config.DateColumn("Date", format="DD/MM/YYYY", required=True),
            "kind": st.column_config.SelectboxColumn("Type", options=list(KINDS), required=True),
            "sleeve": "Sleeve",
            "instrument": "Instrument",
            "account": st.column_config.SelectboxColumn(
                "Account", options=list(account_names), required=True
            ),
            "amount": st.column_config.NumberColumn("Amount", min_value=0.0, format=EURO),
            "quantity": st.column_config.NumberColumn("Quantity", format="%.6g"),
            "comment": "Comment",
            "source": "Source",
        },
    )
    ticked = edited.loc[edited["delete"], "id"]
    c1, c2 = st.columns(2)
    if c1.button("💾 Save changes", type="primary"):
        rows = edited[~edited["delete"]].copy()
        rows["account_id"] = rows["account"].map(account_names)
        try:
            n = db.update_transactions(rows)
        except PortfolioDataError as exc:
            st.error(str(exc))
        else:
            reset_editor("log")
            flash(f"{n} transaction(s) updated.")
            st.rerun()
    if c2.button(f"❌ Delete {len(ticked)} transaction(s)", disabled=ticked.empty):
        n = db.delete_transactions(ticked)
        reset_editor("log")
        flash(f"{n} transaction(s) deleted.")
        st.rerun()


def _render_valuations(db: PortfolioDB) -> None:
    st.subheader("🏷️ Manual valuations")
    st.caption("Value of the positions without a Yahoo price (SCPI, euro fund, savings accounts).")
    accounts, instruments = db.accounts(), db.instruments()
    manual = instruments[instruments["pricing"] == "manual"]
    if accounts.empty or manual.empty:
        st.info("Needs an account and an instrument with manual pricing.")
        return
    with st.form("pf_val_form", clear_on_submit=True):
        c1, c2, c3, c4 = st.columns(4)
        day = c1.date_input("Date", value=date.today(), format="DD/MM/YYYY")
        instrument_id = c2.selectbox(
            "Instrument",
            manual["id"].astype(int),
            format_func=dict(zip(manual["id"], manual["name"], strict=True)).get,
        )
        account_id = c3.selectbox(
            "Account",
            accounts["id"].astype(int),
            format_func=dict(zip(accounts["id"], accounts["name"], strict=True)).get,
        )
        value = c4.number_input("Value (€)", min_value=0.0, step=10.0, format="%.2f")
        if st.form_submit_button("💾 Save valuation"):
            try:
                db.set_valuation(day, int(account_id), int(instrument_id), float(value))
            except PortfolioDataError as exc:
                st.error(str(exc))
            else:
                flash("Valuation saved.")
                st.rerun()
    vals = db.valuations()
    if not vals.empty:
        st.dataframe(
            vals[["date", "instrument", "account", "value"]],
            hide_index=True,
            width="stretch",
            column_config={
                "date": st.column_config.DateColumn("Date", format="DD/MM/YYYY"),
                "instrument": "Instrument",
                "account": "Account",
                "value": st.column_config.NumberColumn("Value", format=EURO),
            },
        )


def render() -> None:
    db = get_db()
    show_flash()
    _render_form(db)
    st.divider()
    _render_log(db)
    st.divider()
    _render_valuations(db)
