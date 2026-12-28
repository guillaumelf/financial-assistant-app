"""Everything the Portfolio Tracker pages compute from the database and today's prices."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd
import streamlit as st

from src.portfolio import analytics as an
from src.portfolio.db import PortfolioDB
from src.portfolio.prices import price_table


@dataclass(frozen=True)
class Snapshot:
    today: date
    transactions: pd.DataFrame
    instruments: pd.DataFrame
    sleeves: pd.DataFrame
    prices: pd.DataFrame
    positions: pd.DataFrame
    sleeve_values: dict[int, float]  # sleeve id -> value

    @property
    def portfolio_ids(self) -> set[int]:
        return set(self.sleeves.loc[self.sleeves["in_portfolio"] == 1, "id"].astype(int))

    @property
    def portfolio_value(self) -> float:
        return float(sum(v for s, v in self.sleeve_values.items() if s in self.portfolio_ids))

    @property
    def missing_prices(self) -> pd.DataFrame:
        return self.positions[self.positions["value"].isna()]


def load_snapshot(db: PortfolioDB) -> Snapshot:
    transactions, instruments, sleeves = db.transactions(), db.instruments(), db.sleeves()
    held = set(transactions["instrument_id"].dropna().astype(int))
    with st.spinner("Fetching today's prices (justETF, then Yahoo Finance)…"):
        prices = price_table(instruments[instruments["id"].isin(held)])
    positions = an.positions(transactions, instruments, prices, db.valuations())
    values = positions.groupby("sleeve_id")["value"].sum(min_count=1).fillna(0.0)
    return Snapshot(
        today=date.today(),
        transactions=transactions,
        instruments=instruments,
        sleeves=sleeves,
        prices=prices,
        positions=positions,
        sleeve_values={int(k): float(v) for k, v in values.items()},
    )


def warn_missing_prices(snap: Snapshot) -> None:
    missing = snap.missing_prices
    if not missing.empty:
        st.warning(
            "No price for "
            + ", ".join(sorted(set(missing["instrument"])))
            + ": they count as €0 (check the ISIN / ticker, or add a manual valuation)."
        )
