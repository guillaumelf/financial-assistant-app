"""The portfolio as of today: database rows, today's prices, positions and sleeve values.

Shared by the Portfolio Tracker pages and its agent (no Streamlit in here).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import pandas as pd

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


def build_snapshot(
    db: PortfolioDB,
    today: date | None = None,
    prices_of: Callable[[pd.DataFrame], pd.DataFrame] = price_table,
) -> Snapshot:
    """``prices_of``: latest euro prices of the held instruments (justETF / Yahoo)."""
    transactions, instruments, sleeves = db.transactions(), db.instruments(), db.sleeves()
    held = set(transactions["instrument_id"].dropna().astype(int))
    prices = prices_of(instruments[instruments["id"].isin(held)])
    positions = an.positions(transactions, instruments, prices, db.valuations())
    values = positions.groupby("sleeve_id")["value"].sum(min_count=1).fillna(0.0)
    return Snapshot(
        today=today or date.today(),
        transactions=transactions,
        instruments=instruments,
        sleeves=sleeves,
        prices=prices,
        positions=positions,
        sleeve_values={int(k): float(v) for k, v in values.items()},
    )
