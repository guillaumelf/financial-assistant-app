"""The portfolio as of today: database rows, today's prices, positions and sleeve values.

Shared by the Portfolio Tracker pages and its agent (no Streamlit in here).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import pandas as pd

from src.portfolio import analytics as an
from src.portfolio.brown_sleeve import load_brown_sleeve_config, map_instruments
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


def _brown_instruments(instruments: pd.DataFrame, sleeves: pd.DataFrame) -> set[int]:
    """Instruments of the Enhanced Brown sleeve mapped to a Brown asset (none if unset)."""
    try:
        cfg = load_brown_sleeve_config()
    except KeyError, ValueError, OSError:
        return set()
    sid = sleeves.loc[sleeves["name"] == cfg.sleeve, "id"]
    if sid.empty:
        return set()
    return set(map_instruments(instruments, int(sid.iloc[0]), cfg.assets).values())


def build_snapshot(
    db: PortfolioDB,
    today: date | None = None,
    prices_of: Callable[[pd.DataFrame], pd.DataFrame] = price_table,
) -> Snapshot:
    """``prices_of``: latest euro prices (justETF / Yahoo) of the held instruments and of
    those the next DCA may buy (active instruments, the Enhanced Brown sleeve's ETFs)."""
    transactions, instruments, sleeves = db.transactions(), db.instruments(), db.sleeves()
    wanted = set(transactions["instrument_id"].dropna().astype(int))
    wanted |= set(sleeves["active_instrument_id"].dropna().astype(int))
    wanted |= _brown_instruments(instruments, sleeves)
    prices = prices_of(instruments[instruments["id"].isin(wanted)])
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
