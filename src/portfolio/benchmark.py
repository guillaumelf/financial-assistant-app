"""Compare a sleeve with index funds bought and sold with exactly the same money.

Every euro put into the sleeve (purchase) buys the benchmark at that day's close; every euro
taken out (sale, dividend paid out) sells the benchmark for the same amount. The benchmark
funds are accumulating UCITS ETFs quoted in euros on Yahoo Finance, so their dividends are
reinvested like the sleeve's would be if kept.

The sleeve's own value path needs instrument-level holdings: it starts at the first
instrument-level transaction (the holdings snapshot, or the first logged trade) and uses daily
euro closes of each stock.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.portfolio.analytics import INFLOW, UNIT_SIGN, _signs, xirr


@dataclass(frozen=True)
class Benchmark:
    label: str
    ticker: str  # Yahoo, quoted in EUR


BENCHMARKS = (
    Benchmark("S&P 500", "SXR8.DE"),  # iShares Core S&P 500 UCITS ETF (Acc), Xetra, EUR
    Benchmark("MSCI World", "EUNL.DE"),  # iShares Core MSCI World UCITS ETF (Acc), Xetra, EUR
)


def daily_flows(transactions: pd.DataFrame, sleeve_id: int) -> pd.Series:
    """Net money put into the sleeve per day (positive = in)."""
    tx = transactions[transactions["sleeve_id"].astype(int) == sleeve_id]
    flow = _signs(tx["kind"], INFLOW) * tx["amount"].astype(float)
    daily = flow.groupby(pd.to_datetime(tx["date"])).sum()
    return daily[daily.abs() > 1e-9].sort_index()


def shadow_path(flows: pd.Series, closes: pd.Series) -> pd.DataFrame:
    """Daily value of a benchmark bought / sold with ``flows`` (executed at the first close on
    or after each flow date). Columns: value, invested (cumulative net flows)."""
    closes = closes.dropna().sort_index()
    if flows.empty or closes.empty:
        return pd.DataFrame(columns=["value", "invested"])
    after = closes[closes.index >= flows.index.min()]
    closes = after if not after.empty else closes.iloc[-1:]
    pos = closes.index.searchsorted(flows.index)  # first close on/after the flow date
    pos = np.minimum(pos, len(closes) - 1)
    trade_days = closes.index[pos]
    units_added = flows.to_numpy() / closes.to_numpy()[pos]
    units = pd.Series(units_added, index=trade_days).groupby(level=0).sum()
    held = units.reindex(closes.index, fill_value=0.0).cumsum().clip(lower=0.0)
    invested = pd.Series(flows.to_numpy(), index=trade_days).groupby(level=0).sum()
    invested = invested.reindex(closes.index, fill_value=0.0).cumsum()
    return pd.DataFrame({"value": held * closes, "invested": invested})


def sleeve_path(
    transactions: pd.DataFrame, sleeve_id: int, closes: pd.DataFrame, tickers: Mapping[int, str]
) -> pd.Series:
    """Daily value of the sleeve's instrument-level holdings (units x euro close), from the
    first instrument-level transaction; NaN-priced days are forward-filled."""
    tx = transactions[
        (transactions["sleeve_id"].astype(int) == sleeve_id) & transactions["instrument_id"].notna()
    ]
    tx = tx[tx["kind"].isin(UNIT_SIGN) & tx["quantity"].notna()]
    if tx.empty or closes.empty:
        return pd.Series(dtype=float)
    start = pd.Timestamp(min(tx["date"]))
    days = closes.index[closes.index >= start]
    if days.empty:
        return pd.Series(dtype=float)
    value = pd.Series(0.0, index=days)
    for iid, own in tx.groupby(tx["instrument_id"].astype(int)):
        ticker = tickers.get(iid)
        if ticker not in closes.columns:
            continue
        delta = _signs(own["kind"], UNIT_SIGN) * own["quantity"].astype(float)
        units = delta.groupby(pd.to_datetime(own["date"])).sum()
        pos = days.searchsorted(units.index)
        keep = pos < len(days)
        held = (
            pd.Series(units.to_numpy()[keep], index=days[pos[keep]])
            .groupby(level=0)
            .sum()
            .reindex(days, fill_value=0.0)
            .cumsum()
        )
        price = closes[ticker].ffill()  # e.g. US close not in yet on a European morning
        value += held * price.reindex(days).fillna(0.0)
    return value


def summary(flows: pd.Series, final_value: float, today: pd.Timestamp) -> dict[str, float]:
    """Money in / out, gain and money-weighted annual return of a path with these flows."""
    money_in = float(flows[flows > 0].sum())
    money_out = float(-flows[flows < 0].sum())
    dated = [(d.date(), -f) for d, f in flows.items()]
    if final_value > 0:
        dated.append((today.date(), final_value))
    gain = final_value + money_out - money_in
    return {
        "money_in": money_in,
        "money_out": money_out,
        "value": final_value,
        "gain": gain,
        "gain_pct": gain / money_in if money_in > 0 else float("nan"),
        "annual_return": xirr(dated),
    }
