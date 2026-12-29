"""Backtest of the monthly DCA: fixed split vs the dynamic rule, and wealth projections.

Each backtested sleeve gets a monthly euro return series from a proxy (``backtest`` section of
``config/portfolio_defaults.json``): a Yahoo ticker converted to euros, a constant annual rate
(euro fund, SCPI) or the Enhanced Brown winner of the Brown engine. A sleeve with a ``start``
date (Bitcoin, $MSTR) only receives money from that month; before, the targets are
re-normalised over the other sleeves.

Every month the same amount is invested at the start of the month, never sold:

* **fixed**: split by the target weights;
* **dynamic**: the spreadsheet's rule (``analytics.next_dca``): fill the sleeves below target,
  then spread the rest by target weight.

No tax, fee or spread is charged (both methods buy the same total, so they would cost the
same). Projections bootstrap the winner's monthly time-weighted returns.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src.portfolio.analytics import next_dca, xirr
from src.portfolio.db import DEFAULTS_PATH, load_defaults

Method = Literal["fixed", "dynamic"]
METHODS: tuple[Method, ...] = ("fixed", "dynamic")


@dataclass(frozen=True)
class Proxy:
    sleeve: str
    label: str
    ticker: str | None = None  # Yahoo, converted to euros
    rate: float | None = None  # constant annual return
    brown_zone: str | None = None  # Enhanced Brown winner of that zone
    start: pd.Timestamp | None = None  # first month the sleeve receives money


@dataclass(frozen=True)
class BacktestConfig:
    proxies: tuple[Proxy, ...]
    brown_cost_rate: float = 0.001
    projection_paths: int = 2000

    @property
    def tickers(self) -> tuple[str, ...]:
        return tuple(p.ticker for p in self.proxies if p.ticker)


def parse_backtest_config(raw: Mapping) -> BacktestConfig:
    proxies = []
    for sleeve, spec in raw["sleeves"].items():
        if sleeve.startswith("_"):
            continue
        kinds = [k for k in ("ticker", "rate", "brown_zone") if spec.get(k) is not None]
        if len(kinds) != 1:
            raise ValueError(f"Backtest proxy of {sleeve!r}: give one of ticker / rate / zone")
        start = spec.get("start")
        proxies.append(
            Proxy(
                sleeve=sleeve,
                label=spec.get("label") or str(spec[kinds[0]]),
                ticker=spec.get("ticker"),
                rate=spec.get("rate"),
                brown_zone=spec.get("brown_zone"),
                start=pd.Timestamp(start) if start else None,
            )
        )
    return BacktestConfig(
        tuple(proxies),
        float(raw.get("brown_cost_rate", 0.001)),
        int(raw.get("projection_paths", 2000)),
    )


def load_backtest_config(path: Path = DEFAULTS_PATH) -> BacktestConfig:
    return parse_backtest_config(load_defaults(path)["backtest"])


def to_month_end(series: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """Last value of each calendar month, indexed by the month's last day."""
    out = series.groupby(pd.DatetimeIndex(series.index).to_period("M")).last()
    out.index = out.index.to_timestamp(how="end").normalize()
    return out


def to_eur(levels: pd.Series, eur_per_unit: pd.Series) -> pd.Series:
    """Levels in a foreign currency -> euros, with ``EUR<CCY>=X`` closes (units of the
    currency per euro), forward-filled onto the levels' dates; dates before the first rate
    are dropped."""
    known = eur_per_unit.dropna()
    rate = known.reindex(known.index.union(levels.index)).ffill().reindex(levels.index)
    return (levels / rate).dropna()


def sleeve_returns(
    cfg: BacktestConfig, eur_closes: pd.DataFrame, brown: Mapping[str, pd.Series]
) -> pd.DataFrame:
    """Monthly euro returns per backtested sleeve (NaN before the proxy exists or before the
    sleeve's start). Index: month-ends where at least one proxy has a price."""
    levels = {}
    for p in cfg.proxies:
        if p.ticker and p.ticker in eur_closes:
            levels[p.sleeve] = to_month_end(eur_closes[p.ticker].dropna())
        elif p.brown_zone and p.brown_zone in brown:
            levels[p.sleeve] = to_month_end(brown[p.brown_zone].dropna())
    frame = pd.DataFrame(levels).sort_index()
    rets = frame.pct_change(fill_method=None)
    for p in cfg.proxies:
        if p.rate is not None:
            rets[p.sleeve] = (1 + p.rate) ** (1 / 12) - 1
        if p.sleeve in rets and p.start is not None:
            rets.loc[rets.index < p.start, p.sleeve] = np.nan
    return rets[[p.sleeve for p in cfg.proxies if p.sleeve in rets]].iloc[1:]


def common_start(returns: pd.DataFrame, cfg: BacktestConfig) -> pd.Timestamp:
    """First month every sleeve without a ``start`` date has a return."""
    always = [p.sleeve for p in cfg.proxies if p.start is None and p.sleeve in returns]
    firsts = [returns[s].first_valid_index() for s in always]
    if not firsts or any(f is None for f in firsts):
        raise ValueError("A backtested sleeve has no price history")
    return max(firsts)


@dataclass(frozen=True)
class DcaPath:
    value: pd.Series  # month-end value
    invested: pd.Series  # cumulative money put in (month-end)
    sleeves: pd.DataFrame  # month-end value per sleeve
    twr: pd.Series  # monthly time-weighted returns
    flows: list[tuple[date, float]]  # investor-view flows for XIRR (negative = paid in)


def _split(method: Method, values: pd.Series, targets: pd.Series, amount: float) -> pd.Series:
    if method == "fixed":
        return amount * targets
    alloc = pd.DataFrame({"target": targets, "value": values})
    return next_dca(alloc, amount)["dca"]


def simulate_dca(
    returns: pd.DataFrame,
    targets: Mapping[str, float],
    monthly: float,
    method: Method,
    initial: float = 0.0,
) -> DcaPath:
    """Invest ``monthly`` (plus ``initial`` the first month) at the start of every month of
    ``returns``, split by ``method`` among the sleeves that have a return that month."""
    cols = [c for c in returns.columns if targets.get(c, 0.0) > 0]
    r = returns[cols]
    weights = pd.Series({c: float(targets[c]) for c in cols})
    values = pd.Series(0.0, index=cols)
    out_values, out_invested, out_sleeves, twr, flows = [], [], [], [], []
    invested = 0.0
    for i, (month_end, row) in enumerate(r.iterrows()):
        active = row.notna()
        amount = monthly + (initial if i == 0 else 0.0)
        w = weights[active] / weights[active].sum()
        buy = _split(method, values[active], w, amount).reindex(cols, fill_value=0.0)
        start_value = float(values.sum()) + amount
        values = (values + buy) * (1 + row.fillna(0.0))
        invested += amount
        month_start = (month_end - pd.offsets.MonthBegin(1)).date()
        flows.append((month_start, -amount))
        twr.append(float(values.sum()) / start_value - 1 if start_value > 0 else 0.0)
        out_values.append(float(values.sum()))
        out_invested.append(invested)
        out_sleeves.append(values.copy())
    idx = r.index
    return DcaPath(
        value=pd.Series(out_values, index=idx),
        invested=pd.Series(out_invested, index=idx),
        sleeves=pd.DataFrame(out_sleeves, index=idx),
        twr=pd.Series(twr, index=idx),
        flows=flows,
    )


def path_summary(path: DcaPath) -> dict[str, float]:
    final = float(path.value.iloc[-1])
    invested = float(path.invested.iloc[-1])
    index = (1 + path.twr).cumprod()
    years = len(path.twr) / 12
    return {
        "value": final,
        "invested": invested,
        "gain": final - invested,
        "annual_return": xirr([*path.flows, (path.value.index[-1].date(), final)]),
        "twr_cagr": float(index.iloc[-1] ** (1 / years) - 1) if years > 0 else float("nan"),
        "volatility": float(path.twr.std() * np.sqrt(12)),
        "max_drawdown": float((index / index.cummax() - 1).min()),
    }


def compare(
    returns: pd.DataFrame, targets: Mapping[str, float], monthly: float, initial: float = 0.0
) -> tuple[dict[Method, DcaPath], pd.DataFrame]:
    """Both methods on the same months; summary table indexed by method."""
    paths = {m: simulate_dca(returns, targets, monthly, m, initial) for m in METHODS}
    return paths, pd.DataFrame({m: path_summary(p) for m, p in paths.items()}).T


def compare_by_start(
    returns: pd.DataFrame,
    targets: Mapping[str, float],
    monthly: float,
    starts: list[pd.Timestamp],
    min_months: int = 36,
) -> pd.DataFrame:
    """Robustness: both methods started on each date (to today). One row per start with at
    least ``min_months`` of history."""
    rows = []
    for start in starts:
        window = returns[returns.index >= start]
        if len(window) < min_months:
            continue
        _, table = compare(window, targets, monthly)
        rows.append(
            {
                "start": window.index[0],
                "months": len(window),
                "fixed_value": table.loc["fixed", "value"],
                "dynamic_value": table.loc["dynamic", "value"],
                "fixed_return": table.loc["fixed", "annual_return"],
                "dynamic_return": table.loc["dynamic", "annual_return"],
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["edge"] = df["dynamic_return"] - df["fixed_return"]
    return df


def project(
    monthly_returns: np.ndarray,
    start_value: float,
    monthly: float,
    months: int,
    n_paths: int = 2000,
    inflation: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Wealth projection: ``n_paths`` futures drawn from the historical monthly returns
    (bootstrap, with replacement), the DCA added at the start of every month. Percentiles
    p10 / p50 / p90 and the money invested per month (month 0 = today), in today's euros
    when ``inflation`` > 0."""
    rets = np.asarray(monthly_returns, dtype=float)
    rets = rets[np.isfinite(rets)]
    if rets.size == 0 or months <= 0:
        raise ValueError("No return history to project from")
    rng = np.random.default_rng(seed)
    draws = rng.choice(rets, size=(n_paths, months))
    values = np.empty((n_paths, months + 1))
    values[:, 0] = start_value
    for m in range(months):
        values[:, m + 1] = (values[:, m] + monthly) * (1 + draws[:, m])
    deflator = (1 + inflation) ** (np.arange(months + 1) / 12)
    pct = np.percentile(values, [10, 50, 90], axis=0) / deflator
    invested = start_value + monthly * np.arange(months + 1)
    return pd.DataFrame(
        {"p10": pct[0], "p50": pct[1], "p90": pct[2], "invested": invested},
        index=pd.RangeIndex(months + 1, name="month"),
    )
