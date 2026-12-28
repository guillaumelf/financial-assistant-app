"""Portfolio Tracker calculations: positions, sleeve performance, allocation, next dynamic DCA.

Conventions (amounts are positive euros, the transaction type gives the direction):

* **Positions** come from instrument-level transactions: ``Opening`` and ``Buy`` add units and
  cost, ``Sell`` removes units and the matching share of the cost (average cost method), a
  ``Fee`` with a quantity removes units (e.g. SCPI fees paid in shares).
* **Value**: market-priced lines = units x latest euro price; manually priced lines = latest
  valuation, plus purchases and credited interest minus sales and fees logged after that
  valuation (a euro fund's interest is added to its balance, not paid out).
* **Cash flows of a sleeve** (performance): ``Buy`` and ``Deposit`` put money in, ``Sell``,
  ``Dividend`` and ``Withdrawal`` take money out (an arbitrage is a sale in one sleeve and a
  purchase in another). ``Opening`` is not a flow (positions held before the log), ``Fee`` and
  ``Interest`` change the value only. Gain = value + money out - money in; the money-weighted
  annual return (XIRR) uses the dated flows and today's value.
* **Next DCA** (the spreadsheet rule): shortfall_i = target_i x V - value_i (negative = above
  target, then left out), only its positive part used, over the
  sleeves of the portfolio. If the total shortfall is below the monthly DCA, every shortfall is
  filled and the rest is spread by target weight; otherwise the DCA goes to the underweight
  sleeves pro rata to their shortfall.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date

import numpy as np
import pandas as pd

INFLOW = {"Buy": 1.0, "Deposit": 1.0, "Sell": -1.0, "Dividend": -1.0, "Withdrawal": -1.0}
UNIT_SIGN = {"Opening": 1.0, "Buy": 1.0, "Sell": -1.0, "Fee": -1.0}
QTY_EPS = 1e-9
# What changes a manually valued line after its last valuation.
VALUE_FLOW = {
    "Buy": 1.0,
    "Deposit": 1.0,
    "Interest": 1.0,
    "Sell": -1.0,
    "Withdrawal": -1.0,
    "Fee": -1.0,
}


def _signs(kinds: pd.Series, mapping: Mapping[str, float]) -> pd.Series:
    """Float sign per transaction type (0 for types outside ``mapping``; safe on empty input)."""
    return pd.Series([mapping.get(k, 0.0) for k in kinds], index=kinds.index, dtype=float)


# ---------------------------------------------------------------- positions
def positions(
    transactions: pd.DataFrame,
    instruments: pd.DataFrame,
    prices: pd.DataFrame,
    valuations: pd.DataFrame,
) -> pd.DataFrame:
    """One row per (account, instrument) held: units, cost, price, value, unrealised gain."""
    tx = transactions[transactions["instrument_id"].notna()].copy()
    tx["instrument_id"] = tx["instrument_id"].astype(int)
    tx = tx.sort_values(["date", "id"])
    is_manual = instruments.set_index("id")["pricing"].eq("manual").to_dict()
    rows: dict[tuple[int, int], dict[str, float]] = {}
    for r in tx.itertuples(index=False):
        sign = UNIT_SIGN.get(r.kind)
        if sign is None:
            continue
        key = (int(r.account_id), int(r.instrument_id))
        pos = rows.setdefault(key, {"units": 0.0, "cost": 0.0})
        qty = float(r.quantity) if pd.notna(r.quantity) else 0.0
        if qty == 0.0 and is_manual.get(int(r.instrument_id)):
            # Manual line without units (e.g. a whole sleeve held as one line): units and
            # cost = net euros invested; a sale takes its amount off, a fee changes nothing.
            if r.kind in ("Opening", "Buy"):
                pos["units"] += float(r.amount)
                pos["cost"] += float(r.amount)
            elif r.kind == "Sell":
                pos["cost"] = max(pos["cost"] - float(r.amount), 0.0)
                pos["units"] = pos["cost"]
            continue
        if r.kind in ("Opening", "Buy"):
            pos["units"] += qty
            pos["cost"] += float(r.amount)
        elif qty > 0 and pos["units"] > QTY_EPS:
            share = min(qty / pos["units"], 1.0)
            pos["cost"] *= 1.0 - share
            pos["units"] = max(pos["units"] - qty, 0.0)
    if not rows:
        return _empty_positions()
    df = pd.DataFrame([{"account_id": a, "instrument_id": i, **v} for (a, i), v in rows.items()])
    info = instruments.set_index("id")
    # A manual line stays listed while it has units or a valuation (checked below).
    df = df[(df["units"] > QTY_EPS) | df["instrument_id"].map(info["pricing"]).eq("manual")]
    df["instrument"] = df["instrument_id"].map(info["name"])
    df["sleeve_id"] = df["instrument_id"].map(info["sleeve_id"]).astype(int)
    df["sleeve"] = df["instrument_id"].map(info["sleeve"])
    df["pricing"] = df["instrument_id"].map(info["pricing"])
    df["ticker"] = df["instrument_id"].map(info["ticker"])
    accounts = transactions.drop_duplicates("account_id").set_index("account_id")
    df["account"] = df["account_id"].map(accounts["account"])
    price = prices.set_index("id") if not prices.empty else pd.DataFrame()
    df["price"] = df["instrument_id"].map(price["price"]) if not price.empty else np.nan
    df["price_date"] = df["instrument_id"].map(price["price_date"]) if not price.empty else None
    df["value"] = df["units"] * df["price"]
    manual = df["pricing"] == "manual"
    for idx in df.index[manual]:
        df.loc[idx, ["value", "price_date"]] = _manual_value(
            int(df.loc[idx, "account_id"]), int(df.loc[idx, "instrument_id"]), tx, valuations
        )
    df = df[~manual | (df["units"] > QTY_EPS) | (df["value"].fillna(0.0) > QTY_EPS)].copy()
    manual = df["pricing"] == "manual"
    units = df["units"].where(df["units"] > QTY_EPS)
    df.loc[manual, "price"] = df.loc[manual, "value"] / units[manual]
    df["gain"] = df["value"] - df["cost"]
    df["gain_pct"] = np.where(df["cost"] > 0, df["gain"] / df["cost"], np.nan)
    return df.reset_index(drop=True)


def _empty_positions() -> pd.DataFrame:
    cols = [
        *("account_id", "instrument_id", "units", "cost", "instrument", "sleeve_id", "sleeve"),
        *("pricing", "ticker", "account", "price", "price_date", "value", "gain", "gain_pct"),
    ]
    return pd.DataFrame(columns=cols)


def _manual_value(
    account_id: int, instrument_id: int, tx: pd.DataFrame, valuations: pd.DataFrame
) -> tuple[float, date | None]:
    """Latest valuation + purchases and interest - sales and fees logged after it (NaN if
    never valued)."""
    vals = valuations[
        (valuations["account_id"] == account_id) & (valuations["instrument_id"] == instrument_id)
    ]
    if vals.empty:
        return float("nan"), None
    last = vals.sort_values("date").iloc[-1]
    later = tx[
        (tx["account_id"] == account_id)
        & (tx["instrument_id"] == instrument_id)
        & (tx["date"] > last["date"])
    ]
    flows = _signs(later["kind"], VALUE_FLOW) * later["amount"].astype(float)
    return float(last["value"]) + float(flows.sum()), last["date"]


# ---------------------------------------------------------------- performance
def xirr(flows: list[tuple[date, float]]) -> float:
    """Annual money-weighted return of dated flows (investor's view: money in < 0, out > 0).

    NaN when it cannot be solved (no sign change, or less than a week of history)."""
    flows = [(d, a) for d, a in flows if a != 0 and math.isfinite(a)]
    if len(flows) < 2 or min(a for _, a in flows) >= 0 or max(a for _, a in flows) <= 0:
        return float("nan")
    start = min(d for d, _ in flows)
    if (max(d for d, _ in flows) - start).days < 7:
        return float("nan")
    t = np.array([(d - start).days / 365.0 for d, _ in flows])
    a = np.array([x for _, x in flows])

    def npv(rate: float) -> float:
        return float(np.sum(a / (1.0 + rate) ** t))

    lo, hi = -0.9999, 10.0
    f_lo, f_hi = npv(lo), npv(hi)
    if f_lo * f_hi > 0:
        return float("nan")
    for _ in range(200):
        mid = (lo + hi) / 2
        f_mid = npv(mid)
        if abs(f_mid) < 1e-7:
            break
        if f_lo * f_mid < 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return mid


def sleeve_performance(
    transactions: pd.DataFrame, values: Mapping[int, float], today: date
) -> pd.DataFrame:
    """Money in / out, gain, total and annual (XIRR) return per sleeve with flows or value."""
    tx = transactions.copy()
    tx["flow"] = _signs(tx["kind"], INFLOW) * tx["amount"].astype(float)
    out = []
    sleeves = set(tx["sleeve_id"].astype(int)) | {int(s) for s in values}
    for sid in sorted(sleeves):
        own = tx[(tx["sleeve_id"] == sid) & (tx["flow"] != 0)]
        value = float(values.get(sid, 0.0))
        money_in = float(own.loc[own["flow"] > 0, "flow"].sum())
        money_out = float(-own.loc[own["flow"] < 0, "flow"].sum())
        dividends = float(own.loc[own["kind"] == "Dividend", "amount"].sum())
        dated = [(d, -f) for d, f in zip(own["date"], own["flow"], strict=True)]
        if value > 0:
            dated.append((today, value))
        gain = value + money_out - money_in
        out.append(
            {
                "sleeve_id": sid,
                "money_in": money_in,
                "money_out": money_out,
                "dividends": dividends,
                "net_invested": money_in - money_out,
                "value": value,
                "gain": gain,
                "total_return": gain / money_in if money_in > 0 else np.nan,
                "annual_return": xirr(dated),
                "first_flow": own["date"].min() if not own.empty else None,
            }
        )
    return pd.DataFrame(out)


def portfolio_flows(transactions: pd.DataFrame, sleeve_ids: set[int]) -> pd.DataFrame:
    """Daily net money put into the given sleeves (internal arbitrages cancel out)."""
    tx = transactions[transactions["sleeve_id"].astype(int).isin(sleeve_ids)].copy()
    tx["flow"] = _signs(tx["kind"], INFLOW) * tx["amount"].astype(float)
    daily = tx.groupby("date")["flow"].sum()
    daily = daily[daily.abs() > 1e-9].sort_index()
    return pd.DataFrame({"date": daily.index, "net_flow": daily.to_numpy()})


# ---------------------------------------------------------------- allocation & DCA
def allocation(sleeves: pd.DataFrame, values: Mapping[int, float]) -> pd.DataFrame:
    """Target vs actual weight of the portfolio sleeves (sleeves with no target and no value
    are left out: a sold line at 0% stays in the history only)."""
    df = sleeves[sleeves["in_portfolio"] == 1][["id", "name", "target", "role", "risk"]].copy()
    df["value"] = df["id"].map(lambda i: float(values.get(int(i), 0.0)))
    df = df[(df["target"] > 0) | (df["value"] > 0.005)]
    total = float(df["value"].sum())
    df["actual"] = df["value"] / total if total > 0 else 0.0
    df["gap"] = df["actual"] - df["target"]
    df["gap_eur"] = df["value"] - df["target"] * total
    return df.reset_index(drop=True)


def next_dca(alloc: pd.DataFrame, monthly: float) -> pd.DataFrame:
    """Split ``monthly`` between the sleeves with the spreadsheet's dynamic rule."""
    df = alloc.copy()
    total = float(df["value"].sum())
    # Signed: positive = below target, negative = above (shown as is); the rule only uses
    # the positive part.
    df["shortfall"] = df["target"] * total - df["value"]
    below = df["shortfall"].clip(lower=0.0)
    gap = float(below.sum())
    monthly = max(float(monthly), 0.0)
    weights = df["target"] / max(float(df["target"].sum()), 1e-12)  # targets may total < 100%
    if gap <= 1e-9:
        df["dca"] = monthly * weights
    elif gap < monthly:
        df["dca"] = below + (monthly - gap) * weights
    else:
        df["dca"] = monthly * below / gap
    df["after"] = (df["value"] + df["dca"]) / (total + df["dca"].sum()) if total > 0 else 0.0
    return df


def fixed_dca(alloc: pd.DataFrame, monthly: float) -> pd.Series:
    """The plain alternative: the DCA split by target weights only."""
    return max(float(monthly), 0.0) * alloc["target"] / max(float(alloc["target"].sum()), 1e-12)
