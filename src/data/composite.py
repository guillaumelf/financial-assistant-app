"""Composite price series built from Yahoo Finance closes (long histories, other currencies).

Some assets have no single Yahoo ticker covering the whole backtest window, or are not quoted
in the investor's currency. A *series spec* (JSON-friendly) describes how to rebuild a daily
total-return level from several tickers:

* ``"SPY"`` — a plain ticker (adjusted closes).
* ``{"blend": {"SPY": 0.5, "VGTSX": 0.5}}`` — weighted daily returns (daily rebalanced), e.g.
  US + international stocks as a world-equity proxy before an ACWI ETF existed.
* ``{"splice": [older, ..., newer]}`` — chained returns: each day uses the newest series that
  already trades, so a UCITS ETF takes over from its proxy as soon as it is listed.
* ``{"convert": spec, "fx": "EURUSD=X"}`` — a foreign-currency level divided by an FX quote
  (``EURUSD=X`` = dollars per euro: a dollar price becomes a euro price, currency risk kept).
* ``{"hedge": spec, "receive": "XEON.DE", "pay": "BIL"}`` — currency-hedged return: the
  hedged-in-dollars daily return plus the short-rate gap between two cash funds (a hedge
  earns the euro rate and pays the dollar rate), e.g. a USD-hedged bond fund made EUR-hedged.

Levels start at 100 on the day before the first known return; missing days (holidays on one
exchange) are forward-filled for at most ``MAX_FFILL_DAYS``. One-day bad ticks (a jump undone
the next day) are dropped from plain tickers before anything is built.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

MAX_FFILL_DAYS = 5
# Bad ticks: a one-day move of more than SPIKE_MOVE fully undone the next day (back within
# SPIKE_REVERT of the previous close), e.g. EURUSD=X 1.27 -> 1.49 -> 1.29 in Dec 2008.
SPIKE_MOVE = 0.08
SPIKE_REVERT = 0.02
KINDS = ("blend", "splice", "convert", "hedge")

SeriesSpec = str | Mapping[str, Any]


class SeriesSpecError(ValueError):
    """Malformed series spec (unknown kind, empty blend, weights not summing to 1...)."""


def _kind(spec: SeriesSpec) -> str:
    if isinstance(spec, str):
        return "ticker"
    kinds = [k for k in KINDS if k in spec]
    if len(kinds) != 1:
        raise SeriesSpecError(f"A series spec needs exactly one of {KINDS}: {dict(spec)}")
    return kinds[0]


def validate_spec(spec: SeriesSpec) -> None:
    """Raise :class:`SeriesSpecError` if ``spec`` (or any part of it) is malformed."""
    kind = _kind(spec)
    if kind == "ticker":
        if not str(spec).strip():
            raise SeriesSpecError("Empty ticker in a series spec")
        return
    if kind == "blend":
        weights = spec["blend"]
        if not weights or not all(isinstance(t, str) for t in weights):
            raise SeriesSpecError("blend: map tickers to weights")
        if abs(sum(float(w) for w in weights.values()) - 1.0) > 1e-9:
            raise SeriesSpecError("blend: weights must sum to 1")
    elif kind == "splice":
        parts = spec["splice"]
        if not isinstance(parts, list) or not parts:
            raise SeriesSpecError("splice: list the series from oldest to newest")
        for part in parts:
            validate_spec(part)
    elif kind == "convert":
        validate_spec(spec["convert"])
        if not isinstance(spec.get("fx"), str):
            raise SeriesSpecError("convert: an 'fx' ticker is required")
    else:  # hedge
        validate_spec(spec["hedge"])
        if not (isinstance(spec.get("receive"), str) and isinstance(spec.get("pay"), str)):
            raise SeriesSpecError("hedge: 'receive' and 'pay' cash tickers are required")


def spec_tickers(spec: SeriesSpec) -> list[str]:
    """Every Yahoo ticker the spec needs (order kept, no duplicates)."""
    kind = _kind(spec)
    if kind == "ticker":
        return [str(spec)]
    if kind == "blend":
        out = list(spec["blend"])
    elif kind == "splice":
        out = [t for part in spec["splice"] for t in spec_tickers(part)]
    elif kind == "convert":
        out = [*spec_tickers(spec["convert"]), spec["fx"]]
    else:
        out = [*spec_tickers(spec["hedge"]), spec["receive"], spec["pay"]]
    return list(dict.fromkeys(out))


def priced_tickers(spec: SeriesSpec) -> list[str]:
    """Tickers whose quote currency is the series' currency (plain, blend and splice legs).
    Empty when the spec converts or hedges currencies: its legs are in other currencies."""
    kind = _kind(spec)
    if kind == "ticker":
        return [str(spec)]
    if kind == "blend":
        return list(spec["blend"])
    if kind == "splice":
        parts = [priced_tickers(p) for p in spec["splice"]]
        if any(not p for p in parts):
            return []
        return list(dict.fromkeys(t for p in parts for t in p))
    return []


def describe(spec: SeriesSpec) -> str:
    """Short human-readable form, e.g. ``"50% SPY + 50% VGTSX → ACWI"``."""
    kind = _kind(spec)
    if kind == "ticker":
        return str(spec)
    if kind == "blend":
        return " + ".join(f"{float(w):.0%} {t}" for t, w in spec["blend"].items())
    if kind == "splice":
        return " → ".join(describe(p) for p in spec["splice"])
    if kind == "convert":
        return f"{describe(spec['convert'])} in {spec['fx']}"
    return f"{describe(spec['hedge'])} hedged ({spec['receive']} − {spec['pay']})"


def drop_spikes(level: pd.Series) -> pd.Series:
    """NaN for isolated bad ticks: a close more than ``SPIKE_MOVE`` away from the previous one
    while the next close is back within ``SPIKE_REVERT`` of it."""
    known = level.dropna()
    prev, nxt = known.shift(1), known.shift(-1)
    spike = ((known / prev - 1.0).abs() > SPIKE_MOVE) & ((nxt / prev - 1.0).abs() < SPIKE_REVERT)
    return level.mask(spike.reindex(level.index, fill_value=False))


def _returns(level: pd.Series) -> pd.Series:
    level = level.ffill(limit=MAX_FFILL_DAYS)
    return level / level.shift(1) - 1.0


def _level(returns: pd.Series, name: str) -> pd.Series:
    """Level (100 the day before the first known return) from daily returns; unknown days
    inside the history count as flat."""
    out = pd.Series(np.nan, index=returns.index, name=name)
    valid = returns.notna().to_numpy()
    if not valid.any():
        return out
    first = int(valid.argmax())
    start = max(first - 1, 0)
    growth = (1.0 + returns.iloc[first:].fillna(0.0)).cumprod() * 100.0
    out.iloc[start] = 100.0
    out.iloc[first:] = growth.to_numpy()
    return out


def build_series(spec: SeriesSpec, closes: pd.DataFrame, name: str | None = None) -> pd.Series:
    """Daily level of ``spec`` on ``closes.index`` (``closes``: one column per ticker, as
    :func:`spec_tickers` lists them; NaN before the series exists)."""
    name = name or describe(spec)
    kind = _kind(spec)
    if kind == "ticker":
        if spec not in closes.columns:
            return pd.Series(np.nan, index=closes.index, name=name)
        return drop_spikes(closes[spec]).ffill(limit=MAX_FFILL_DAYS).rename(name)
    if kind == "blend":
        parts = [float(w) * _returns(build_series(t, closes)) for t, w in spec["blend"].items()]
        return _level(pd.concat(parts, axis=1).sum(axis=1, min_count=len(parts)), name)
    if kind == "splice":
        returns = None
        for part in spec["splice"]:
            r = _returns(build_series(part, closes))
            returns = r if returns is None else r.where(r.notna(), returns)
        return _level(returns, name)
    if kind == "convert":
        level = build_series(spec["convert"], closes)
        fx = build_series(spec["fx"], closes)
        return (level / fx).rename(name)
    hedged = _returns(build_series(spec["hedge"], closes))
    carry = _returns(build_series(spec["receive"], closes)) - _returns(
        build_series(spec["pay"], closes)
    )
    return _level(hedged + carry, name)
