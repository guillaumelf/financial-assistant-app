"""Charles Gave & Didier Darcet 4-quadrant macro regimes from Yahoo Finance market ratios.

Method (``finance.ipynb``, kept strictly):

* Growth axis (X)    = Equities / Oil, as % deviation from its 7-year moving average.
* Inflation axis (Y) = Gold / Bonds,   as % deviation from its 7-year moving average.

Currency rule: every proxy of a region must be quoted in the region's currency. No FX
conversion is ever applied; candidates quoted in another currency are rejected. A candidate
may be a composite series (``src.data.composite``: blend / splice of same-currency tickers),
e.g. US + international stocks before the ACWI ETF existed.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.composite import (
    SeriesSpec,
    build_series,
    describe,
    priced_tickers,
    spec_tickers,
)
from src.data.yf_client import download_closes, fetch_quote_currency

logger = logging.getLogger(__name__)

MACRO_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "macro_proxies.json"
ROLES = ("Equities", "Oil", "Gold", "Bonds")
MAX_FFILL_DAYS = 5  # bridge exchange-holiday gaps between listings


class Quadrant(StrEnum):
    DISINFLATIONARY_BOOM = "Disinflationary Boom"
    INFLATIONARY_BOOM = "Inflationary Boom"
    INFLATIONARY_BUST = "Inflationary Bust"
    DEFLATIONARY_BUST = "Deflationary Bust"


class MacroDataError(Exception):
    """Raised when a region's proxies cannot be resolved or lack history."""


def load_macro_config(path: Path = MACRO_CONFIG_PATH) -> dict:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def ma_window_days(config: dict) -> int:
    return int(config.get("moving_average_years", 7)) * int(
        config.get("trading_days_per_year", 252)
    )


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def classify_quadrant(x_growth: float, y_inflation: float) -> Quadrant:
    """Map (growth, inflation) deviations to a quadrant; zero counts as positive (notebook)."""
    if not (np.isfinite(x_growth) and np.isfinite(y_inflation)):
        raise ValueError("Quadrant coordinates must be finite")
    if x_growth >= 0:
        return Quadrant.INFLATIONARY_BOOM if y_inflation >= 0 else Quadrant.DISINFLATIONARY_BOOM
    return Quadrant.INFLATIONARY_BUST if y_inflation >= 0 else Quadrant.DEFLATIONARY_BUST


# ---------------------------------------------------------------------------
# Proxy resolution (single-currency rule)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedProxies:
    region: str
    currency: str
    tickers: dict[str, str]  # role -> ticker (or composite series description)
    closes: pd.DataFrame  # columns = ROLES, aligned daily closes
    rejected: dict[str, str] = field(default_factory=dict)  # proxy -> reason


def resolve_region_proxies(
    region: str,
    config: dict | None = None,
    *,
    currency_lookup: Callable[[str], str | None] = fetch_quote_currency,
    closes_loader: Callable[[tuple[str, ...], str], pd.DataFrame] = download_closes,
) -> ResolvedProxies:
    """Pick, for each role, the first candidate (ticker or composite series) quoted in the
    region currency with enough history (>= MA window + 1 year). Raise
    :class:`MacroDataError` if a role has none."""
    config = config or load_macro_config()
    try:
        spec = config["regions"][region]
    except KeyError as exc:
        raise MacroDataError(f"Unknown region {region!r}") from exc
    currency = str(spec["currency"]).upper()
    min_rows = ma_window_days(config) + int(config.get("trading_days_per_year", 252))

    candidates = {role: list(spec["proxies"][role]) for role in ROLES}
    all_tickers = tuple(
        dict.fromkeys(t for specs in candidates.values() for s in specs for t in spec_tickers(s))
    )
    raw = closes_loader(all_tickers, "max")

    chosen: dict[str, str] = {}
    series: dict[str, pd.Series] = {}
    rejected: dict[str, str] = {}
    for role, specs in candidates.items():
        for proxy in specs:
            name = describe(proxy)
            reason = _currency_mismatch(proxy, currency, currency_lookup)
            if reason:
                rejected[name] = reason
                continue
            built = build_series(proxy, raw, name)
            n_rows = int(built.notna().sum())
            if n_rows < min_rows:
                rejected[name] = f"only {n_rows} daily closes (< {min_rows})"
                continue
            chosen[role], series[role] = name, built
            break
        else:
            names = [describe(p) for p in specs]
            raise MacroDataError(
                f"{region}: no valid {role} proxy among {names} "
                f"({'; '.join(f'{n}: {rejected.get(n)}' for n in names)})"
            )

    closes = pd.DataFrame({role: series[role] for role in ROLES})
    closes = closes.ffill(limit=MAX_FFILL_DAYS).dropna()
    closes = closes.where(closes > 0).dropna()  # ratios are undefined for non-positive prices
    if len(closes) < min_rows:
        raise MacroDataError(f"{region}: only {len(closes)} aligned rows after cleaning")
    for ticker, reason in rejected.items():
        logger.info("%s proxy %s rejected: %s", region, ticker, reason)
    return ResolvedProxies(region, currency, chosen, closes, rejected)


def _currency_mismatch(
    proxy: SeriesSpec, currency: str, currency_lookup: Callable[[str], str | None]
) -> str | None:
    """Why ``proxy`` breaks the single-currency rule (``None`` if it does not): every leg
    must be quoted in the region currency; FX conversion and hedging are not allowed."""
    priced = priced_tickers(proxy)
    if not priced:
        return "converts or hedges currencies: not allowed in a regime proxy"
    for ticker in priced:
        quote_ccy = currency_lookup(ticker)
        if quote_ccy != currency:
            return f"{ticker} quoted in {quote_ccy or 'unknown currency'}, need {currency}"
    return None


# ---------------------------------------------------------------------------
# Ratios & trajectory
# ---------------------------------------------------------------------------

GROWTH_RATIO = "Equities / Oil"
INFLATION_RATIO = "Gold / Bonds"
GROWTH_MA = "Equities / Oil MA"
INFLATION_MA = "Gold / Bonds MA"
X_COL = "Growth (X, % vs MA)"
Y_COL = "Inflation (Y, % vs MA)"


def compute_ratios(closes: pd.DataFrame, window: int) -> pd.DataFrame:
    """Ratios, their moving averages and % deviations (X, Y). Rows before the first full MA
    window have NaN deviations."""
    out = pd.DataFrame(index=closes.index)
    out[GROWTH_RATIO] = closes["Equities"] / closes["Oil"]
    out[INFLATION_RATIO] = closes["Gold"] / closes["Bonds"]
    out[GROWTH_MA] = out[GROWTH_RATIO].rolling(window=window).mean()
    out[INFLATION_MA] = out[INFLATION_RATIO].rolling(window=window).mean()
    out[X_COL] = (out[GROWTH_RATIO] / out[GROWTH_MA] - 1) * 100
    out[Y_COL] = (out[INFLATION_RATIO] / out[INFLATION_MA] - 1) * 100
    return out


def monthly_trail(ratios: pd.DataFrame, months: int = 24) -> pd.DataFrame:
    """Month-end (X, Y) points for the last ``months`` months; the last point is the latest
    available day (current, possibly partial, month). Adds the quadrant of each point."""
    xy = ratios[[X_COL, Y_COL]].dropna()
    if xy.empty:
        return pd.DataFrame(columns=[X_COL, Y_COL, "Quadrant"])
    monthly = xy.resample("ME").last().dropna().tail(months)
    monthly["Quadrant"] = [
        classify_quadrant(x, y).value for x, y in zip(monthly[X_COL], monthly[Y_COL], strict=True)
    ]
    return monthly


def months_in_current_regime(trail: pd.DataFrame) -> int:
    """Number of consecutive trailing monthly points in the latest quadrant."""
    if trail.empty:
        return 0
    quadrants = trail["Quadrant"].tolist()
    count = 0
    for q in reversed(quadrants):
        if q != quadrants[-1]:
            break
        count += 1
    return count


@dataclass(frozen=True)
class MacroRegime:
    region: str
    currency: str
    as_of: pd.Timestamp
    quadrant: Quadrant
    x_growth: float
    y_inflation: float
    x_change_3m: float  # change in X over ~63 trading days (percentage points)
    y_change_3m: float
    months_in_regime: int
    previous_quadrant: Quadrant | None
    favored_assets: list[str]
    proxies: dict[str, str]
    ratios: pd.DataFrame = field(repr=False)
    trail: pd.DataFrame = field(repr=False)

    def summary(self) -> dict[str, object]:
        """Compact, JSON-friendly view (used by the UI card and the LLM agent)."""
        return {
            "region": self.region,
            "currency": self.currency,
            "as_of": self.as_of.date().isoformat(),
            "current_regime": self.quadrant.value,
            "growth_axis_pct_vs_7y_ma": round(self.x_growth, 2),
            "inflation_axis_pct_vs_7y_ma": round(self.y_inflation, 2),
            "growth_axis_change_3m_pp": round(self.x_change_3m, 2),
            "inflation_axis_change_3m_pp": round(self.y_change_3m, 2),
            "months_in_current_regime": self.months_in_regime,
            "previous_regime": self.previous_quadrant.value if self.previous_quadrant else None,
            "favored_assets": self.favored_assets,
            "proxies": self.proxies,
        }


def compute_regime(
    resolved: ResolvedProxies, config: dict | None = None, trail_months: int = 24
) -> MacroRegime:
    config = config or load_macro_config()
    ratios = compute_ratios(resolved.closes, ma_window_days(config))
    xy = ratios[[X_COL, Y_COL]].dropna()
    if xy.empty:
        raise MacroDataError(f"{resolved.region}: not enough history for the moving average")
    x, y = float(xy[X_COL].iloc[-1]), float(xy[Y_COL].iloc[-1])
    lag = min(63, len(xy) - 1)
    quadrant = classify_quadrant(x, y)

    trail = monthly_trail(ratios, trail_months)
    in_regime = months_in_current_regime(trail)
    previous = None
    if len(trail) > in_regime:
        previous = Quadrant(trail["Quadrant"].iloc[-in_regime - 1])

    favored = config.get("quadrants", {}).get(quadrant.value, {}).get("favored_assets", [])
    return MacroRegime(
        region=resolved.region,
        currency=resolved.currency,
        as_of=xy.index[-1],
        quadrant=quadrant,
        x_growth=x,
        y_inflation=y,
        x_change_3m=float(x - xy[X_COL].iloc[-1 - lag]),
        y_change_3m=float(y - xy[Y_COL].iloc[-1 - lag]),
        months_in_regime=in_regime,
        previous_quadrant=previous,
        favored_assets=list(favored),
        proxies=dict(resolved.tickers),
        ratios=ratios,
        trail=trail,
    )


def get_macro_regime(region: str, trail_months: int = 24) -> MacroRegime:
    """Fetch proxies (cached) and compute the current regime for ``region``."""
    config = load_macro_config()
    return compute_regime(resolve_region_proxies(region, config), config, trail_months)


def available_regions(config: dict | None = None) -> list[str]:
    return list((config or load_macro_config())["regions"])
