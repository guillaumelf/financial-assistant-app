"""Enhanced Brown Portfolio: Gave-Darcet quadrant-driven ETF allocation, simulated as a grid.

Harry Browne's Permanent Portfolio holds stocks, long bonds, gold and cash in equal parts
whatever the economy does. The "enhanced" version tilts the mix towards the asset classes
favoured by the current macro quadrant (Tab 3's regime, point-in-time) and, above all,
*avoids* the ones it penalises:

* Disinflationary boom -> priority Nasdaq-100 x2, almost no cash, no gold.
* Inflationary boom    -> priority gold / S&P 500 mix, no long bonds.
* Inflationary bust    -> priority world energy / T-bills mix (+ gold), no long bonds.
* Deflationary bust    -> priority long bonds (+ cash), no gold.
* Gold and long bonds are never held at the same time.
* Gold also depends on the real 10-year rate (nominal 10y yield minus CPI inflation): the
  grid tests holding it unconditionally, only while the real rate falls, or only while it
  is low; when gold is filtered out its weight goes to T-bills.

Each quadrant's weights are parameterised (priority share, two-asset mix ratio); every
combination is simulated with monthly rebalancing and the winner (max Calmar ratio:
CAGR / |max drawdown|) gives today's recommended allocation. The selection is in-sample:
the winner's past performance overstates what to expect going forward.

Timing: the quadrant read at a month-end close sets the weights held during the next
month (no look-ahead). Rebalancing costs ``cost_rate`` of the traded amount.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd

from src.analytics.macro_quadrants import (
    X_COL,
    Y_COL,
    Quadrant,
    classify_quadrant,
    compute_ratios,
    load_macro_config,
    ma_window_days,
    resolve_region_proxies,
)
from src.data.fred_client import fetch_fred_series
from src.data.yf_client import download_closes

BROWN_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "brown_portfolio.json"
MONTHS_PER_YEAR = 12
QUADRANTS: tuple[Quadrant, ...] = tuple(Quadrant)
SHORT_NAMES = {
    Quadrant.DISINFLATIONARY_BOOM: "D-Boom",
    Quadrant.INFLATIONARY_BOOM: "I-Boom",
    Quadrant.INFLATIONARY_BUST: "I-Bust",
    Quadrant.DEFLATIONARY_BUST: "D-Bust",
}


class BrownConfigError(ValueError):
    """Invalid ``brown_portfolio.json`` (weights, exclusions, unknown assets)."""


class GoldFilter(StrEnum):
    """When gold may be held, based on the real 10-year rate."""

    NONE = "none"  # gold held whenever the quadrant template says so
    FALLING = "falling"  # only if the real rate is below its level ``lookback_months`` ago
    LOW = "low"  # only if the real rate is below ``threshold_pct``


@dataclass(frozen=True)
class GoldFilterConfig:
    nominal_yield_ticker: str = "^TNX"
    cpi_series: str = "CPIAUCSL"
    cpi_publication_lag_months: int = 1
    variants: tuple[GoldFilter, ...] = (GoldFilter.NONE, GoldFilter.FALLING, GoldFilter.LOW)
    lookback_months: int = 6
    threshold_pct: float = 1.0
    redirect_to: str = "CASH"

    def describe(self, variant: GoldFilter) -> str:
        return {
            GoldFilter.NONE: "gold whenever the quadrant allows it",
            GoldFilter.FALLING: (
                f"gold only while the real 10y rate is lower than {self.lookback_months} "
                "months earlier"
            ),
            GoldFilter.LOW: f"gold only while the real 10y rate is below {self.threshold_pct:g}%",
        }[variant]

    def short(self, variant: GoldFilter) -> str:
        return {
            GoldFilter.NONE: "Gold: always",
            GoldFilter.FALLING: f"Gold: real rate falling ({self.lookback_months}m)",
            GoldFilter.LOW: f"Gold: real rate < {self.threshold_pct:g}%",
        }[variant]


# ---------------------------------------------------------------------------
# Configuration & strategy grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuadrantTemplate:
    priority: tuple[str, ...]  # one asset, or two assets mixed with ``mix_options``
    remainder: dict[str, float]
    avoid: tuple[str, ...] = ()
    mix_options: tuple[float, ...] = (1.0,)

    def weights(self, priority_share: float, mix: float) -> dict[str, float]:
        """Target weights for a priority share and a first-asset share of the priority mix."""
        out: dict[str, float] = {}
        if len(self.priority) == 1:
            out[self.priority[0]] = priority_share
        else:
            first, second = self.priority
            out[first] = priority_share * mix
            out[second] = priority_share * (1.0 - mix)
        rest = 1.0 - priority_share
        for asset, share in self.remainder.items():
            out[asset] = out.get(asset, 0.0) + rest * share
        return out


@dataclass(frozen=True)
class BrownConfig:
    region: str
    benchmark: str
    initial_capital: float
    cost_rate: float
    priority_shares: tuple[float, ...]
    assets: dict[str, str]  # asset key -> Yahoo ticker
    labels: dict[str, str]
    quadrants: dict[Quadrant, QuadrantTemplate]
    classic_brown: dict[str, float]
    mutually_exclusive: tuple[tuple[str, str], ...] = (("GOLD", "LONG_BONDS"),)
    gold_filter: GoldFilterConfig | None = None  # None: gold never filtered (no rate data)

    @property
    def asset_keys(self) -> list[str]:
        return list(self.assets)


def parse_brown_config(raw: Mapping) -> BrownConfig:
    assets = {k: str(v["ticker"]) for k, v in raw["assets"].items()}
    labels = {k: str(v.get("label", v["ticker"])) for k, v in raw["assets"].items()}
    templates: dict[Quadrant, QuadrantTemplate] = {}
    for quadrant in QUADRANTS:
        spec = raw["quadrants"][quadrant.value]
        priority = tuple(spec["priority"])
        if len(priority) not in (1, 2):
            raise BrownConfigError(f"{quadrant.value}: priority must list 1 or 2 assets")
        mix = tuple(
            float(m) for m in spec.get("mix_options", [0.5] if len(priority) == 2 else [1.0])
        )
        remainder = {k: float(v) for k, v in spec["remainder"].items()}
        if abs(sum(remainder.values()) - 1.0) > 1e-9:
            raise BrownConfigError(f"{quadrant.value}: remainder shares must sum to 1")
        templates[quadrant] = QuadrantTemplate(
            priority, remainder, tuple(spec.get("avoid", [])), mix
        )
    cfg = BrownConfig(
        region=str(raw["region"]),
        benchmark=str(raw["benchmark"]),
        initial_capital=float(raw["initial_capital"]),
        cost_rate=float(raw["cost_rate"]),
        priority_shares=tuple(float(s) for s in raw["priority_shares"]),
        assets=assets,
        labels=labels,
        quadrants=templates,
        classic_brown={k: float(v) for k, v in raw["classic_brown"].items()},
        mutually_exclusive=tuple(tuple(pair) for pair in raw.get("mutually_exclusive", [])),
        gold_filter=_parse_gold_filter(raw.get("gold_filter")),
    )
    validate_config(cfg)
    return cfg


def _parse_gold_filter(raw: Mapping | None) -> GoldFilterConfig | None:
    if not raw:
        return None
    try:
        variants = tuple(GoldFilter(v) for v in raw.get("variants", [v.value for v in GoldFilter]))
    except ValueError as exc:
        raise BrownConfigError(f"gold_filter: {exc}") from exc
    return GoldFilterConfig(
        nominal_yield_ticker=str(raw.get("nominal_yield_ticker", "^TNX")),
        cpi_series=str(raw.get("cpi_series", "CPIAUCSL")),
        cpi_publication_lag_months=int(raw.get("cpi_publication_lag_months", 1)),
        variants=variants,
        lookback_months=int(raw.get("lookback_months", 6)),
        threshold_pct=float(raw.get("threshold_pct", 1.0)),
        redirect_to=str(raw.get("redirect_to", "CASH")),
    )


def load_brown_config(path: Path = BROWN_CONFIG_PATH) -> BrownConfig:
    with path.open(encoding="utf-8") as fh:
        return parse_brown_config(json.load(fh))


def validate_config(cfg: BrownConfig) -> None:
    """Every weight set the grid can produce must respect the user's rules."""
    for quadrant, tpl in cfg.quadrants.items():
        used = set(tpl.priority) | set(tpl.remainder)
        unknown = used - set(cfg.assets)
        if unknown:
            raise BrownConfigError(f"{quadrant.value}: unknown assets {sorted(unknown)}")
        clash = used & set(tpl.avoid)
        if clash:
            raise BrownConfigError(
                f"{quadrant.value}: avoided assets are allocated {sorted(clash)}"
            )
        for a, b in cfg.mutually_exclusive:
            if a in used and b in used:
                raise BrownConfigError(f"{quadrant.value}: {a} and {b} cannot be held together")
        if not all(0 < s <= 1 for s in cfg.priority_shares):
            raise BrownConfigError("priority_shares must be in (0, 1]")
        if not all(0 <= m <= 1 for m in tpl.mix_options):
            raise BrownConfigError(f"{quadrant.value}: mix_options must be in [0, 1]")
    gf = cfg.gold_filter
    if gf is not None:
        if "GOLD" not in cfg.assets or gf.redirect_to not in cfg.assets:
            raise BrownConfigError("gold_filter needs GOLD and its redirect_to asset")
        if gf.redirect_to in {x for pair in cfg.mutually_exclusive for x in pair}:
            raise BrownConfigError("gold_filter.redirect_to cannot be an exclusive asset")
        if GoldFilter.NONE not in gf.variants or gf.lookback_months < 1:
            raise BrownConfigError("gold_filter: variants must include 'none', lookback >= 1")


@dataclass(frozen=True)
class StrategySpec:
    """One grid point: (priority share, mix) per quadrant."""

    priority: tuple[float, ...]  # per quadrant, in ``QUADRANTS`` order
    mix: tuple[float, ...]
    gold_filter: GoldFilter = GoldFilter.NONE

    def weights(self, cfg: BrownConfig) -> np.ndarray:
        """Weight matrix ``(quadrant, asset)`` in ``QUADRANTS`` x ``cfg.asset_keys`` order."""
        keys = cfg.asset_keys
        out = np.zeros((len(QUADRANTS), len(keys)))
        for qi, quadrant in enumerate(QUADRANTS):
            for asset, w in (
                cfg.quadrants[quadrant].weights(self.priority[qi], self.mix[qi]).items()
            ):
                out[qi, keys.index(asset)] = w
        return out

    def state_weights(self, cfg: BrownConfig) -> np.ndarray:
        """``(2Q, A)``: rows ``0..Q-1`` = quadrant weights, rows ``Q..2Q-1`` = the same with
        gold moved to the filter's redirect asset (gold filtered out by the real rate)."""
        normal = self.weights(cfg)
        blocked = normal.copy()
        if cfg.gold_filter is not None and "GOLD" in cfg.assets:
            gold = cfg.asset_keys.index("GOLD")
            blocked[:, cfg.asset_keys.index(cfg.gold_filter.redirect_to)] += blocked[:, gold]
            blocked[:, gold] = 0.0
        return np.vstack([normal, blocked])

    def label(self) -> str:
        parts = []
        for qi, quadrant in enumerate(QUADRANTS):
            text = f"{SHORT_NAMES[quadrant]} {self.priority[qi]:.0%}"
            if self.mix[qi] != 1.0:
                text += f" ({self.mix[qi]:.0%}/{1 - self.mix[qi]:.0%})"
            parts.append(text)
        if self.gold_filter is not GoldFilter.NONE:
            parts.append(f"gold filter: {self.gold_filter.value}")
        return " | ".join(parts)


def default_spec_values(cfg: BrownConfig) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Middle grid value per quadrant: used for quadrants never observed in the window."""
    shares = cfg.priority_shares
    priority = tuple(shares[len(shares) // 2] for _ in QUADRANTS)
    mix = tuple(
        cfg.quadrants[q].mix_options[len(cfg.quadrants[q].mix_options) // 2] for q in QUADRANTS
    )
    return priority, mix


def restrict_to_observed(
    specs: Sequence[StrategySpec], cfg: BrownConfig, observed: set[int]
) -> list[StrategySpec]:
    """Drop grid points that only differ in quadrants never observed (identical paths):
    those quadrants keep the middle grid value."""
    d_priority, d_mix = default_spec_values(cfg)
    return [
        s
        for s in specs
        if all(
            qi in observed or (s.priority[qi] == d_priority[qi] and s.mix[qi] == d_mix[qi])
            for qi in range(len(QUADRANTS))
        )
    ]


def strategy_grid(cfg: BrownConfig) -> list[StrategySpec]:
    """Cartesian product of priority shares and mix options (per quadrant) and gold-filter
    variants. Unfiltered strategies come first, so they win exact ties."""
    shares = [cfg.priority_shares] * len(QUADRANTS)
    mixes = [cfg.quadrants[q].mix_options for q in QUADRANTS]
    variants = cfg.gold_filter.variants if cfg.gold_filter else (GoldFilter.NONE,)
    return [
        StrategySpec(tuple(p), tuple(m), f)
        for f in variants
        for p in itertools.product(*shares)
        for m in itertools.product(*mixes)
    ]


# ---------------------------------------------------------------------------
# Point-in-time monthly inputs
# ---------------------------------------------------------------------------


def monthly_regimes(ratios: pd.DataFrame) -> pd.DataFrame:
    """Month-end (X, Y) and quadrant from daily ratios; the last row may be a partial month."""
    xy = ratios[[X_COL, Y_COL]].dropna()
    monthly = xy.groupby(xy.index.to_period("M")).tail(1)
    monthly = monthly.assign(
        quadrant=[
            classify_quadrant(x, y) for x, y in zip(monthly[X_COL], monthly[Y_COL], strict=True)
        ]
    )
    return monthly


def month_end_closes(closes: pd.DataFrame) -> pd.DataFrame:
    """Last available close of each month (actual trading dates), forward-filled per asset."""
    filled = closes.sort_index().ffill()
    return filled.groupby(filled.index.to_period("M")).tail(1)


NOMINAL_COL, CPI_COL, REAL_COL, REAL_PREV_COL = (
    "nominal_10y_pct",
    "cpi_yoy_pct",
    "real_10y_pct",
    "real_10y_prev_pct",
)


def monthly_real_rates(
    nominal_yield: pd.Series, cpi: pd.Series, lag_months: int, lookback_months: int
) -> pd.DataFrame:
    """Point-in-time real 10-year rate per calendar month (``PeriodIndex``).

    ``nominal_yield``: daily 10y yield in % (last close of the month is used, so the current
    month is a partial month). ``cpi``: monthly CPI index (FRED observation dates). The CPI of
    month *m* is published during month *m + lag*, so it only counts from then on; a missing
    print (e.g. a US government shutdown) keeps the last known inflation.
    """
    nominal = nominal_yield.dropna()
    nominal = nominal.groupby(nominal.index.to_period("M")).last()
    cpi_m = cpi.dropna()
    cpi_m.index = pd.DatetimeIndex(cpi_m.index).to_period("M")
    cpi_m = cpi_m.reindex(pd.period_range(cpi_m.index.min(), cpi_m.index.max(), freq="M"))
    yoy = (cpi_m / cpi_m.shift(12) - 1.0) * 100
    yoy.index = yoy.index + lag_months  # month when the print is known
    months = nominal.index
    yoy = yoy.reindex(yoy.index.union(months)).ffill().reindex(months)
    out = pd.DataFrame({NOMINAL_COL: nominal, CPI_COL: yoy})
    out[REAL_COL] = out[NOMINAL_COL] - out[CPI_COL]
    out[REAL_PREV_COL] = out[REAL_COL].shift(lookback_months)
    return out


def gold_blocked(
    rates: pd.DataFrame | None, variant: GoldFilter, gf: GoldFilterConfig | None
) -> np.ndarray:
    """``(T,)`` True where the variant keeps gold out (unknown rate -> gold not filtered)."""
    if rates is None or gf is None or variant is GoldFilter.NONE:
        n = 0 if rates is None else len(rates)
        return np.zeros(n, dtype=bool)
    real = rates[REAL_COL].to_numpy(dtype=float)
    if variant is GoldFilter.FALLING:
        prev = rates[REAL_PREV_COL].to_numpy(dtype=float)
        with np.errstate(invalid="ignore"):
            return np.isfinite(real) & np.isfinite(prev) & (real >= prev)
    with np.errstate(invalid="ignore"):
        return np.isfinite(real) & (real >= gf.threshold_pct)


@dataclass(frozen=True)
class BrownInputs:
    """Aligned monthly inputs: ``closes``, ``regimes`` (and ``rates``) share one index."""

    closes: pd.DataFrame  # columns = asset keys + "BENCHMARK"
    regimes: pd.DataFrame  # X_COL, Y_COL, quadrant
    daily_regime: pd.Series  # latest daily (X, Y, quadrant) for today's recommendation
    proxies: dict[str, str]
    rates: pd.DataFrame | None = None  # nominal 10y, CPI YoY, real 10y (+ lookback value)


def align_inputs(
    asset_closes: pd.DataFrame,
    benchmark_close: pd.Series,
    ratios: pd.DataFrame,
    proxies: dict[str, str],
    rates: pd.DataFrame | None = None,
) -> BrownInputs:
    """Keep months where the regime and every asset price are known (start = first such
    month-end). Months are keyed by calendar month, dated by the asset month-end close.
    ``rates`` (from :func:`monthly_real_rates`, ``PeriodIndex``) is aligned the same way."""
    closes = month_end_closes(
        pd.concat([asset_closes, benchmark_close.rename("BENCHMARK")], axis=1)
    )
    regimes = monthly_regimes(ratios)
    closes.index, regimes.index = closes.index.to_period("M"), regimes.index.to_period("M")
    dates = closes.index.intersection(regimes.index)
    closes, regimes = closes.loc[dates], regimes.loc[dates]
    complete = closes.notna().all(axis=1)
    if not complete.any():
        raise ValueError("No month with every asset price and a known regime")
    first = complete.idxmax()
    closes, regimes = closes.loc[first:], regimes.loc[first:]
    if closes.isna().any().any():
        raise ValueError("Missing asset prices after the start month")
    month_end = month_end_closes(asset_closes).index
    stamp = pd.Series(month_end, index=month_end.to_period("M"))
    periods = closes.index
    if rates is not None:
        rates = rates.reindex(periods)
    closes.index = regimes.index = pd.DatetimeIndex(stamp.reindex(periods).to_numpy())
    if rates is not None:
        rates.index = closes.index
    xy = ratios[[X_COL, Y_COL]].dropna().iloc[-1]
    daily = pd.Series(
        {
            "date": xy.name,
            X_COL: xy[X_COL],
            Y_COL: xy[Y_COL],
            "quadrant": classify_quadrant(xy[X_COL], xy[Y_COL]),
        }
    )
    return BrownInputs(closes, regimes, daily, proxies, rates)


def load_brown_inputs(cfg: BrownConfig) -> BrownInputs:
    """Fetch ETF and regime-proxy closes (cached Yahoo downloads) and align them monthly."""
    macro_cfg = load_macro_config()
    resolved = resolve_region_proxies(cfg.region, macro_cfg)
    ratios = compute_ratios(resolved.closes, ma_window_days(macro_cfg))
    gf = cfg.gold_filter
    extra = [gf.nominal_yield_ticker] if gf else []
    tickers = tuple(dict.fromkeys([*cfg.assets.values(), cfg.benchmark, *extra]))
    raw = download_closes(tickers, "max")
    asset_closes = pd.DataFrame({k: raw[t] for k, t in cfg.assets.items()})
    rates = None
    if gf is not None:
        rates = monthly_real_rates(
            raw[gf.nominal_yield_ticker],
            fetch_fred_series(gf.cpi_series),
            gf.cpi_publication_lag_months,
            gf.lookback_months,
        )
    proxies = dict(resolved.tickers)
    if gf is not None:
        proxies |= {"10y yield": gf.nominal_yield_ticker, "CPI (FRED)": gf.cpi_series}
    return align_inputs(asset_closes, raw[cfg.benchmark], ratios, proxies, rates)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def simulate_weights(
    weights: np.ndarray, regime_idx: np.ndarray, returns: np.ndarray, cost_rate: float
) -> np.ndarray:
    """Vectorised monthly backtest of many strategies.

    ``weights``: ``(S, Q, A)`` target weights per strategy/quadrant/asset.
    ``regime_idx``: ``(T,)`` quadrant index read at month-end ``t`` (``T`` = months).
    ``returns``: ``(T - 1, A)`` asset returns from month-end ``t`` to ``t + 1``.
    Returns the ``(S, T)`` value paths (start = 1). At each month-end the drifted
    portfolio is rebalanced to the regime's targets, paying ``cost_rate`` on turnover
    (the initial purchase from cash included).
    """
    n_strat, _, n_assets = weights.shape
    n_months = len(regime_idx)
    values = np.ones((n_strat, n_months))
    held = np.zeros((n_strat, n_assets))  # drifted weights before rebalancing
    value = np.ones(n_strat)
    for t in range(n_months - 1):
        target = weights[:, regime_idx[t], :]
        turnover = np.abs(target - held).sum(axis=1)
        value = value * (1.0 - cost_rate * turnover)
        growth = 1.0 + returns[t]
        port = target @ growth
        value = value * port
        held = target * growth / port[:, None]
        values[:, t + 1] = value
    if n_months:
        values[:, 0] = 1.0
    return values


def drawdown(values: np.ndarray) -> np.ndarray:
    return values / np.maximum.accumulate(values, axis=-1) - 1.0


def path_metrics(
    values: np.ndarray, dates: pd.DatetimeIndex, cash_returns: np.ndarray
) -> pd.DataFrame:
    """CAGR, volatility, Sharpe (vs cash), max drawdown and Calmar for ``(S, T)`` paths."""
    values = np.atleast_2d(values)
    years = (dates[-1] - dates[0]).days / 365.25
    cagr = values[:, -1] ** (1.0 / years) - 1.0
    monthly = values[:, 1:] / values[:, :-1] - 1.0
    vol = monthly.std(axis=1, ddof=1) * np.sqrt(MONTHS_PER_YEAR)
    excess = monthly - cash_returns[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpe = excess.mean(axis=1) / excess.std(axis=1, ddof=1) * np.sqrt(MONTHS_PER_YEAR)
        max_dd = drawdown(values).min(axis=1)
        calmar = np.where(max_dd < 0, cagr / np.abs(max_dd), np.inf)
    return pd.DataFrame(
        {
            "cagr_pct": cagr * 100,
            "volatility_pct": vol * 100,
            "sharpe": sharpe,
            "max_drawdown_pct": max_dd * 100,
            "calmar": calmar,
            "total_return_pct": (values[:, -1] - 1.0) * 100,
        }
    )


@dataclass
class BrownResult:
    cfg: BrownConfig
    inputs: BrownInputs
    specs: list[StrategySpec]
    metrics: pd.DataFrame  # one row per strategy (+ spec label), sorted by rank
    paths: np.ndarray  # (S, T) value paths, same order as ``specs``
    winner: int  # index into ``specs`` / ``paths``
    benchmark: pd.Series  # S&P 500 buy & hold, value in $
    classic: pd.Series  # classic Brown 25 x 4, rebalanced monthly, value in $
    reference_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    unobserved: list[Quadrant] = field(default_factory=list)  # default weights, not optimised

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.inputs.closes.index)

    def equity(self, index: int | None = None) -> pd.Series:
        i = self.winner if index is None else index
        return pd.Series(
            self.paths[i] * self.cfg.initial_capital, index=self.dates, name="strategy"
        )

    def winner_spec(self) -> StrategySpec:
        return self.specs[self.winner]

    def gold_blocked_path(self, index: int | None = None) -> np.ndarray:
        spec = self.specs[self.winner if index is None else index]
        blocked = gold_blocked(self.inputs.rates, spec.gold_filter, self.cfg.gold_filter)
        return blocked if len(blocked) else np.zeros(len(self.dates), dtype=bool)

    def gold_blocked_now(self) -> bool:
        """Does the winner's gold filter keep gold out today (latest, partial month)?"""
        return bool(self.gold_blocked_path()[-1])

    def winner_weights(self) -> pd.DataFrame:
        """Winner's target weights, quadrant x asset label (fractions)."""
        w = self.winner_spec().weights(self.cfg)
        return pd.DataFrame(
            w,
            index=[q.value for q in QUADRANTS],
            columns=[self.cfg.labels[k] for k in self.cfg.asset_keys],
        )

    def allocation_history(self) -> pd.DataFrame:
        """Target weights of the winner at each month-end (labels as columns)."""
        w = self.winner_spec().state_weights(self.cfg)
        idx = np.array([QUADRANTS.index(Quadrant(q)) for q in self.inputs.regimes["quadrant"]])
        idx = idx + len(QUADRANTS) * self.gold_blocked_path()
        return pd.DataFrame(
            w[idx], index=self.dates, columns=[self.cfg.labels[k] for k in self.cfg.asset_keys]
        )

    def recommendation(self) -> pd.DataFrame:
        """Today's allocation: winner weights for the latest *daily* quadrant."""
        quadrant = Quadrant(self.inputs.daily_regime["quadrant"])
        row = QUADRANTS.index(quadrant) + len(QUADRANTS) * self.gold_blocked_now()
        w = self.winner_spec().state_weights(self.cfg)[row]
        keys = self.cfg.asset_keys
        rows = [
            {"asset": self.cfg.labels[k], "ticker": self.cfg.assets[k], "weight_pct": w[i] * 100}
            for i, k in enumerate(keys)
        ]
        return pd.DataFrame(rows).sort_values("weight_pct", ascending=False, ignore_index=True)


def _rebalanced_path(
    weights: Mapping[str, float], cfg: BrownConfig, returns: np.ndarray, n: int
) -> np.ndarray:
    w = np.array([weights.get(k, 0.0) for k in cfg.asset_keys])
    stacked = np.broadcast_to(w, (1, len(QUADRANTS), len(w)))
    return simulate_weights(
        np.ascontiguousarray(stacked), np.zeros(n, dtype=int), returns, cfg.cost_rate
    )[0]


def run_brown(
    cfg: BrownConfig, inputs: BrownInputs, specs: Sequence[StrategySpec] | None = None
) -> BrownResult:
    """Simulate every grid strategy plus the references, rank by Calmar (then CAGR)."""
    specs = list(specs or strategy_grid(cfg))
    closes = inputs.closes
    asset_prices = closes[cfg.asset_keys].to_numpy(dtype=float)
    returns = asset_prices[1:] / asset_prices[:-1] - 1.0
    regime_idx = np.array([QUADRANTS.index(Quadrant(q)) for q in inputs.regimes["quadrant"]])
    n = len(closes)
    if n < 13:
        raise ValueError("Need at least 13 month-ends of aligned data")

    observed = {int(i) for i in regime_idx[:-1]}  # regimes that actually drove a month
    specs = restrict_to_observed(specs, cfg, observed)
    if inputs.rates is None:
        specs = [s for s in specs if s.gold_filter is GoldFilter.NONE]
    paths = np.empty((len(specs), n))
    for variant in dict.fromkeys(s.gold_filter for s in specs):
        members = [i for i, s in enumerate(specs) if s.gold_filter is variant]
        blocked = gold_blocked(inputs.rates, variant, cfg.gold_filter)
        state = regime_idx + len(QUADRANTS) * (blocked if len(blocked) else 0)
        weights = np.stack([specs[i].state_weights(cfg) for i in members])
        paths[members] = simulate_weights(weights, state, returns, cfg.cost_rate)

    dates = pd.DatetimeIndex(closes.index)
    cash = returns[:, cfg.asset_keys.index("CASH")] if "CASH" in cfg.asset_keys else np.zeros(n - 1)
    metrics = path_metrics(paths, dates, cash)
    metrics.insert(0, "strategy", [s.label() for s in specs])
    order = metrics.sort_values(["calmar", "cagr_pct"], ascending=False, kind="stable").index
    winner = int(order[0])
    metrics = metrics.loc[order].reset_index(names="id")
    metrics.insert(1, "rank", np.arange(1, len(metrics) + 1))

    bench_prices = closes["BENCHMARK"].to_numpy(dtype=float)
    bench = pd.Series(
        bench_prices / bench_prices[0] * cfg.initial_capital, index=dates, name="S&P 500"
    )
    classic_path = _rebalanced_path(cfg.classic_brown, cfg, returns, n)
    classic = pd.Series(classic_path * cfg.initial_capital, index=dates, name="Classic Brown")
    refs = path_metrics(
        np.vstack([paths[winner], bench_prices / bench_prices[0], classic_path]), dates, cash
    )
    refs.index = ["Enhanced Brown (winner)", "S&P 500 (buy & hold)", "Classic Brown 25x4"]
    unobserved = [q for qi, q in enumerate(QUADRANTS) if qi not in observed]
    return BrownResult(cfg, inputs, specs, metrics, paths, winner, bench, classic, refs, unobserved)


def regime_counts(regimes: pd.DataFrame) -> pd.Series:
    """Months spent in each quadrant over the simulation window."""
    counts = pd.Series([Quadrant(q).value for q in regimes["quadrant"]]).value_counts()
    return counts.reindex([q.value for q in QUADRANTS], fill_value=0)
