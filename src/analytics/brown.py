"""Enhanced Brown Portfolio: Gave-Darcet quadrant-driven ETF allocation, simulated as a grid.

Harry Browne's Permanent Portfolio holds stocks, long bonds, gold and cash in equal parts
whatever the economy does. The "enhanced" version tilts the mix towards the asset classes
favoured by the current macro quadrant (the Macro Quadrants tab's regime, point-in-time)
and, above all, *avoids* the ones it penalises:

* Disinflationary boom -> priority Nasdaq-100 x2, almost no cash, no gold.
* Inflationary boom    -> priority gold / equities mix (equities = S&P 500 and/or
  up to 10% of the portfolio in Nasdaq-100 x2 taken from the S&P 500, tested by
  the grid), no long bonds.
* Inflationary bust    -> priority world energy / T-bills mix (+ gold), no long bonds.
* Deflationary bust    -> priority long bonds (+ cash), no gold.
* Never less than 5% on a held asset: smaller lines are redistributed pro rata.
* Gold and long bonds are never held at the same time.
* Target weights are rounded to multiples of 5% (largest remainder), easy to apply.
* Gold rules tested by the grid (the backtest decides, not a conviction): an optional
  **trend filter** (no gold while it trades below its 10-month moving average, read at the
  month-end) and an optional **cap** on gold's weight; the weight taken from gold goes to the
  other held assets pro rata.

Two zones share the method (``config/brown_portfolio.json``): **United States** (US ETFs in
dollars, US regime) and **Global (EUR)** (UCITS ETFs in euros — world equities, world
government bonds hedged in euros, gold, world energy, euro cash — Global regime, no
leveraged sleeve). Assets younger than the backtest are spliced onto long-history proxies
(``src.data.composite``): dollar proxies converted at EUR/USD, a dollar-hedged bond proxy made
euro-hedged with the short-rate gap.

Each quadrant has a *priority* sleeve and a *remainder* sleeve (fixed relative weights);
the strategies differ by:

* weighting: **fixed** priority share per quadrant, or **dynamic** — the share grows from a
  minimum near the axes to a maximum deep in the quadrant's corner (from the X/Y coordinates);
* the split of two-asset priorities (gold/equities, energy/T-bills);
* the inflationary-boom Nasdaq-100 x2 weight (0/5/10% of the portfolio, from the S&P 500);
* the rebalancing rule: every month, every 3 months, once a year or on quadrant change.

Realistic frictions for a French taxable account (CTO): ``cost_rate`` of every traded amount,
and the flat tax ``tax_rate`` on realised capital gains only (accumulating ETFs: dividends
are reinvested inside the fund, so nothing is taxed until a sale)
(net of carried-forward losses). Values are *liquidation values*: what is left after selling
everything and paying the tax on unrealised gains — so buy & hold and active strategies
compare fairly. The winner (max Calmar ratio: CAGR / |max drawdown|, or max CAGR if
the user prefers raw return) gives today's
recommended allocation. The selection is in-sample: its past performance overstates what to
expect going forward.

Timing: the regime read at a month-end close sets the targets held during the next month
(no look-ahead); trades only happen on the strategy's rebalancing dates.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import logging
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
from src.data.composite import SeriesSpec, SeriesSpecError, build_series, spec_tickers
from src.data.composite import validate_spec as validate_series_spec
from src.data.fred_client import FredError, fetch_fred_series
from src.data.yf_client import download_closes

log = logging.getLogger(__name__)

BROWN_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "brown_portfolio.json"
MONTHS_PER_YEAR = 12
CURRENCY_SYMBOLS = {"USD": "$", "EUR": "€"}
BENCHMARK_COL = "BENCHMARK"
TREND_COL = "gold_trend_up"  # regimes column: gold at or above its moving average
SIM_CHUNK = 4000  # strategies simulated at once (bounds memory)
WINNER_NAME = "Enhanced Brown (winner)"
CLASSIC_NAME = "Classic Brown 25x4"
QUADRANTS: tuple[Quadrant, ...] = tuple(Quadrant)
SHORT_NAMES = {
    Quadrant.DISINFLATIONARY_BOOM: "D-Boom",
    Quadrant.INFLATIONARY_BOOM: "I-Boom",
    Quadrant.INFLATIONARY_BUST: "I-Bust",
    Quadrant.DEFLATIONARY_BUST: "D-Bust",
}


class BrownConfigError(ValueError):
    """Invalid ``brown_portfolio.json`` (weights, exclusions, unknown assets)."""


class Rebalance(StrEnum):
    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    YEARLY = "yearly"
    ON_CHANGE = "on_change"
    TARGET_MOVE_5 = "target_move_5"
    TARGET_MOVE_10 = "target_move_10"

    @property
    def label(self) -> str:
        return {
            "monthly": "Every month",
            "quarterly": "Every 3 months",
            "yearly": "Once a year",
            "on_change": "On quadrant change",
            "target_move_5": "When a target moves ≥ 5 pts",
            "target_move_10": "When a target moves ≥ 10 pts",
        }[self.value]

    @property
    def threshold(self) -> float | None:
        """Target-move rules: trade once a target weight has moved by at least this (portfolio
        share) since the last trade; ``None`` for calendar / quadrant rules."""
        return {"target_move_5": 0.05, "target_move_10": 0.10}.get(self.value)


class Objective(StrEnum):
    """What the winner maximises."""

    CALMAR = "calmar"
    CAGR = "cagr"

    @property
    def label(self) -> str:
        return {
            "calmar": "Calmar ratio (return / max drawdown)",
            "cagr": "CAGR (highest return)",
        }[self.value]

    @property
    def sort_columns(self) -> list[str]:
        """Ranking keys, the other metric breaking ties."""
        return ["calmar", "cagr_pct"] if self is Objective.CALMAR else ["cagr_pct", "calmar"]


def _objective(value: object) -> Objective:
    try:
        return Objective(str(value).lower())
    except ValueError:
        raise BrownConfigError(
            f"objective must be one of {', '.join(o.value for o in Objective)}, got {value!r}"
        ) from None


class Weighting(StrEnum):
    FIXED = "fixed"
    DYNAMIC = "dynamic"

    @property
    def label(self) -> str:
        return {"fixed": "Fixed per quadrant", "dynamic": "Driven by coordinates"}[self.value]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuadrantTemplate:
    priority: tuple[str, ...]  # one asset, or two assets mixed with ``mix_options``
    remainder: dict[str, float]
    avoid: tuple[str, ...] = ()
    mix_options: tuple[float, ...] = (1.0,)
    split: tuple[str, str] | None = None  # (asset, alternative): weight moved asset -> alt
    split_options: tuple[float, ...] = (0.0,)  # portfolio weight given to the alternative

    @property
    def variants(self) -> list[tuple[float, float]]:
        """Every (mix, split) combination the grid tests for this quadrant."""
        return list(itertools.product(self.mix_options, self.split_options))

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

    def poles(self, mix: float, keys: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """``(P, R)`` with ``weights = share * P + (1 - share) * R`` (linear in the share)."""
        keys = list(keys)
        p, r = np.zeros(len(keys)), np.zeros(len(keys))
        if len(self.priority) == 1:
            p[keys.index(self.priority[0])] = 1.0
        else:
            p[keys.index(self.priority[0])] = mix
            p[keys.index(self.priority[1])] = 1.0 - mix
        for asset, share in self.remainder.items():
            r[keys.index(asset)] += share
        return p, r


@dataclass(frozen=True)
class DynamicConfig:
    min_shares: tuple[float, ...]
    max_shares: tuple[float, ...]
    scales_pct: tuple[float, ...]


@dataclass(frozen=True)
class GoldRules:
    """Gold options crossed with the grid: trend filter off/on, weight caps (1 = no cap)."""

    asset: str = "GOLD"
    trend_months: int = 10
    filters: tuple[bool, ...] = (False,)
    caps: tuple[float, ...] = (1.0,)

    @property
    def variants(self) -> list[tuple[bool, float]]:
        return list(itertools.product(self.filters, self.caps))


@dataclass(frozen=True)
class BrownConfig:
    region: str  # Macro Quadrants region whose regime drives the allocation
    benchmark: str  # ticker shown for the buy & hold reference
    initial_capital: float
    cost_rate: float  # share of every traded amount (brokerage + FX + spread)
    tax_rate: float  # French flat tax (PFU) on realised gains (accumulating ETFs)
    priority_shares: tuple[float, ...]
    assets: dict[str, str]  # asset key -> Yahoo ticker
    labels: dict[str, str]
    quadrants: dict[Quadrant, QuadrantTemplate]
    classic_brown: dict[str, float]
    rebalancing: tuple[Rebalance, ...] = (Rebalance.MONTHLY,)
    classic_rebalancing: Rebalance = Rebalance.YEARLY
    dynamic: DynamicConfig | None = None
    inflation_series: str | None = None  # FRED CPI series id (display only)
    mutually_exclusive: tuple[tuple[str, str], ...] = (("GOLD", "LONG_BONDS"),)
    min_weight: float = 0.0  # a held asset never weighs less (dropped and redistributed)
    weight_step: float = 0.0  # targets rounded to multiples of this (0 = exact weights)
    zone: str = "United States"
    currency: str = "USD"
    benchmark_label: str = "S&P 500"
    inflation_label: str = "US inflation (CPI)"
    # Backtest series per asset key (+ BENCHMARK_COL): a ticker or a composite spec.
    series: dict[str, SeriesSpec] = field(default_factory=dict)
    gold: GoldRules = field(default_factory=GoldRules)
    objective: Objective = Objective.CALMAR  # default winner criterion (UI can change)

    @property
    def asset_keys(self) -> list[str]:
        return list(self.assets)

    @property
    def symbol(self) -> str:
        """Currency symbol for amounts ($, €)."""
        return CURRENCY_SYMBOLS.get(self.currency, f"{self.currency} ")

    @property
    def benchmark_name(self) -> str:
        return f"{self.benchmark_label} (buy & hold)"

    def series_of(self, key: str) -> SeriesSpec:
        """Backtest series of an asset key (or ``BENCHMARK_COL``)."""
        default = self.benchmark if key == BENCHMARK_COL else self.assets[key]
        return self.series.get(key, default)


def zone_names(raw: Mapping) -> list[str]:
    """Zones of a raw config, the default one first."""
    names = list(raw["zones"])
    default = raw.get("default_zone", names[0])
    return [default, *(z for z in names if z != default)]


def parse_brown_config(raw: Mapping, zone: str | None = None) -> BrownConfig:
    """Shared settings merged with one zone's assets and quadrant templates (default zone if
    ``zone`` is None)."""
    zone = zone or zone_names(raw)[0]
    try:
        zone_raw = raw["zones"][zone]
    except KeyError as exc:
        raise BrownConfigError(f"Unknown zone {zone!r}") from exc
    raw = {k: v for k, v in raw.items() if k != "zones"} | dict(zone_raw)
    assets = {k: str(v["ticker"]) for k, v in raw["assets"].items()}
    series: dict[str, SeriesSpec] = {
        k: v["history"] for k, v in raw["assets"].items() if "history" in v
    }
    bench = raw["benchmark"]
    if "asset" in bench:
        if bench["asset"] not in assets:
            raise BrownConfigError(f"benchmark: unknown asset {bench['asset']!r}")
        benchmark = assets[bench["asset"]]
        series[BENCHMARK_COL] = raw["assets"][bench["asset"]].get("history", benchmark)
    else:
        benchmark = str(bench["ticker"])
        if "history" in bench:
            series[BENCHMARK_COL] = bench["history"]
    inflation = raw.get("inflation") or {}
    gold_raw = raw.get("gold_rules") or {}
    gold = GoldRules(
        asset=str(gold_raw.get("asset", "GOLD")),
        trend_months=int(gold_raw.get("trend_months", 10)),
        filters=tuple(bool(f) for f in gold_raw.get("trend_filter", [False])),
        caps=tuple(float(c) for c in gold_raw.get("caps", [1.0])),
    )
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
        split_raw = spec.get("split")
        split = (str(split_raw["asset"]), str(split_raw["into"])) if split_raw else None
        split_options = (
            tuple(float(s) for s in split_raw.get("options", [0.0])) if split_raw else (0.0,)
        )
        templates[quadrant] = QuadrantTemplate(
            priority, remainder, tuple(spec.get("avoid", [])), mix, split, split_options
        )
    try:
        rebalancing = tuple(Rebalance(r) for r in raw.get("rebalancing", ["monthly"]))
        classic_rebalancing = Rebalance(raw.get("classic_brown_rebalancing", "yearly"))
    except ValueError as exc:
        raise BrownConfigError(f"rebalancing: {exc}") from exc
    dyn = raw.get("dynamic")
    dynamic = (
        DynamicConfig(
            tuple(float(s) for s in dyn["min_shares"]),
            tuple(float(s) for s in dyn["max_shares"]),
            tuple(float(s) for s in dyn["scales_pct"]),
        )
        if dyn
        else None
    )
    cfg = BrownConfig(
        region=str(raw["region"]),
        benchmark=benchmark,
        initial_capital=float(raw["initial_capital"]),
        cost_rate=float(raw["cost_rate"]),
        tax_rate=float(raw.get("tax_rate", 0.0)),
        priority_shares=tuple(float(s) for s in raw["priority_shares"]),
        assets=assets,
        labels=labels,
        quadrants=templates,
        classic_brown={k: float(v) for k, v in raw["classic_brown"].items()},
        rebalancing=rebalancing,
        classic_rebalancing=classic_rebalancing,
        dynamic=dynamic,
        inflation_series=inflation.get("series"),
        mutually_exclusive=tuple(tuple(pair) for pair in raw.get("mutually_exclusive", [])),
        min_weight=float(raw.get("min_weight", 0.0)),
        weight_step=float(raw.get("weight_step", 0.0)),
        zone=zone,
        currency=str(raw.get("currency", "USD")).upper(),
        benchmark_label=str(bench.get("label", benchmark)),
        inflation_label=str(inflation.get("label", "Inflation")),
        series=series,
        gold=gold,
        objective=_objective(raw.get("objective", "calmar")),
    )
    validate_config(cfg)
    return cfg


def _read_raw(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def load_brown_config(zone: str | None = None, path: Path = BROWN_CONFIG_PATH) -> BrownConfig:
    return parse_brown_config(_read_raw(path), zone)


def available_zones(path: Path = BROWN_CONFIG_PATH) -> list[str]:
    return zone_names(_read_raw(path))


def validate_config(cfg: BrownConfig) -> None:
    """Every weight set the grid can produce must respect the user's rules."""
    for quadrant, tpl in cfg.quadrants.items():
        used = set(tpl.priority) | set(tpl.remainder)
        if tpl.split is not None:
            if tpl.split[0] not in used:
                raise BrownConfigError(f"{quadrant.value}: split asset {tpl.split[0]} not held")
            if not all(0 <= s < 1 for s in tpl.split_options):
                raise BrownConfigError(f"{quadrant.value}: split weights must be in [0, 1)")
            if any(tpl.split_options):
                used.add(tpl.split[1])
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
        if not all(0 <= m <= 1 for m in tpl.mix_options):
            raise BrownConfigError(f"{quadrant.value}: mix_options must be in [0, 1]")
    if not all(0 < s < 1 for s in cfg.priority_shares):
        raise BrownConfigError("priority_shares must be in (0, 1): never 100% in one sleeve")
    if not 0 <= cfg.min_weight < 0.5:
        raise BrownConfigError("min_weight must be in [0, 0.5)")
    step = cfg.weight_step
    if step < 0 or (step > 0 and abs(1.0 / step - round(1.0 / step)) > 1e-9):
        raise BrownConfigError("weight_step must divide 100% (e.g. 0.05)")
    if step > cfg.min_weight + 1e-12 and cfg.min_weight > 0:
        raise BrownConfigError("weight_step cannot exceed min_weight")
    gold = cfg.gold
    if not gold.filters or not gold.caps:
        raise BrownConfigError("gold_rules: trend_filter and caps need at least one value")
    if not all(cfg.min_weight <= c <= 1 for c in gold.caps):
        raise BrownConfigError("gold_rules: caps must be in [min_weight, 1]")
    if step > 0 and not all(abs(c / step - round(c / step)) < 1e-9 for c in gold.caps):
        raise BrownConfigError("gold_rules: caps must be multiples of weight_step")
    if gold.trend_months < 2:
        raise BrownConfigError("gold_rules: trend_months must be at least 2")
    for key, spec in cfg.series.items():
        try:
            validate_series_spec(spec)
        except SeriesSpecError as exc:
            raise BrownConfigError(f"{key} history: {exc}") from exc
    if not (0 <= cfg.cost_rate < 1 and 0 <= cfg.tax_rate < 1):
        raise BrownConfigError("cost_rate and tax_rate must be in [0, 1)")
    if not cfg.rebalancing:
        raise BrownConfigError("rebalancing: at least one rule is needed")
    dyn = cfg.dynamic
    if dyn is not None:
        shares = (*dyn.min_shares, *dyn.max_shares)
        if not all(0 < s < 1 for s in shares):
            raise BrownConfigError("dynamic shares must be in (0, 1)")
        if not any(lo < hi for lo in dyn.min_shares for hi in dyn.max_shares):
            raise BrownConfigError("dynamic: need at least one min_share below a max_share")
        if not all(s > 0 for s in dyn.scales_pct):
            raise BrownConfigError("dynamic: scales_pct must be positive")


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------


def round_to_step(w: np.ndarray, step: float) -> np.ndarray:
    """Weights (rows summing to 1) rounded to multiples of ``step`` that still sum to 1:
    floors, then the missing steps go to the largest remainders (ties: larger weight first).
    An unheld asset never receives a step, and a held one keeps at least one step if it
    weighed that much, so exclusions, the floor and multiple-of-step caps survive."""
    if step <= 0:
        return w
    w = np.asarray(w, dtype=float)
    units = w / step
    floors = np.floor(units + 1e-9)
    missing = np.rint(1.0 / step - floors.sum(axis=-1)).astype(int)
    remainders = np.where(w > 0, np.round(units - floors, 9), -1.0)
    order = np.lexsort((-w, -remainders), axis=-1)
    ranks = np.argsort(order, axis=-1)
    floors += ranks < missing[..., None]
    return floors * step


def corner_intensity(x: np.ndarray, y: np.ndarray, scale_pct: float) -> np.ndarray:
    """0 on an axis, -> 1 deep in a quadrant's corner: ``tanh(|x|/s) * tanh(|y|/s)``."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return np.tanh(np.abs(x) / scale_pct) * np.tanh(np.abs(y) / scale_pct)


@dataclass(frozen=True)
class StrategySpec:
    """One grid point. ``mix`` (per quadrant) splits two-asset priority sleeves."""

    mix: tuple[float, ...]
    rebalance: Rebalance = Rebalance.MONTHLY
    weighting: Weighting = Weighting.FIXED
    priority: tuple[float, ...] = ()  # FIXED: priority share per quadrant
    share_range: tuple[float, float] = (0.0, 0.0)  # DYNAMIC: share near axes -> in corners
    scale_pct: float = 0.0  # DYNAMIC: axis distance giving tanh(1) = 76% of the move
    split: tuple[float, ...] = ()  # per quadrant: weight moved to the alternative (default 0)
    gold_filter: bool = False  # no gold while it trades below its moving average
    gold_cap: float = 1.0  # max portfolio weight of gold (1 = no cap)

    def split_of(self, qi: int) -> float:
        return self.split[qi] if self.split else 0.0

    @property
    def gold_label(self) -> str:
        """Gold rule in words, e.g. "Trend filter · cap 40%"."""
        trend = "Trend filter" if self.gold_filter else "No trend filter"
        cap = f"cap {self.gold_cap:.0%}" if self.gold_cap < 1 else "no cap"
        return f"{trend} · {cap}"

    def _capped_receivers(self, cfg: BrownConfig, w: np.ndarray, q_idx: np.ndarray):
        """Held assets that may receive redistributed weight: not a capped split asset
        (Nasdaq x2 in an inflationary boom), not gold once at its cap."""
        receivers = w > 0
        keys = cfg.asset_keys
        for qi, q in enumerate(QUADRANTS):
            tpl = cfg.quadrants[q]
            if tpl.split is not None and self.split_of(qi):
                receivers[q_idx == qi, keys.index(tpl.split[1])] = False
        if self.gold_cap < 1 and cfg.gold.asset in keys:
            g = keys.index(cfg.gold.asset)
            receivers[:, g] &= w[:, g] < self.gold_cap - 1e-12
        return receivers

    def apply_gold(
        self,
        cfg: BrownConfig,
        w: np.ndarray,
        q_idx: np.ndarray,
        trend_up: np.ndarray | None = None,
    ) -> np.ndarray:
        """Gold above its cap, or held while its trend is down (filter on), is sold; the
        weight goes to the other held assets pro rata (never a capped split asset)."""
        keys = cfg.asset_keys
        if cfg.gold.asset not in keys or (not self.gold_filter and self.gold_cap >= 1):
            return w
        g = keys.index(cfg.gold.asset)
        limit = np.full(len(w), self.gold_cap)
        if self.gold_filter and trend_up is not None:
            limit = np.where(np.asarray(trend_up, dtype=bool), limit, 0.0)
        excess = np.clip(w[:, g] - limit, 0.0, None)
        if not excess.any():
            return w
        w = w.copy()
        w[:, g] -= excess
        receivers = self._capped_receivers(cfg, w, q_idx)
        receivers[:, g] = False
        pool = np.where(receivers, w, 0.0)
        total = pool.sum(axis=1)
        stuck = total <= 0  # nobody to give it to: gold keeps it
        share = np.divide(pool, total[:, None], out=np.zeros_like(pool), where=~stuck[:, None])
        w += excess[:, None] * share
        w[stuck, g] += excess[stuck]
        return w

    def poles(self, cfg: BrownConfig) -> tuple[np.ndarray, np.ndarray]:
        """``(P, R)`` arrays of shape ``(Q, A)`` (priority / remainder sleeve weights)."""
        pairs = [
            cfg.quadrants[q].poles(self.mix[qi], cfg.asset_keys) for qi, q in enumerate(QUADRANTS)
        ]
        return np.stack([p for p, _ in pairs]), np.stack([r for _, r in pairs])

    def apply_split(self, cfg: BrownConfig, w: np.ndarray, q_idx: np.ndarray) -> np.ndarray:
        """Move a fixed portfolio weight from the split asset to its alternative (e.g. at most
        10% Nasdaq-100 x2 taken from the S&P 500), never more than the asset holds."""
        keys = cfg.asset_keys
        for qi, q in enumerate(QUADRANTS):
            tpl, amount = cfg.quadrants[q], self.split_of(qi)
            if tpl.split is None or not amount:
                continue
            rows = q_idx == qi
            src, dst = keys.index(tpl.split[0]), keys.index(tpl.split[1])
            moved = np.minimum(amount, w[rows, src])
            w[rows, src] -= moved
            w[rows, dst] += moved
        return w

    def apply_floor(self, cfg: BrownConfig, w: np.ndarray, q_idx: np.ndarray) -> np.ndarray:
        """No held asset below ``cfg.min_weight``: smaller lines are sold and their weight goes
        to the other held assets pro rata. A capped split asset (e.g. Nasdaq x2 at 10% in an
        inflationary boom) or gold at its cap receives nothing, so the caps hold. One pass is
        enough: the receivers only grow."""
        floor = cfg.min_weight
        if floor <= 0:
            return w
        small = (w > 0) & (w < floor - 1e-12)
        if not small.any():
            return w
        freed = np.where(small, w, 0.0).sum(axis=1, keepdims=True)
        w = np.where(small, 0.0, w)
        receivers = self._capped_receivers(cfg, w, q_idx)
        pool = np.where(receivers, w, 0.0)
        total = pool.sum(axis=1, keepdims=True)
        pool = np.where(total > 0, pool, w)  # nobody eligible: share with every held asset
        total = pool.sum(axis=1, keepdims=True)
        return w + freed * pool / total

    def priority_share(self, q_idx: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        if self.weighting is Weighting.FIXED:
            return np.asarray(self.priority, dtype=float)[q_idx]
        lo, hi = self.share_range
        return lo + (hi - lo) * corner_intensity(x, y, self.scale_pct)

    def targets(
        self,
        cfg: BrownConfig,
        q_idx: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        trend_up: np.ndarray | None = None,
    ) -> np.ndarray:
        """``(T, A)`` target weights for each month's quadrant, coordinates and gold trend
        (``trend_up`` None = trend never down)."""
        p, r = self.poles(cfg)
        share = self.priority_share(q_idx, x, y)[:, None]
        q_idx = np.asarray(q_idx)
        w = self.apply_split(cfg, share * p[q_idx] + (1.0 - share) * r[q_idx], q_idx)
        w = self.apply_gold(cfg, w, q_idx, trend_up)
        return round_to_step(self.apply_floor(cfg, w, q_idx), cfg.weight_step)

    def quadrant_weights(self, cfg: BrownConfig, shares: Sequence[float]) -> np.ndarray:
        p, r = self.poles(cfg)
        s = np.asarray(shares, dtype=float)[:, None]
        q_idx = np.arange(len(QUADRANTS))
        """``(Q, A)`` weights for one priority share per quadrant (gold trend up: the cap
        applies, the trend filter does not)."""
        w = self.apply_gold(cfg, self.apply_split(cfg, s * p + (1.0 - s) * r, q_idx), q_idx)
        return round_to_step(self.apply_floor(cfg, w, q_idx), cfg.weight_step)

    def weights(self, cfg: BrownConfig) -> np.ndarray:
        """``(Q, A)`` weights of a FIXED strategy (DYNAMIC: weights deep in the corners)."""
        if self.weighting is Weighting.FIXED:
            return self.quadrant_weights(cfg, self.priority)
        return self.quadrant_weights(cfg, [self.share_range[1]] * len(QUADRANTS))

    def label(self, cfg: BrownConfig | None = None) -> str:
        mixes = [
            f"{SHORT_NAMES[q]} {self.mix[qi]:.0%}/{1 - self.mix[qi]:.0%}"
            for qi, q in enumerate(QUADRANTS)
            if self.mix[qi] != 1.0
        ]
        if cfg is not None:  # e.g. "I-Boom QLD 10% (from SPY)"
            for qi, q in enumerate(QUADRANTS):
                tpl = cfg.quadrants[q]
                if tpl.split is not None and len(tpl.split_options) > 1:
                    src, dst = (cfg.assets[k] for k in tpl.split)
                    mixes.append(f"{SHORT_NAMES[q]} {dst} {self.split_of(qi):.0%} (from {src})")
        if self.weighting is Weighting.FIXED:
            head = " | ".join(
                f"{SHORT_NAMES[q]} {self.priority[qi]:.0%}" for qi, q in enumerate(QUADRANTS)
            )
        else:
            lo, hi = self.share_range
            head = f"Dynamic {lo:.0%}→{hi:.0%} (scale {self.scale_pct:g}%)"
        mix_text = f" · mix {', '.join(mixes)}" if mixes else ""
        gold = []
        if self.gold_filter:
            gold.append("gold trend filter")
        if self.gold_cap < 1:
            gold.append(f"gold ≤ {self.gold_cap:.0%}")
        gold_text = f" · {', '.join(gold)}" if gold else ""
        return f"{head}{mix_text}{gold_text} · {self.rebalance.label.lower()}"


def _middle(values: Sequence[float]) -> float:
    return values[len(values) // 2]


def default_spec_values(cfg: BrownConfig) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Middle grid value per quadrant: used for quadrants never observed in the window."""
    priority = tuple(_middle(cfg.priority_shares) for _ in QUADRANTS)
    mix = tuple(_middle(cfg.quadrants[q].mix_options) for q in QUADRANTS)
    return priority, mix


def default_split_values(cfg: BrownConfig) -> tuple[float, ...]:
    return tuple(_middle(cfg.quadrants[q].split_options) for q in QUADRANTS)


def restrict_to_observed(
    specs: Sequence[StrategySpec], cfg: BrownConfig, observed: set[int]
) -> list[StrategySpec]:
    """Quadrants never observed do not change a path: give them the middle grid value and
    drop the duplicates this creates (order kept)."""
    d_priority, d_mix = default_spec_values(cfg)
    d_split = default_split_values(cfg)

    def pick(values: Sequence[float], defaults: Sequence[float]) -> tuple[float, ...]:
        return tuple(v if qi in observed else defaults[qi] for qi, v in enumerate(values))

    def normalise(s: StrategySpec) -> StrategySpec:
        split = tuple(s.split_of(qi) for qi in range(len(QUADRANTS)))
        priority = pick(s.priority, d_priority) if s.weighting is Weighting.FIXED else ()
        return dataclasses.replace(
            s, mix=pick(s.mix, d_mix), split=pick(split, d_split), priority=priority
        )

    return list(dict.fromkeys(normalise(s) for s in specs))


def strategy_grid(cfg: BrownConfig) -> list[StrategySpec]:
    """Fixed grid (priority share per quadrant) and dynamic grid (share range, scale), each
    crossed with the mix and split options, the gold rules and the rebalancing rules."""
    combos = itertools.product(*(cfg.quadrants[q].variants for q in QUADRANTS))
    mixes = [(tuple(m for m, _ in c), tuple(s for _, s in c)) for c in combos]
    golds = cfg.gold.variants
    specs = [
        StrategySpec(m, reb, Weighting.FIXED, tuple(p), split=s, gold_filter=f, gold_cap=c)
        for reb in cfg.rebalancing
        for p in itertools.product(*[cfg.priority_shares] * len(QUADRANTS))
        for m, s in mixes
        for f, c in golds
    ]
    dyn = cfg.dynamic
    if dyn is not None:
        specs += [
            StrategySpec(m, reb, Weighting.DYNAMIC, (), (lo, hi), scale, s, f, c)
            for reb in cfg.rebalancing
            for lo in dyn.min_shares
            for hi in dyn.max_shares
            if lo < hi
            for scale in dyn.scales_pct
            for m, s in mixes
            for f, c in golds
        ]
    return specs


def rebalance_mask(rule: Rebalance, dates: pd.DatetimeIndex, q_idx: np.ndarray) -> np.ndarray:
    """``(T,)`` True at the month-ends where the strategy trades (always the first one)."""
    months = pd.DatetimeIndex(dates).month.to_numpy()
    if rule is Rebalance.MONTHLY:
        mask = np.ones(len(dates), dtype=bool)
    elif rule is Rebalance.QUARTERLY:
        mask = months % 3 == 0
    elif rule is Rebalance.YEARLY:
        mask = months == 12
    elif rule is Rebalance.ON_CHANGE:
        mask = np.r_[True, q_idx[1:] != q_idx[:-1]]
    else:
        raise ValueError(f"{rule.value} depends on the targets: use target_move_mask")
    mask = mask.copy()
    if len(mask):
        mask[0] = True
    return mask


def target_move_mask(targets: np.ndarray, threshold: float) -> np.ndarray:
    """``(S, T)`` True where a strategy trades: the first month, then whenever one asset's
    target weight is at least ``threshold`` away from the targets of the last trade (small
    moves accumulate until they reach it; weights move in 5-point steps once rounded)."""
    n_strat, n_months, _ = targets.shape
    mask = np.zeros((n_strat, n_months), dtype=bool)
    if not n_months:
        return mask
    mask[:, 0] = True
    last = targets[:, 0, :]
    for t in range(1, n_months):
        moved = np.abs(targets[:, t, :] - last).max(axis=1) >= threshold - 1e-9
        mask[:, t] = moved
        last = np.where(moved[:, None], targets[:, t, :], last)
    return mask


CALENDAR_MONTHS = {
    Rebalance.MONTHLY: frozenset(range(1, 13)),
    Rebalance.QUARTERLY: frozenset({3, 6, 9, 12}),
    Rebalance.YEARLY: frozenset({12}),
}


def month_end_on_or_after(day: pd.Timestamp, months: frozenset[int] | None = None) -> pd.Timestamp:
    """Last business day of the first month (among ``months``, default any) whose last
    business day is on or after ``day``: the month-end close where a trade happens."""
    day = pd.Timestamp(day).normalize()
    first = pd.Timestamp(year=day.year, month=day.month, day=1)
    for k in range(13):
        start = first + pd.DateOffset(months=k)
        end = start + pd.offsets.BMonthEnd(0)
        if (months is None or start.month in months) and end >= day:
            return end
    raise ValueError("no month-end found within a year")  # unreachable with a non-empty set


@dataclass(frozen=True)
class NextTrade:
    """The winner's next rebalancing: ``date`` (a month-end close) or ``None`` while its
    trigger (quadrant change / target move) is not met; ``reason`` says why."""

    rule: Rebalance
    date: pd.Timestamp | None
    reason: str


def trade_mask(rule: Rebalance, dates: pd.DatetimeIndex, q_idx: np.ndarray, targets: np.ndarray):
    """``(S, T)`` trading dates of strategies sharing ``rule`` (targets ``(S, T, A)``)."""
    if rule.threshold is not None:
        return target_move_mask(targets, rule.threshold)
    return np.broadcast_to(rebalance_mask(rule, dates, q_idx), targets.shape[:2])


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


@dataclass(frozen=True)
class BrownInputs:
    """Aligned monthly inputs sharing one month-end index."""

    closes: pd.DataFrame  # total-return closes: asset keys + BENCHMARK_COL
    regimes: pd.DataFrame  # X_COL, Y_COL, quadrant
    daily_regime: pd.Series  # latest daily (X, Y, quadrant) for today's recommendation
    proxies: dict[str, str]
    cpi: pd.Series | None = None  # monthly CPI on the same dates (display only)


def trend_up(month_end: pd.Series, months: int) -> pd.Series:
    """True where a month-end close is at or above the mean of the last ``months`` month-end
    closes (itself included: the current, partial month uses the latest close). Unknown
    (too little history) counts as up: the filter then never sells."""
    ma = month_end.rolling(months, min_periods=months).mean()
    return (month_end >= ma) | ma.isna()


def align_inputs(
    total_closes: pd.DataFrame,
    ratios: pd.DataFrame,
    proxies: dict[str, str],
    trend_asset: str | None = None,
    trend_months: int = 10,
) -> BrownInputs:
    """Keep months where the regime and every price are known (start = first such
    month-end). Months are keyed by calendar month, dated by the last trading close. The
    trend of ``trend_asset`` (gold) uses its whole history, before the start too."""
    closes = month_end_closes(total_closes)
    stamp = pd.Series(closes.index, index=closes.index.to_period("M"))
    closes.index = closes.index.to_period("M")
    trend = (
        trend_up(closes[trend_asset], trend_months)
        if trend_asset in closes.columns
        else pd.Series(True, index=closes.index)
    )
    regimes = monthly_regimes(ratios)
    regimes.index = regimes.index.to_period("M")
    periods = closes.index.intersection(regimes.index)
    closes, regimes = closes.loc[periods], regimes.loc[periods]
    regimes[TREND_COL] = trend.reindex(periods).fillna(True).astype(bool)
    complete = closes.notna().all(axis=1)
    if not complete.any():
        raise ValueError("No month with every asset price and a known regime")
    first = complete.idxmax()
    closes, regimes = closes.loc[first:], regimes.loc[first:]
    if closes.isna().any().any():
        raise ValueError("Missing asset prices after the start month")
    dates = pd.DatetimeIndex(stamp.reindex(closes.index).to_numpy())
    closes.index = regimes.index = dates
    xy = ratios[[X_COL, Y_COL]].dropna().iloc[-1]
    daily = pd.Series(
        {
            "date": xy.name,
            X_COL: xy[X_COL],
            Y_COL: xy[Y_COL],
            "quadrant": classify_quadrant(xy[X_COL], xy[Y_COL]),
        }
    )
    return BrownInputs(closes, regimes, daily, proxies)


def build_asset_closes(cfg: BrownConfig, raw: pd.DataFrame) -> pd.DataFrame:
    """Daily total-return levels per asset key (+ ``BENCHMARK_COL``) in the zone currency,
    from raw Yahoo closes (one column per ticker): plain tickers or composite histories."""
    keys = [*cfg.asset_keys, BENCHMARK_COL]
    return pd.DataFrame({k: build_series(cfg.series_of(k), raw, k) for k in keys})


def load_brown_inputs(cfg: BrownConfig) -> BrownInputs:
    """Fetch ETF total-return closes and regime proxies, align them monthly (+ CPI)."""
    macro_cfg = load_macro_config()
    resolved = resolve_region_proxies(cfg.region, macro_cfg)
    ratios = compute_ratios(resolved.closes, ma_window_days(macro_cfg))
    keys = [*cfg.asset_keys, BENCHMARK_COL]
    tickers = tuple(dict.fromkeys(t for k in keys for t in spec_tickers(cfg.series_of(k))))
    total = build_asset_closes(cfg, download_closes(tickers, "max"))
    inputs = align_inputs(
        total, ratios, dict(resolved.tickers), cfg.gold.asset, cfg.gold.trend_months
    )
    if cfg.inflation_series:
        try:
            cpi = align_cpi(fetch_fred_series(cfg.inflation_series), inputs.closes.index)
        except FredError as exc:  # the curve is optional: keep the simulation
            log.warning("Inflation curve unavailable: %s", exc)
        else:
            inputs = dataclasses.replace(inputs, cpi=cpi)
    return inputs


def align_cpi(cpi: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Monthly CPI (FRED observation dates) on the month-end ``dates``; months not yet
    published stay NaN (the curve simply stops)."""
    monthly = cpi.dropna()
    monthly.index = pd.DatetimeIndex(monthly.index).to_period("M")
    monthly = monthly[~monthly.index.duplicated(keep="last")]
    aligned = monthly.reindex(pd.DatetimeIndex(dates).to_period("M"))
    aligned.index = pd.DatetimeIndex(dates)
    return aligned.rename("cpi")


def monthly_returns(inputs: BrownInputs, columns: Sequence[str]) -> np.ndarray:
    """``(T - 1, len(columns))`` total returns between month-ends. The ETFs are treated as
    accumulating (dividends reinvested inside the fund): adjusted closes are their price."""
    closes = inputs.closes[list(columns)].to_numpy(dtype=float)
    return closes[1:] / closes[:-1] - 1.0


# ---------------------------------------------------------------------------
# Simulation (after costs and French flat tax)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimOutput:
    paths: np.ndarray  # (S, T) liquidation values (start = 1)
    costs: np.ndarray  # (S,) trading costs paid (start-capital units)
    taxes: np.ndarray  # (S,) taxes paid along the way (excl. the final liquidation tax)


def simulate(
    targets: np.ndarray,
    rebalance: np.ndarray,
    returns: np.ndarray,
    cost_rate: float,
    tax_rate: float,
) -> SimOutput:
    """Vectorised monthly backtest of many strategies on a French taxable account.

    ``targets``: ``(S, T, A)`` target weights read at each month-end.
    ``rebalance``: ``(T,)`` or per strategy ``(S, T)`` month-ends where the portfolio is
    traded back to its targets (the first one buys from cash).
    ``returns``: ``(T - 1, A)`` asset returns over each month (accumulating ETFs: no
    distribution, hence no tax until a sale).

    * Trades pay ``cost_rate`` of the traded amount.
    * Sales realise gains against an average cost basis (French PMP); the flat tax applies
      to the net gain after losses carried forward (losses never expire here).
    * Each value is the liquidation value: holdings minus the tax that selling everything
      would trigger on the unrealised net gain.
    """
    n_strat, n_months, n_assets = targets.shape
    hold = np.zeros((n_strat, n_assets))
    basis = np.zeros((n_strat, n_assets))
    losses = np.zeros(n_strat)  # realised capital losses carried forward
    costs = np.zeros(n_strat)
    taxes = np.zeros(n_strat)
    values = np.ones((n_strat, n_months))
    rebalance = np.asarray(rebalance, dtype=bool)
    if rebalance.ndim == 1:
        rebalance = np.broadcast_to(rebalance, (n_strat, n_months))
    for t in range(n_months - 1):
        trading = rebalance[:, t]
        if trading.any():
            value = hold.sum(axis=1) if t else np.ones(n_strat)
            w = targets[:, t, :]
            trade = w * value[:, None] - hold
            cost = np.where(trading, cost_rate * np.abs(trade).sum(axis=1), 0.0)
            sold = np.clip(-trade, 0.0, None)
            with np.errstate(divide="ignore", invalid="ignore"):
                frac = np.where(hold > 0, sold / hold, 0.0)
            gains = (sold - basis * frac).sum(axis=1) - losses
            tax = np.where(trading, tax_rate * np.clip(gains, 0.0, None), 0.0)
            losses = np.where(trading, np.clip(-gains, 0.0, None), losses)
            new_hold = w * (value - cost - tax)[:, None]  # costs and tax paid from the sales
            with np.errstate(divide="ignore", invalid="ignore"):
                kept = np.where(hold > 0, np.minimum(new_hold, hold) / hold, 0.0)
            new_basis = basis * kept + np.clip(new_hold - hold, 0.0, None)
            basis = np.where(trading[:, None], new_basis, basis)
            hold = np.where(trading[:, None], new_hold, hold)
            costs += cost
            taxes += tax
        hold = hold * (1.0 + returns[t])
        unrealised = (hold - basis).sum(axis=1) - losses
        values[:, t + 1] = hold.sum(axis=1) - tax_rate * np.clip(unrealised, 0.0, None)
    return SimOutput(values, costs, taxes)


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
    metrics: pd.DataFrame  # one row per strategy (+ label, costs, taxes), sorted by rank
    paths: np.ndarray  # (S, T) liquidation value paths, same order as ``specs``
    winner: int  # index into ``specs`` / ``paths``
    benchmark: pd.Series  # benchmark buy & hold, liquidation value (zone currency)
    classic: pd.Series  # classic Brown 25 x 4, liquidation value (zone currency)
    reference_metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    unobserved: list[Quadrant] = field(default_factory=list)  # default weights, not optimised
    objective: Objective = Objective.CALMAR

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

    def inflation(self) -> pd.Series | None:
        """Start capital grown with the zone's CPI: the value needed to keep purchasing power."""
        cpi = self.inputs.cpi
        if cpi is None or cpi.dropna().empty or pd.isna(cpi.iloc[0]):
            return None
        curve = cpi / cpi.iloc[0] * self.cfg.initial_capital
        return curve.dropna().rename(self.cfg.inflation_label)

    def _regime_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return regime_arrays(self.inputs.regimes)

    def gold_trend_up(self) -> bool:
        """Gold trend today (latest close vs its moving average of month-end closes)."""
        return bool(self._regime_arrays()[3][-1])

    def weights_table(self) -> pd.DataFrame:
        """Winner's weights per quadrant (fractions, asset keys as columns). Dynamic winners
        get two rows per quadrant: near the axes and deep in the corner."""
        spec = self.winner_spec()
        names = [q.value for q in QUADRANTS]
        if spec.weighting is Weighting.FIXED:
            return pd.DataFrame(spec.weights(self.cfg), index=names, columns=self.cfg.asset_keys)
        lo, hi = spec.share_range
        rows, index = [], []
        for q, w_lo, w_hi in zip(
            names,
            spec.quadrant_weights(self.cfg, [lo] * len(QUADRANTS)),
            spec.quadrant_weights(self.cfg, [hi] * len(QUADRANTS)),
            strict=True,
        ):
            rows += [w_lo, w_hi]
            index += [f"{q} — near the axes", f"{q} — in the corner"]
        return pd.DataFrame(rows, index=index, columns=self.cfg.asset_keys)

    def allocation_history(self) -> pd.DataFrame:
        """Winner's target weights read at each month-end (labels as columns)."""
        q_idx, x, y, trend = self._regime_arrays()
        w = self.winner_spec().targets(self.cfg, q_idx, x, y, trend)
        return pd.DataFrame(
            w, index=self.dates, columns=[self.cfg.labels[k] for k in self.cfg.asset_keys]
        )

    def today_share(self) -> float:
        """Winner's priority-sleeve share for today's daily coordinates."""
        daily = self.inputs.daily_regime
        qi = np.array([QUADRANTS.index(Quadrant(daily["quadrant"]))])
        share = self.winner_spec().priority_share(qi, [daily[X_COL]], [daily[Y_COL]])
        return float(share[0])

    def _today_targets(self) -> np.ndarray:
        """Winner target weights (``cfg.asset_keys`` order) for today's daily regime."""
        daily = self.inputs.daily_regime
        qi = np.array([QUADRANTS.index(Quadrant(daily["quadrant"]))])
        return self.winner_spec().targets(
            self.cfg,
            qi,
            np.array([daily[X_COL]]),
            np.array([daily[Y_COL]]),
            np.array([self.gold_trend_up()]),
        )[0]

    def next_trade(self) -> NextTrade:
        """When the winner trades next, from today's daily regime: calendar rules at their next
        month-end close (today if today is one); quadrant-change / target-move rules at the
        coming month-end close only once their trigger is met today."""
        rule = self.winner_spec().rebalance
        today = pd.Timestamp(self.inputs.daily_regime["date"])
        if rule in CALENDAR_MONTHS:
            return NextTrade(rule, month_end_on_or_after(today, CALENDAR_MONTHS[rule]), rule.label)
        if rule.threshold is not None:
            history = self.allocation_history().to_numpy(float)
            mask = target_move_mask(history[None], rule.threshold)[0]
            last = history[np.flatnonzero(mask)[-1]]
            drift = float(np.abs(self._today_targets() - last).max())
            moved = (
                f"targets have moved {drift:.0%} since the last trade "
                f"(trigger {rule.threshold:.0%})"
            )
            if drift >= rule.threshold - 1e-9:
                return NextTrade(rule, month_end_on_or_after(today), moved)
            return NextTrade(rule, None, moved)
        quadrants = self.inputs.regimes["quadrant"]
        last_close = Quadrant(quadrants.iloc[-2] if len(quadrants) > 1 else quadrants.iloc[-1])
        now = Quadrant(self.inputs.daily_regime["quadrant"])
        if now != last_close:
            return NextTrade(
                rule,
                month_end_on_or_after(today),
                f"the quadrant changed ({last_close.value} → {now.value})",
            )
        return NextTrade(rule, None, f"the quadrant is still {now.value}")

    def recommendation(self) -> pd.DataFrame:
        """Today's allocation: winner targets for the latest *daily* quadrant & coordinates."""
        w = self._today_targets()
        rows = [
            {"asset": self.cfg.labels[k], "ticker": self.cfg.assets[k], "weight_pct": w[i] * 100}
            for i, k in enumerate(self.cfg.asset_keys)
        ]
        return pd.DataFrame(rows).sort_values("weight_pct", ascending=False, ignore_index=True)

    def best_by_gold_rule(self) -> pd.DataFrame:
        """Best strategy (by rank) for each gold rule (trend filter x cap)."""
        m = self.metrics
        best = m.loc[m.groupby("gold_rule", sort=False)["rank"].idxmin()]
        return best.sort_values("rank", ignore_index=True)

    def best_by_rule(self) -> pd.DataFrame:
        """Best strategy (by rank) for each weighting type x rebalancing rule."""
        m = self.metrics
        best = m.loc[m.groupby(["weighting", "rebalancing"], sort=False)["rank"].idxmin()]
        return best.sort_values("rank", ignore_index=True)


def regime_arrays(regimes: pd.DataFrame) -> tuple[np.ndarray, ...]:
    """Quadrant index, X, Y and gold trend (True when missing) per month-end."""
    q_idx = np.array([QUADRANTS.index(Quadrant(q)) for q in regimes["quadrant"]])
    trend = (
        regimes[TREND_COL].to_numpy(bool)
        if TREND_COL in regimes
        else np.ones(len(regimes), dtype=bool)
    )
    return q_idx, regimes[X_COL].to_numpy(float), regimes[Y_COL].to_numpy(float), trend


def run_brown(
    cfg: BrownConfig,
    inputs: BrownInputs,
    specs: Sequence[StrategySpec] | None = None,
    objective: Objective = Objective.CALMAR,
) -> BrownResult:
    """Simulate every grid strategy plus the references, rank by ``objective`` (Calmar then
    CAGR by default, or CAGR then Calmar)."""
    specs = list(specs or strategy_grid(cfg))
    closes = inputs.closes
    n = len(closes)
    if n < 13:
        raise ValueError("Need at least 13 month-ends of aligned data")
    dates = pd.DatetimeIndex(closes.index)
    q_idx, x, y, trend = regime_arrays(inputs.regimes)
    returns = monthly_returns(inputs, cfg.asset_keys)

    observed = {int(i) for i in q_idx[:-1]}  # regimes that actually drove a month
    specs = restrict_to_observed(specs, cfg, observed)
    paths = np.empty((len(specs), n))
    costs, taxes = np.zeros(len(specs)), np.zeros(len(specs))
    for rule in dict.fromkeys(s.rebalance for s in specs):
        members = [i for i, s in enumerate(specs) if s.rebalance is rule]
        for start in range(0, len(members), SIM_CHUNK):
            part = members[start : start + SIM_CHUNK]
            targets = np.stack([specs[i].targets(cfg, q_idx, x, y, trend) for i in part])
            out = simulate(
                targets,
                trade_mask(rule, dates, q_idx, targets),
                returns,
                cfg.cost_rate,
                cfg.tax_rate,
            )
            paths[part], costs[part], taxes[part] = out.paths, out.costs, out.taxes

    has_cash = "CASH" in cfg.asset_keys
    cash = returns[:, cfg.asset_keys.index("CASH")] if has_cash else np.zeros(n - 1)
    metrics = path_metrics(paths, dates, cash)
    metrics["costs"] = costs * cfg.initial_capital
    metrics["taxes"] = taxes * cfg.initial_capital
    metrics.insert(0, "strategy", [s.label(cfg) for s in specs])
    metrics.insert(1, "weighting", [s.weighting.label for s in specs])
    metrics.insert(2, "rebalancing", [s.rebalance.label for s in specs])
    metrics.insert(3, "gold_rule", [s.gold_label for s in specs])
    order = metrics.sort_values(objective.sort_columns, ascending=False, kind="stable").index
    winner = int(order[0])
    metrics = metrics.loc[order].reset_index(names="id")
    metrics.insert(1, "rank", np.arange(1, len(metrics) + 1))

    # References: benchmark bought once and held; classic Brown 25x4 on its own rebalancing.
    bench_returns = monthly_returns(inputs, [BENCHMARK_COL])
    buy_once = np.zeros(n, dtype=bool)
    buy_once[0] = True
    bench = simulate(np.ones((1, n, 1)), buy_once, bench_returns, cfg.cost_rate, cfg.tax_rate)
    classic_w = np.array([cfg.classic_brown.get(k, 0.0) for k in cfg.asset_keys])
    classic = simulate(
        np.broadcast_to(classic_w, (1, n, len(classic_w))).copy(),
        rebalance_mask(cfg.classic_rebalancing, dates, q_idx),
        returns,
        cfg.cost_rate,
        cfg.tax_rate,
    )
    refs = path_metrics(np.vstack([paths[winner], bench.paths[0], classic.paths[0]]), dates, cash)
    refs["costs"] = np.r_[costs[winner], bench.costs, classic.costs] * cfg.initial_capital
    refs["taxes"] = np.r_[taxes[winner], bench.taxes, classic.taxes] * cfg.initial_capital
    refs.index = [WINNER_NAME, cfg.benchmark_name, CLASSIC_NAME]
    unobserved = [q for qi, q in enumerate(QUADRANTS) if qi not in observed]
    return BrownResult(
        cfg,
        inputs,
        specs,
        metrics,
        paths,
        winner,
        pd.Series(bench.paths[0] * cfg.initial_capital, index=dates, name=cfg.benchmark_label),
        pd.Series(classic.paths[0] * cfg.initial_capital, index=dates, name="Classic Brown"),
        refs,
        unobserved,
        objective,
    )


def round_percentages(values: Sequence[float]) -> np.ndarray:
    """Whole percentages that still add up to the rounded total (largest remainder), so a
    displayed allocation always sums to 100%."""
    raw = np.asarray(values, dtype=float)
    floors = np.floor(raw)
    missing = round(float(raw.sum() - floors.sum()))
    # Remainders rounded so float noise (59.4999...) cannot break ties; ties go to the
    # larger weights.
    remainders = np.round(raw - floors, 9)
    order = np.lexsort((-raw, -remainders))
    floors[order[:missing]] += 1
    return floors.astype(int)


def regime_counts(regimes: pd.DataFrame) -> pd.Series:
    """Months spent in each quadrant over the simulation window."""
    counts = pd.Series([Quadrant(q).value for q in regimes["quadrant"]]).value_counts()
    return counts.reindex([q.value for q in QUADRANTS], fill_value=0)
