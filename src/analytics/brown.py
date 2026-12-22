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
from src.data.fred_client import FredError, fetch_fred_series
from src.data.yf_client import download_closes

log = logging.getLogger(__name__)

BROWN_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "brown_portfolio.json"
MONTHS_PER_YEAR = 12
BENCHMARK_COL = "BENCHMARK"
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
            "target_move_5": "When a target moves > 5 pts",
            "target_move_10": "When a target moves > 10 pts",
        }[self.value]

    @property
    def threshold(self) -> float | None:
        """Target-move rules: trade once a target weight has moved more than this (portfolio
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
class BrownConfig:
    region: str
    benchmark: str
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
        benchmark=str(raw["benchmark"]),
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
        inflation_series=raw.get("inflation_series"),
        mutually_exclusive=tuple(tuple(pair) for pair in raw.get("mutually_exclusive", [])),
        min_weight=float(raw.get("min_weight", 0.0)),
    )
    validate_config(cfg)
    return cfg


def load_brown_config(path: Path = BROWN_CONFIG_PATH) -> BrownConfig:
    with path.open(encoding="utf-8") as fh:
        return parse_brown_config(json.load(fh))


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

    def split_of(self, qi: int) -> float:
        return self.split[qi] if self.split else 0.0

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
        inflationary boom) receives nothing, so its cap holds. One pass is enough: the
        receivers only grow."""
        floor = cfg.min_weight
        if floor <= 0:
            return w
        small = (w > 0) & (w < floor - 1e-12)
        if not small.any():
            return w
        freed = np.where(small, w, 0.0).sum(axis=1, keepdims=True)
        w = np.where(small, 0.0, w)
        receivers = w > 0
        keys = cfg.asset_keys
        for qi, q in enumerate(QUADRANTS):
            tpl = cfg.quadrants[q]
            if tpl.split is not None and self.split_of(qi):
                receivers[q_idx == qi, keys.index(tpl.split[1])] = False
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
        self, cfg: BrownConfig, q_idx: np.ndarray, x: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        """``(T, A)`` target weights for each month's quadrant and coordinates."""
        p, r = self.poles(cfg)
        share = self.priority_share(q_idx, x, y)[:, None]
        q_idx = np.asarray(q_idx)
        w = self.apply_split(cfg, share * p[q_idx] + (1.0 - share) * r[q_idx], q_idx)
        return self.apply_floor(cfg, w, q_idx)

    def quadrant_weights(self, cfg: BrownConfig, shares: Sequence[float]) -> np.ndarray:
        """``(Q, A)`` weights for one priority share per quadrant."""
        p, r = self.poles(cfg)
        s = np.asarray(shares, dtype=float)[:, None]
        q_idx = np.arange(len(QUADRANTS))
        return self.apply_floor(cfg, self.apply_split(cfg, s * p + (1.0 - s) * r, q_idx), q_idx)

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
        return f"{head}{mix_text} · {self.rebalance.label.lower()}"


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
    crossed with the mix and split options and the rebalancing rules."""
    combos = itertools.product(*(cfg.quadrants[q].variants for q in QUADRANTS))
    mixes = [(tuple(m for m, _ in c), tuple(s for _, s in c)) for c in combos]
    specs = [
        StrategySpec(m, reb, Weighting.FIXED, tuple(p), split=s)
        for reb in cfg.rebalancing
        for p in itertools.product(*[cfg.priority_shares] * len(QUADRANTS))
        for m, s in mixes
    ]
    dyn = cfg.dynamic
    if dyn is not None:
        specs += [
            StrategySpec(m, reb, Weighting.DYNAMIC, (), (lo, hi), scale, s)
            for reb in cfg.rebalancing
            for lo in dyn.min_shares
            for hi in dyn.max_shares
            if lo < hi
            for scale in dyn.scales_pct
            for m, s in mixes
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
    target weight is more than ``threshold`` away from the targets of the last trade (small
    moves accumulate until they cross it)."""
    n_strat, n_months, _ = targets.shape
    mask = np.zeros((n_strat, n_months), dtype=bool)
    if not n_months:
        return mask
    mask[:, 0] = True
    last = targets[:, 0, :]
    for t in range(1, n_months):
        moved = np.abs(targets[:, t, :] - last).max(axis=1) > threshold + 1e-9
        mask[:, t] = moved
        last = np.where(moved[:, None], targets[:, t, :], last)
    return mask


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


def align_inputs(
    total_closes: pd.DataFrame,
    ratios: pd.DataFrame,
    proxies: dict[str, str],
) -> BrownInputs:
    """Keep months where the regime and every price are known (start = first such
    month-end). Months are keyed by calendar month, dated by the last trading close."""
    closes = month_end_closes(total_closes)
    stamp = pd.Series(closes.index, index=closes.index.to_period("M"))
    closes.index = closes.index.to_period("M")
    regimes = monthly_regimes(ratios)
    regimes.index = regimes.index.to_period("M")
    periods = closes.index.intersection(regimes.index)
    closes, regimes = closes.loc[periods], regimes.loc[periods]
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


def load_brown_inputs(cfg: BrownConfig) -> BrownInputs:
    """Fetch ETF total-return closes and regime proxies, align them monthly (+ CPI)."""
    macro_cfg = load_macro_config()
    resolved = resolve_region_proxies(cfg.region, macro_cfg)
    ratios = compute_ratios(resolved.closes, ma_window_days(macro_cfg))
    tickers = tuple(dict.fromkeys([*cfg.assets.values(), cfg.benchmark]))

    def frame(raw: pd.DataFrame) -> pd.DataFrame:
        cols = {k: raw[t] for k, t in cfg.assets.items()} | {BENCHMARK_COL: raw[cfg.benchmark]}
        return pd.DataFrame(cols)

    total = frame(download_closes(tickers, "max"))
    inputs = align_inputs(total, ratios, dict(resolved.tickers))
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
    benchmark: pd.Series  # S&P 500 buy & hold, liquidation value in $
    classic: pd.Series  # classic Brown 25 x 4, liquidation value in $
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
        """Start capital grown with US CPI: the value needed to keep purchasing power."""
        cpi = self.inputs.cpi
        if cpi is None or cpi.dropna().empty or pd.isna(cpi.iloc[0]):
            return None
        return (cpi / cpi.iloc[0] * self.cfg.initial_capital).dropna().rename("US inflation")

    def _regime_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        regimes = self.inputs.regimes
        q_idx = np.array([QUADRANTS.index(Quadrant(q)) for q in regimes["quadrant"]])
        return q_idx, regimes[X_COL].to_numpy(float), regimes[Y_COL].to_numpy(float)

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
        q_idx, x, y = self._regime_arrays()
        w = self.winner_spec().targets(self.cfg, q_idx, x, y)
        return pd.DataFrame(
            w, index=self.dates, columns=[self.cfg.labels[k] for k in self.cfg.asset_keys]
        )

    def today_share(self) -> float:
        """Winner's priority-sleeve share for today's daily coordinates."""
        daily = self.inputs.daily_regime
        qi = np.array([QUADRANTS.index(Quadrant(daily["quadrant"]))])
        share = self.winner_spec().priority_share(qi, [daily[X_COL]], [daily[Y_COL]])
        return float(share[0])

    def recommendation(self) -> pd.DataFrame:
        """Today's allocation: winner targets for the latest *daily* quadrant & coordinates."""
        daily = self.inputs.daily_regime
        qi = np.array([QUADRANTS.index(Quadrant(daily["quadrant"]))])
        w = self.winner_spec().targets(
            self.cfg, qi, np.array([daily[X_COL]]), np.array([daily[Y_COL]])
        )[0]
        rows = [
            {"asset": self.cfg.labels[k], "ticker": self.cfg.assets[k], "weight_pct": w[i] * 100}
            for i, k in enumerate(self.cfg.asset_keys)
        ]
        return pd.DataFrame(rows).sort_values("weight_pct", ascending=False, ignore_index=True)

    def best_by_rule(self) -> pd.DataFrame:
        """Best strategy (by rank) for each weighting type x rebalancing rule."""
        m = self.metrics
        best = m.loc[m.groupby(["weighting", "rebalancing"], sort=False)["rank"].idxmin()]
        return best.sort_values("rank", ignore_index=True)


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
    regimes = inputs.regimes
    q_idx = np.array([QUADRANTS.index(Quadrant(q)) for q in regimes["quadrant"]])
    x, y = regimes[X_COL].to_numpy(float), regimes[Y_COL].to_numpy(float)
    returns = monthly_returns(inputs, cfg.asset_keys)

    observed = {int(i) for i in q_idx[:-1]}  # regimes that actually drove a month
    specs = restrict_to_observed(specs, cfg, observed)
    paths = np.empty((len(specs), n))
    costs, taxes = np.zeros(len(specs)), np.zeros(len(specs))
    for rule in dict.fromkeys(s.rebalance for s in specs):
        members = [i for i, s in enumerate(specs) if s.rebalance is rule]
        targets = np.stack([specs[i].targets(cfg, q_idx, x, y) for i in members])
        out = simulate(
            targets,
            trade_mask(rule, dates, q_idx, targets),
            returns,
            cfg.cost_rate,
            cfg.tax_rate,
        )
        paths[members], costs[members], taxes[members] = out.paths, out.costs, out.taxes

    has_cash = "CASH" in cfg.asset_keys
    cash = returns[:, cfg.asset_keys.index("CASH")] if has_cash else np.zeros(n - 1)
    metrics = path_metrics(paths, dates, cash)
    metrics["costs_usd"] = costs * cfg.initial_capital
    metrics["taxes_usd"] = taxes * cfg.initial_capital
    metrics.insert(0, "strategy", [s.label(cfg) for s in specs])
    metrics.insert(1, "weighting", [s.weighting.label for s in specs])
    metrics.insert(2, "rebalancing", [s.rebalance.label for s in specs])
    order = metrics.sort_values(objective.sort_columns, ascending=False, kind="stable").index
    winner = int(order[0])
    metrics = metrics.loc[order].reset_index(names="id")
    metrics.insert(1, "rank", np.arange(1, len(metrics) + 1))

    # References: S&P 500 bought once and held; classic Brown 25x4 on its own rebalancing.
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
    refs["costs_usd"] = np.r_[costs[winner], bench.costs, classic.costs] * cfg.initial_capital
    refs["taxes_usd"] = np.r_[taxes[winner], bench.taxes, classic.taxes] * cfg.initial_capital
    refs.index = ["Enhanced Brown (winner)", "S&P 500 (buy & hold)", "Classic Brown 25x4"]
    unobserved = [q for qi, q in enumerate(QUADRANTS) if qi not in observed]
    return BrownResult(
        cfg,
        inputs,
        specs,
        metrics,
        paths,
        winner,
        pd.Series(bench.paths[0] * cfg.initial_capital, index=dates, name="S&P 500"),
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
