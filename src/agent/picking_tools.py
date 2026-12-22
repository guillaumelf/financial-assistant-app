"""Agent tools for the Stock Picking Quality/Value tab: edit the quality pool, or screen a
universe by quality criteria (ROIC, earnings growth, margins, debt) and use the result.

The pool lives in the Streamlit session (``tab_picking``); tools only record the requested
change in the :class:`AgentContext`, the sidebar applies it after the agent's answer.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from src.analytics import quality as q
from src.data import universes
from src.data.yf_client import fetch_fundamentals, fetch_info, fetch_many

logger = logging.getLogger(__name__)

POOL_ACTIONS = ("replace", "add", "remove", "reset")
MAX_POOL = 30
DEFAULT_SCREEN_TOP_N = 10

# Yahoo suffix -> country of the listing (S&P 100 tickers have no suffix: United States).
SUFFIX_COUNTRY = {
    "": "United States",
    "PA": "France",
    "DE": "Germany",
    "AS": "Netherlands",
    "MI": "Italy",
    "MC": "Spain",
    "BR": "Belgium",
    "HE": "Finland",
    "IR": "Ireland",
    "LS": "Portugal",
}
COUNTRY_ALIASES = {
    "us": "United States",
    "usa": "United States",
    "united states": "United States",
    "etats-unis": "United States",
    "états-unis": "United States",
    "america": "United States",
    "france": "France",
    "germany": "Germany",
    "allemagne": "Germany",
    "netherlands": "Netherlands",
    "pays-bas": "Netherlands",
    "holland": "Netherlands",
    "italy": "Italy",
    "italie": "Italy",
    "spain": "Spain",
    "espagne": "Spain",
    "belgium": "Belgium",
    "belgique": "Belgium",
    "finland": "Finland",
    "finlande": "Finland",
    "ireland": "Ireland",
    "irlande": "Ireland",
    "portugal": "Portugal",
}
SP100_ALIASES = {"", "s&p 100", "sp100", "s&p100", "sp 100", "us large caps", "default"}
EUROPE_ALIASES = {"euro stoxx 50", "eurostoxx50", "eurostoxx 50", "stoxx 50", "europe", "eurozone"}


class PickingToolError(ValueError):
    """Invalid arguments for a stock picking tool."""


def listing_country(ticker: str) -> str | None:
    suffix = ticker.rsplit(".", 1)[1].upper() if "." in ticker else ""
    return SUFFIX_COUNTRY.get(suffix)


def resolve_universe(raw: Any) -> tuple[str, dict[str, str]]:
    """``(label, {ticker: name})`` for 'S&P 100' (default), 'Euro Stoxx 50' / 'Europe', or a
    country (S&P 100 + Euro Stoxx 50 stocks listed in that country)."""
    key = str(raw or "").strip().lower()
    if key in SP100_ALIASES:
        return "S&P 100", dict(universes.get_universe(universes.UniverseName.SP100).tickers)
    if key in EUROPE_ALIASES:
        uni = universes.get_universe(universes.UniverseName.EUROSTOXX50)
        return "Euro Stoxx 50", dict(uni.tickers)
    country = COUNTRY_ALIASES.get(key) or next(
        (c for c in SUFFIX_COUNTRY.values() if c.lower() == key), None
    )
    if country is None:
        raise PickingToolError(
            f"Unknown universe {raw!r}. Use 'S&P 100' (default), 'Euro Stoxx 50' / 'Europe', "
            f"or a country among {sorted(set(SUFFIX_COUNTRY.values()))}."
        )
    pool: dict[str, str] = {}
    for name in (universes.UniverseName.SP100, universes.UniverseName.EUROSTOXX50):
        pool.update(universes.get_universe(name).tickers)
    members = {t: n for t, n in pool.items() if listing_country(t) == country}
    if not members:
        raise PickingToolError(f"No S&P 100 / Euro Stoxx 50 stock is listed in {country}.")
    label = "S&P 100" if country == "United States" else f"Euro Stoxx 50 — {country}"
    return label, members


def _num(raw: Any) -> float | None:
    try:
        value = float(raw)
    except TypeError, ValueError:
        return None
    return value if math.isfinite(value) else None


CRITERIA = {
    # argument -> (metric key, comparison)
    "min_roic": ("roic_pct", ">="),
    "min_earnings_growth": ("earnings_growth_pct", ">="),
    "min_quality_score": ("quality_score", ">="),
    "min_operating_margin": ("operating_margin_pct", ">="),
    "min_net_margin": ("net_margin_pct", ">="),
    "min_fcf_margin": ("fcf_margin_pct", ">="),
    "max_net_debt_ebitda": ("net_debt_to_ebitda", "<="),
}


def screen_metrics(ticker: str) -> dict[str, Any]:
    """Quality metrics plus the annualised net income growth for one ticker."""
    fd = fetch_fundamentals(ticker)
    metrics = q.compute_quality(fd).as_dict()
    metrics["earnings_growth_pct"] = q.earnings_growth_pct(fd)
    return metrics


def filter_and_rank(
    rows: Mapping[str, dict[str, Any]], criteria: Mapping[str, float], top_n: int
) -> list[dict[str, Any]]:
    """Keep the rows meeting every criterion (a missing metric fails it; net cash passes a
    debt ceiling), ranked by Quality Score, then ROIC."""

    def meets(row: dict[str, Any], arg: str, threshold: float) -> bool:
        key, op = CRITERIA[arg]
        value = _num(row.get(key))
        if value is None:
            return False
        return value >= threshold if op == ">=" else value <= threshold

    kept = [r for r in rows.values() if all(meets(r, a, v) for a, v in criteria.items())]
    kept.sort(
        key=lambda r: (_num(r.get("quality_score")) or -1, _num(r.get("roic_pct")) or -np.inf),
        reverse=True,
    )
    return kept[:top_n]


def screen_quality_stocks(
    ctx: Any,
    universe: str = "S&P 100",
    top_n: int = DEFAULT_SCREEN_TOP_N,
    apply_to_pool: bool = False,
    **criteria: Any,
) -> dict[str, Any]:
    """Screen a universe by quality criteria; optionally make the result the stock picking
    pool (session only)."""
    wanted = {k: v for k in CRITERIA if (v := _num(criteria.get(k))) is not None}
    try:
        n = max(1, min(MAX_POOL, int(top_n)))
    except TypeError, ValueError:
        n = DEFAULT_SCREEN_TOP_N
    label, members = resolve_universe(universe)
    batch = fetch_many(list(members), screen_metrics)
    ranked = filter_and_rank(batch.results, wanted, n)
    out: dict[str, Any] = {
        "universe": label,
        "screened": len(batch.results),
        "not_loaded": len(batch.failures),
        "criteria": wanted,
        "matching": len(ranked),
        "ranking": "Quality Score, then ROIC",
        "stocks": [
            {
                "ticker": r["ticker"],
                "name": r.get("name") or members.get(r["ticker"]),
                "quality_score": r.get("quality_score"),
                "roic_pct": r.get("roic_pct"),
                "earnings_growth_pct_per_year": r.get("earnings_growth_pct"),
                "operating_margin_pct": r.get("operating_margin_pct"),
                "fcf_margin_pct": r.get("fcf_margin_pct"),
                "net_debt_to_ebitda": r.get("net_debt_to_ebitda"),
            }
            for r in ranked
        ],
        "note": "Earnings growth = annualised net income growth over the fiscal years Yahoo "
        "provides (about 4). Figures are today's, so a backtest on this pool has hindsight bias.",
    }
    if apply_to_pool:
        if not ranked:
            out["pool"] = "unchanged: no stock matches the criteria"
        else:
            ctx.picking_pool_changed = True
            ctx.picking_pool_override = {
                r["ticker"]: str(r.get("name") or r["ticker"]) for r in ranked
            }
            out["pool"] = (
                f"replaced by these {len(ranked)} stocks for this session; the Stock Picking "
                "tab re-runs the simulation after this answer"
            )
    return out


def _tickers(raw: Any) -> list[str]:
    tokens = raw if isinstance(raw, list | tuple) else str(raw or "").replace(",", " ").split()
    return list(dict.fromkeys(str(t).strip() for t in tokens if str(t).strip()))


def update_stock_picking_pool(
    ctx: Any, action: str = "replace", tickers: Any = None
) -> dict[str, Any]:
    """Replace / add / remove tickers of the stock picking pool, or reset it to the default
    (session only). Tickers are validated on Yahoo Finance."""
    action = str(action or "replace").strip().lower()
    if action not in POOL_ACTIONS:
        raise PickingToolError(f"action must be one of {list(POOL_ACTIONS)}")
    if action == "reset":
        ctx.picking_pool_changed, ctx.picking_pool_override = True, None
        return {"status": "ok", "message": "The default quality pool is restored."}
    symbols, invalid = [], []
    for token in _tickers(tickers):
        try:
            symbols.append(universes.normalize_ticker(token))
        except ValueError:
            invalid.append(token)
    if not symbols:
        raise PickingToolError("Provide at least one Yahoo Finance ticker in 'tickers'.")
    base = dict(ctx.picking_pool)
    if action == "remove":
        new = {t: n for t, n in base.items() if t not in symbols}
        added, removed = [], [t for t in symbols if t in base]
    else:
        to_check = [t for t in symbols if action == "replace" or t not in base]
        batch = fetch_many(to_check, fetch_info)
        invalid += list(batch.failures)
        valid = {
            t: str(batch.results[t].get("shortName") or batch.results[t].get("longName") or t)
            for t in to_check
            if t in batch.results
        }
        if action == "replace":
            new, added, removed = valid, list(valid), [t for t in base if t not in valid]
        else:
            new, added, removed = {**base, **valid}, list(valid), []
    if not new:
        return {"error": "The pool would be empty; nothing changed.", "invalid": invalid}
    if len(new) > MAX_POOL:
        return {"error": f"At most {MAX_POOL} stocks in the pool; nothing changed."}
    ctx.picking_pool_changed, ctx.picking_pool_override = True, new
    return {
        "status": "ok",
        "action": action,
        "pool_size": len(new),
        "pool": list(new),
        "added": added,
        "removed": removed,
        "invalid_or_not_found": invalid,
        "note": "Session only. The Stock Picking Quality/Value tab re-runs the simulation "
        "after this answer.",
    }
