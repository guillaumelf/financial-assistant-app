"""Stock Picking strategy settings and the point-in-time data behind them.

Two modes:

* ``quality_top`` (default): the buy candidates are, each day, the ``top_n`` stocks of a
  point-in-time universe ranked by Quality Score (then ROIC) with only the annual reports
  filed by then, if they pass the entry filters (Quality Score >= threshold, optional
  ROIC / growth / margins / debt bounds). Universe ``sp100`` (default) = the 100 largest
  S&P 500 members by market cap at the previous month-end; ``sp500`` = all members;
  ``eurostoxx50`` = today's members (Yahoo data only: survivorship bias, ~4-year window).
* ``manual``: a user-chosen pool, with the free history of the period slider.

In both modes a held line is sold in full once its known Quality Score falls below the
threshold. The settings are session-only (the agent may change them).
"""

from __future__ import annotations

import logging
from bisect import bisect_left
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from src.analytics import quality_history as qh
from src.analytics.stock_picking import PickingConfig

logger = logging.getLogger(__name__)

MODES = ("quality_top", "manual")
UNIVERSES = {"sp100": "S&P 100", "sp500": "S&P 500", "eurostoxx50": "Euro Stoxx 50"}
POINT_IN_TIME = {"sp100": 100, "sp500": None}  # None = every member
FIRST_YEAR = 2009  # EDGAR XBRL financial data starts in 2009
TRADING_DAYS_PER_YEAR = 252
ENTRY_FILTER_KEYS = (
    "min_roic",
    "min_earnings_growth",
    "min_operating_margin",
    "min_net_margin",
    "min_fcf_margin",
    "max_net_debt_ebitda",
)
# Valuation gates on the top N; forward P/E and PEG only exist for today (no history).
VALUATION_KEYS = ("max_pe_vs_median", "max_forward_pe", "max_peg")
FILTER_KEYS = ENTRY_FILTER_KEYS + VALUATION_KEYS
FILTER_LABELS = {
    "min_roic": "ROIC %",
    "min_earnings_growth": "earnings growth %/yr",
    "min_operating_margin": "operating margin %",
    "min_net_margin": "net margin %",
    "min_fcf_margin": "FCF margin %",
    "max_net_debt_ebitda": "net debt/EBITDA",
    "max_pe_vs_median": "P/E vs 5y median",
    "max_forward_pe": "forward P/E",
    "max_peg": "PEG",
}
EDGAR_WORKERS = 4

ProgressFn = Callable[[float, str], None]


class StrategySettingsError(ValueError):
    """Invalid strategy settings."""


@dataclass(frozen=True)
class StrategySettings:
    mode: str = "quality_top"
    universe: str = "sp100"
    rule: qh.QualityRule = field(default_factory=qh.QualityRule)
    rsi_threshold: float = 30.0
    channel_years: float = 3.0
    monthly_contribution: float = 1000.0
    max_weight_pct: float = 30.0  # no buy takes a line above this % of the portfolio
    manual_pool: tuple[tuple[str, str], ...] = ()

    @classmethod
    def default(cls, cfg: PickingConfig) -> StrategySettings:
        d = cfg.default_strategy
        return cls(
            mode=str(d.get("mode", "quality_top")),
            universe=str(d.get("universe", "sp100")),
            rule=qh.QualityRule(
                top_n=int(d.get("top_n", 20)),
                min_quality_score=float(d.get("min_quality_score", 60)),
                **{k: float(d[k]) for k in FILTER_KEYS if d.get(k) is not None},
            ),
            rsi_threshold=cfg.rsi_threshold,
            channel_years=round(cfg.channel_days / TRADING_DAYS_PER_YEAR, 2),
            monthly_contribution=cfg.monthly_contribution,
            max_weight_pct=round(cfg.max_position_weight * 100, 1),
            manual_pool=tuple(cfg.default_pool.items()),
        ).validated()

    def validated(self) -> StrategySettings:
        if self.mode not in MODES:
            raise StrategySettingsError(f"mode must be one of {list(MODES)}")
        if self.universe not in UNIVERSES:
            raise StrategySettingsError(f"universe must be one of {list(UNIVERSES)}")
        r = self.rule
        if not 1 <= r.top_n <= 50:
            raise StrategySettingsError("top_n must be between 1 and 50")
        if not 0 <= r.min_quality_score <= 100:
            raise StrategySettingsError("min_quality_score must be between 0 and 100")
        if not 5 <= self.rsi_threshold <= 50:
            raise StrategySettingsError("rsi_threshold must be between 5 and 50")
        if not 1 <= self.channel_years <= 10:
            raise StrategySettingsError("channel_years must be between 1 and 10")
        if not 5 <= self.max_weight_pct <= 100:
            raise StrategySettingsError("max_weight_pct must be between 5 and 100")
        if not 0 < self.monthly_contribution <= 1_000_000:
            raise StrategySettingsError("monthly_contribution must be positive")
        for key in VALUATION_KEYS:
            bound = getattr(r, key)
            if bound is not None and not bound > 0:
                raise StrategySettingsError(f"{key} must be positive")
        if self.mode == "manual" and not self.manual_pool:
            raise StrategySettingsError("the manual pool is empty")
        return self

    def with_changes(self, **changes: Any) -> StrategySettings:
        """Copy with ``changes`` (rule fields accepted at the top level)."""
        rule_fields = {k: changes.pop(k) for k in list(changes) if hasattr(self.rule, k)}
        new = replace(self, **changes)
        if rule_fields:
            new = replace(new, rule=replace(self.rule, **rule_fields))
        return new.validated()

    @property
    def pool(self) -> dict[str, str]:
        return dict(self.manual_pool)

    def apply(self, cfg: PickingConfig) -> PickingConfig:
        return replace(
            cfg,
            rsi_threshold=self.rsi_threshold,
            channel_days=round(self.channel_years * TRADING_DAYS_PER_YEAR),
            monthly_contribution=self.monthly_contribution,
            max_position_weight=self.max_weight_pct / 100,
        )

    def describe(self) -> dict[str, Any]:
        rule = {k: v for k, v in asdict(self.rule).items() if v is not None}
        out: dict[str, Any] = {"mode": self.mode}
        if self.mode == "quality_top":
            out["universe"] = UNIVERSES[self.universe]
            out.update(rule)
        else:
            out["pool"] = list(self.pool)
            out["min_quality_score"] = self.rule.min_quality_score
            out.update({k: getattr(self.rule, k) for k in VALUATION_KEYS if getattr(self.rule, k)})
        out.update(
            rsi_threshold=self.rsi_threshold,
            channel_years=self.channel_years,
            monthly_contribution=self.monthly_contribution,
            max_weight_pct=self.max_weight_pct,
        )
        return out

    def summary(self) -> str:
        r = self.rule
        if self.mode == "manual":
            head = f"Manual pool of {len(self.manual_pool)} stocks"
        else:
            head = (
                f"Top {r.top_n} {UNIVERSES[self.universe]} stocks by Quality Score "
                f"(>= {r.min_quality_score:g})"
            )
        filters = [
            f"{label} {'<=' if key.startswith('max') else '>='} {getattr(r, key):g}"
            for key, label in FILTER_LABELS.items()
            if getattr(r, key) is not None and (self.mode == "quality_top" or key in VALUATION_KEYS)
        ]
        extra = f", {', '.join(filters)}" if filters else ""
        return (
            f"{head}{extra}; sell below {r.min_quality_score:g}; RSI {self.rsi_threshold:g}; "
            f"{self.channel_years:g}-year channel; max {self.max_weight_pct:g}% per stock; "
            f"${self.monthly_contribution:,.0f}/month"
        )


# ---------------------------------------------------------------------------
# Point-in-time quality data
# ---------------------------------------------------------------------------


@dataclass
class QualityPlan:
    """Score histories and universe of one strategy universe (or manual pool)."""

    histories: dict[str, pd.DataFrame]
    names: dict[str, str]
    source: str  # "SEC EDGAR", "Yahoo Finance" or a mix
    rankings: dict[pd.Timestamp, list[str]] | None = None  # month-end -> members
    # Month-end trailing P/E and P/E / 5-year median (point in time; universes with
    # market caps only)
    pe: pd.DataFrame | None = None
    pe_ratio: pd.DataFrame | None = None
    static_members: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)

    def universe_on(self, day: pd.Timestamp) -> list[str]:
        """Members on ``day``: the ranking of the last month-end before its month."""
        if self.rankings is None:
            return self.static_members
        keys = sorted(self.rankings)
        month_start = pd.Timestamp(day).to_period("M").to_timestamp()
        pos = bisect_left(keys, month_start) - 1
        return self.rankings[keys[pos]] if pos >= 0 else []

    def coverage_start(self, calendar: pd.DatetimeIndex, min_coverage: float) -> pd.Timestamp:
        """First day on which ``min_coverage`` of the universe has a known Quality Score
        snapshot (financial companies included, even if their score is undefined)."""
        known = qh.metrics_on_calendar(self.histories, calendar)["quality_score"]
        has_snapshot = known.notna()
        for ticker, hist in self.histories.items():  # undefined score but a filing exists
            if not hist.empty:
                first = hist.index[0]
                has_snapshot.loc[has_snapshot.index >= first, ticker] = True
        members = qh.members_matrix(calendar, self.universe_on, list(self.histories))
        size = members.sum(axis=1)
        ratio = (has_snapshot & members).sum(axis=1) / size.where(size > 0)
        ok = ratio[ratio >= min_coverage]
        return ok.index[0] if len(ok) else calendar[-1]


def merged_facts(cik: int, predecessors: tuple[int, ...] = ()) -> dict[str, list]:
    """Company facts of ``cik`` plus those of the companies it took over."""
    from src.data import sec_client

    facts = {k: list(v) for k, v in sec_client.company_facts(cik).items()}
    for pred in predecessors:
        try:
            for concept, rows in sec_client.company_facts(pred).items():
                facts.setdefault(concept, []).extend(rows)
        except sec_client.SecError as exc:
            logger.warning("Predecessor CIK %s unavailable: %s", pred, exc)
    return facts


def _edgar_histories(
    tickers: Mapping[str, int],
    industry: Mapping[str, str],
    on_progress: ProgressFn | None,
    progress_span: tuple[float, float],
    predecessors: Mapping[str, tuple[int, ...]] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    from src.data import sec_client

    histories, failures = {}, {}
    lo, hi = progress_span
    preds = predecessors or {}
    with ThreadPoolExecutor(max_workers=EDGAR_WORKERS, thread_name_prefix="sec") as pool:
        futures = {
            pool.submit(merged_facts, cik, preds.get(t, ())): t for t, cik in tickers.items()
        }
        for done, future in enumerate(as_completed(futures), start=1):
            ticker = futures[future]
            try:
                histories[ticker] = qh.edgar_history(
                    ticker, future.result(), industry.get(ticker), sec_client.CACHE_DIR
                )
            except (sec_client.SecError, ValueError, KeyError, TypeError) as exc:
                failures[ticker] = f"EDGAR: {exc}"
            if on_progress:
                on_progress(lo + (hi - lo) * done / len(futures), f"SEC EDGAR filings: {ticker}")
    return histories, failures


def _yahoo_histories(
    tickers: list[str], lag_days: int, on_progress: ProgressFn | None, span: tuple[float, float]
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    from src.data import yf_client

    lo, hi = span

    def progress(done: int, total: int, ticker: str) -> None:
        if on_progress:
            on_progress(lo + (hi - lo) * done / total, f"Yahoo statements: {ticker}")

    batch = yf_client.fetch_many(tickers, yf_client.fetch_fundamentals, on_progress=progress)
    return (
        {t: qh.yahoo_history(fd, lag_days) for t, fd in batch.results.items()},
        dict(batch.failures),
    )


def _ticker_ciks(
    membership, cfg: PickingConfig
) -> tuple[dict[str, int], dict[str, tuple[int, ...]]]:
    """CIK per ticker and the predecessor CIKs whose history extends it.

    Current members use Wikipedia's CIK; when the SEC maps the ticker to another CIK (a new
    holding company), the two histories are merged. Removed members keep the SEC's CIK only
    if it still belongs to the same company (recycled tickers are rejected)."""
    from src.data import sec_client

    sec_map, titles = sec_client.ticker_ciks(), sec_client.ticker_titles()
    names = dict(zip(membership.intervals["ticker"], membership.intervals["name"], strict=True))
    out = dict(membership.cik)
    preds = {t: tuple(c) for t, c in cfg.cik_predecessors.items()}
    for ticker, cik in list(out.items()):
        other = sec_map.get(ticker)
        if other and other != cik:  # keep the newer (larger) CIK, the other extends it
            new, old = max(cik, other), min(cik, other)
            out[ticker] = new
            preds[ticker] = tuple(dict.fromkeys((*preds.get(ticker, ()), old)))
    for ticker in membership.tickers:
        if ticker in out or ticker not in sec_map:
            continue
        if qh.same_company(names.get(ticker, ""), titles.get(ticker, "")):
            out[ticker] = sec_map[ticker]
    return out, preds


def point_in_time_plan(
    universe: str, cfg: PickingConfig, on_progress: ProgressFn | None = None
) -> QualityPlan:
    """S&P 100 / S&P 500 rebuilt month by month, with EDGAR score histories."""
    from src.data import index_history, sec_client, yf_client

    def say(x: float, text: str) -> None:
        if on_progress:
            on_progress(x, text)

    say(0.02, "S&P 500 membership history (Wikipedia)")
    membership = index_history.sp500_membership()
    say(0.05, "SEC company identifiers")
    ticker_cik, ticker_preds = _ticker_ciks(membership, cfg)
    say(0.08, "Monthly prices of past and present S&P 500 members (Yahoo Finance)")
    closes, splits = yf_client.download_monthly(tuple(sorted(ticker_cik)))
    this_year = pd.Timestamp.today().year
    n_steps = len(sec_client.SHARE_SOURCES) * (this_year - FIRST_YEAR + 1) * 4
    step = [0]

    def on_step(text: str) -> None:
        step[0] += 1
        say(0.2 + 0.15 * step[0] / n_steps, text)

    sources = sec_client.share_frames(FIRST_YEAR, this_year, on_step)
    predecessor_ciks = {
        ticker_cik[t]: preds for t, preds in ticker_preds.items() if t in ticker_cik
    }
    shares = qh.shares_history(sources, predecessor_ciks)
    # Companies reporting each share class apart have no total in the frames: use today's
    # Yahoo count (approximate, only used to rank by size).
    today = pd.Timestamp.today()
    no_shares = [  # no EDGAR count, or none for the last 15 months
        t
        for t in membership.members(today)
        if t in ticker_cik
        and t in closes
        and (ticker_cik[t] not in shares or (today - shares[ticker_cik[t]].index[-1]).days > 460)
    ]
    for t in no_shares:
        shares.pop(ticker_cik[t], None)
    fallback = {}
    if no_shares:
        infos = yf_client.fetch_many(no_shares, yf_client.fetch_info)
        for t, info in infos.results.items():
            count = info.get("impliedSharesOutstanding") or info.get("sharesOutstanding")
            if count:
                fallback[t] = float(count)
    caps = qh.market_caps(closes, ticker_cik, shares, fallback, splits)
    caps = caps.loc[pd.Timestamp(f"{FIRST_YEAR}-01-01") :]
    n = POINT_IN_TIME[universe] or len(caps.columns)
    rankings = qh.top_by_market_cap(
        caps, membership.members, ticker_cik, n, prefer=cfg.share_class_preference
    )
    union = list(dict.fromkeys(t for members in rankings.values() for t in members))
    industry = {t: membership.sub_industry[t] for t in union if t in membership.sub_industry}
    missing = [t for t in union if t not in industry]
    if missing:
        info = yf_client.fetch_many(missing, yf_client.fetch_info)
        industry.update({t: str(i.get("industry") or "") for t, i in info.results.items()})
    histories, failures = _edgar_histories(
        {t: ticker_cik[t] for t in union},
        industry,
        on_progress,
        (0.35, 0.95),
        ticker_preds,
    )
    names = dict(zip(membership.intervals["ticker"], membership.intervals["name"], strict=True))
    pe, pe_ratio = qh.pe_vs_median(caps[[t for t in union if t in caps.columns]], histories)
    say(1.0, "Done")
    return QualityPlan(
        histories=histories,
        names={t: names.get(t, t) for t in union},
        source="SEC EDGAR",
        rankings=rankings,
        pe=pe,
        pe_ratio=pe_ratio,
        warnings=[
            "Companies that left the index and are no longer quoted on Yahoo Finance (e.g. "
            "acquired or bankrupt) cannot be bought in the backtest: a small survivorship "
            "bias remains."
        ],
        failures=failures,
    )


def static_plan(
    tickers: Mapping[str, str],
    cfg: PickingConfig,
    *,
    use_edgar: bool,
    on_progress: ProgressFn | None = None,
) -> QualityPlan:
    """Fixed universe (today's members, or a manual pool): EDGAR histories for the US
    stocks the SEC knows when enabled, Yahoo Finance for the others."""
    from src.data import sec_client

    sec_map: dict[str, int] = {}
    if use_edgar:
        try:
            sec_map = sec_client.ticker_ciks()
        except sec_client.SecError as exc:
            logger.warning("EDGAR unavailable: %s", exc)
    edgar = {t: sec_map[t] for t in tickers if t in sec_map}
    histories, failures = ({}, {})
    if edgar:
        from src.data import yf_client

        info = yf_client.fetch_many(list(edgar), yf_client.fetch_info)
        industry = {t: str(i.get("industry") or "") for t, i in info.results.items()}
        histories, failures = _edgar_histories(
            edgar, industry, on_progress, (0.0, 0.7), cfg.cik_predecessors
        )
    rest = [t for t in tickers if t not in histories]
    if rest:
        more, more_fail = _yahoo_histories(rest, cfg.yahoo_lag_days, on_progress, (0.7, 1.0))
        histories.update(more)
        failures.update({t: r for t, r in more_fail.items() if t not in histories})
    sources = {str(h["source"].iloc[0]) for h in histories.values() if not h.empty}
    keep = dedupe_share_classes(histories, list(tickers), cfg.share_class_preference)
    return QualityPlan(
        histories={t: histories.get(t, qh.history_frame([], "")) for t in keep},
        names={t: tickers[t] for t in keep},
        source=" + ".join(sorted(sources)) or "none",
        static_members=keep,
        failures=failures,
    )


def dedupe_share_classes(
    histories: Mapping[str, pd.DataFrame], tickers: list[str], prefer: tuple[str, ...] = ()
) -> list[str]:
    """Keep one ticker per company: two share classes (GOOGL / GOOG) have identical
    statement histories. Preferred classes win, then the first listed."""
    order = sorted(tickers, key=lambda t: (t not in prefer, tickers.index(t)))
    seen, keep = set(), set()
    for ticker in order:
        h = histories.get(ticker)
        if h is None or h.empty:
            keep.add(ticker)
            continue
        print_ = tuple(
            (d, round(float(s), 3) if np.isfinite(s) else None)
            for d, s in zip(h.index, pd.to_numeric(h["roic_pct"], errors="coerce"), strict=True)
        ) + tuple(pd.to_numeric(h["fcf_margin_pct"], errors="coerce").round(3).fillna(-1e9))
        if print_ in seen:
            continue
        seen.add(print_)
        keep.add(ticker)
    return [t for t in tickers if t in keep]


def signals_for(
    plan: QualityPlan, settings: StrategySettings, calendar: pd.DatetimeIndex
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily ``(buyable, sell)`` frames for the settings' mode."""
    tickers = list(plan.histories)
    ratio = qh.monthly_on_calendar(plan.pe_ratio, calendar) if plan.pe_ratio is not None else None
    if settings.mode == "manual":
        _, sell = qh.eligibility(
            calendar,
            plan.histories,
            pd.DataFrame(True, index=calendar, columns=tickers),
            replace(settings.rule, top_n=len(tickers)),
        )
        buy = ~sell
        bound = settings.rule.max_pe_vs_median
        if bound is not None and ratio is not None:
            r = ratio.reindex(columns=tickers)
            buy &= r.notna() & (r <= bound)
        return buy, sell
    members = qh.members_matrix(calendar, plan.universe_on, tickers)
    return qh.eligibility(calendar, plan.histories, members, settings.rule, ratio)


def backtest_valuation_note(plan: QualityPlan, settings: StrategySettings) -> str | None:
    """What the backtest cannot reflect of the valuation gates (``None`` = all applied)."""
    r = settings.rule
    ignored = [FILTER_LABELS[k] for k in ("max_forward_pe", "max_peg") if getattr(r, k)]
    if r.max_pe_vs_median is not None and plan.pe_ratio is None:
        ignored.insert(0, FILTER_LABELS["max_pe_vs_median"])
    if not ignored:
        return None
    return (
        f"The backtest ignores {', '.join(ignored)}: "
        + (
            "analyst estimates only exist for today. "
            if any(k in ignored for k in ("forward P/E", "PEG"))
            else ""
        )
        + (
            "No point-in-time P/E history for this universe (S&P 100 / 500 with SEC EDGAR only). "
            if plan.pe_ratio is None and r.max_pe_vs_median is not None
            else ""
        )
        + "They still filter today's recommendations."
    )


def passes_valuation(rule: qh.QualityRule, values: Mapping[str, Any] | None) -> bool:
    """True when every valuation filter set in ``rule`` is met (unknown figure = not met)."""
    for key, column in VALUATION_COLUMNS.items():
        bound = getattr(rule, key)
        if bound is None:
            continue
        value = None if values is None else values.get(column)
        if value is None or not np.isfinite(value) or value > bound:
            return False
    return True


def has_valuation_filter(rule: qh.QualityRule) -> bool:
    return any(getattr(rule, k) is not None for k in VALUATION_KEYS)


def candidates_today(
    plan: QualityPlan,
    settings: StrategySettings,
    day: pd.Timestamp,
    valuation: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Universe members on ``day`` with their latest known metrics, ranked as the strategy
    ranks them; ``candidate`` marks the top N admitted by the rule, valuation filters
    included (``valuation``: :func:`valuation_today` rows; required when one is set)."""
    members = plan.universe_on(day) if settings.mode == "quality_top" else list(plan.histories)
    rows = []
    for ticker in members:
        m = qh.asof(plan.histories.get(ticker, pd.DataFrame()), day)
        if m is None:
            continue
        rows.append(
            {
                "ticker": ticker,
                "name": plan.names.get(ticker, ticker),
                **{k: m.get(k) for k in qh.METRIC_KEYS},
                "fiscal_year_end": m.get("fiscal_year_end"),
                "admitted": settings.rule.admits(m)
                and (
                    not has_valuation_filter(settings.rule)
                    or passes_valuation(
                        settings.rule,
                        None
                        if valuation is None or ticker not in valuation.index
                        else valuation.loc[ticker].to_dict(),
                    )
                ),
            }
        )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["quality_score"] = pd.to_numeric(df["quality_score"], errors="coerce")
    df["roic_pct"] = pd.to_numeric(df["roic_pct"], errors="coerce")
    df = df.sort_values(
        ["admitted", "quality_score", "roic_pct"], ascending=False, na_position="last"
    )
    rank = np.cumsum(df["admitted"].to_numpy())
    df["candidate"] = df["admitted"] & (rank <= settings.rule.top_n)
    return df.set_index("ticker")


# ---------------------------------------------------------------------------
# Today's recommendations
# ---------------------------------------------------------------------------

REC_BUY = "🟢 Buy"
REC_WAIT = "🟠 Wait"
REC_ABOVE = "⚪ Above the band"
REC_EXPENSIVE = "🔴 Too expensive"
REC_NO_DATA = "⚫ No valuation data"
REC_ORDER = (REC_BUY, REC_WAIT, REC_ABOVE, REC_EXPENSIVE, REC_NO_DATA)
VALUATION_COLUMNS = {
    "max_pe_vs_median": "pe_vs_median",
    "max_forward_pe": "forward_pe",
    "max_peg": "peg",
}


def _positive(value: Any) -> float:
    try:
        v = float(value)
    except TypeError, ValueError:
        return np.nan
    return v if np.isfinite(v) and v > 0 else np.nan


def valuation_today(plan: QualityPlan, tickers: list[str]) -> pd.DataFrame:
    """Trailing P/E, its ratio to the 5-year median, forward P/E and PEG of ``tickers``.

    P/E vs median comes from the plan's point-in-time series (the same as the backtest:
    market cap / latest annual net income, current month) when it has one, else from Yahoo
    (Opportunity tab: price / TTM EPS vs its median over Yahoo's ~4 years). Forward P/E and
    PEG are Yahoo's (analyst estimates)."""
    from src.data import yf_client

    out = pd.DataFrame(
        np.nan, index=tickers, columns=["pe", "pe_median", "pe_vs_median", "forward_pe", "peg"]
    )
    if not tickers:
        return out
    infos = yf_client.fetch_many(tickers, yf_client.fetch_info).results
    for t, info in infos.items():
        out.loc[t, "forward_pe"] = _positive(info.get("forwardPE"))
        out.loc[t, "peg"] = _positive(info.get("pegRatio") or info.get("trailingPegRatio"))
        out.loc[t, "pe"] = _positive(info.get("trailingPE"))
    from_plan = []
    if plan.pe is not None and plan.pe_ratio is not None:
        for t in tickers:
            if t in plan.pe.columns:
                pe = plan.pe[t].dropna()
                ratio = plan.pe_ratio[t].dropna()
                if len(ratio) and len(pe) and ratio.index[-1] == pe.index[-1]:
                    out.loc[t, "pe"] = float(pe.iloc[-1])
                    out.loc[t, "pe_vs_median"] = float(ratio.iloc[-1])
                    out.loc[t, "pe_median"] = float(pe.iloc[-1] / ratio.iloc[-1])
                    from_plan.append(t)
    rest = [t for t in tickers if t not in from_plan]
    if rest:
        from src.analytics import opportunity

        metrics = yf_client.fetch_many(rest, opportunity.analyze_opportunity).results
        for t, m in metrics.items():
            out.loc[t, "pe_median"] = _positive(m.pe_median_5y)
            pe = _positive(m.pe_trailing)
            if np.isfinite(pe):
                out.loc[t, "pe"] = pe
            out.loc[t, "pe_vs_median"] = out.loc[t, "pe"] / out.loc[t, "pe_median"]
    return out


def recommendation(
    row: Mapping[str, Any], rule: qh.QualityRule, bands: list[float], rsi_threshold: float
) -> str:
    """Today's call for one candidate: valuation gates first, then the channel and RSI.

    🔴 a valuation gate is exceeded · ⚫ a gate is set but the figure is unknown · 🟢 at or
    below a lower band with the RSI above the threshold (the falling-knife guard is passed)
    · 🟠 below a band but the RSI is still at or under it · ⚪ above the shallowest band."""
    expensive, unknown = [], []
    for key, column in VALUATION_COLUMNS.items():
        bound = getattr(rule, key)
        if bound is None:
            continue
        value = row.get(column)
        if value is None or not np.isfinite(value):
            unknown.append(FILTER_LABELS[key])
        elif value > bound:
            expensive.append(FILTER_LABELS[key])
    if expensive:
        return f"{REC_EXPENSIVE} ({', '.join(expensive)})"
    if unknown:
        return f"{REC_NO_DATA} ({', '.join(unknown)})"
    z, rsi = row.get("channel_z"), row.get("rsi")
    if z is None or not np.isfinite(z):
        return REC_ABOVE
    for band in sorted(bands, reverse=True):
        if z <= -band:
            if rsi is not None and np.isfinite(rsi) and rsi > rsi_threshold:
                return f"{REC_BUY} (below -{band:g} std)"
            return f"{REC_WAIT}: RSI <= {rsi_threshold:g} (below -{band:g} std)"
    return f"{REC_ABOVE} (-{min(bands):g} std)" if bands else REC_ABOVE


def recommendation_rank(label: str) -> int:
    return next((i for i, p in enumerate(REC_ORDER) if label.startswith(p)), len(REC_ORDER))
