"""Stock Picking Quality/Value: monthly DCA into quality stocks bought only on dips.

Every month the investor receives ``monthly_contribution`` USD.

* **Passive** — the cash buys the S&P 500 (benchmark ETF, treated as accumulating: total
  return, no tax before a sale).
* **Active** (one strategy per channel depth, e.g. -1 std and -2 std) — the cash waits
  (earning the T-bill return, taxed) until a stock of the quality pool is *cheap and
  turning up*:

  - cheap: its adjusted close is at or below the lower ``k`` std band of the linear
    regression channel fitted on the trailing ``channel_days`` trading days (point in
    time: only past prices are used);
  - turning up: its RSI crosses back above ``rsi_threshold`` that day (it was at or below
    it the day before) — no "falling knife" is bought while the RSI is still oversold.

  The signal is read at a close and executed at the next trading day's close. The
  available cash is spread over the stocks signalling that day so as to bring the
  portfolio as close as possible to equal weights (the most underweight first), without
  taking a line above ``max_position_weight`` of the portfolio value (default 30%) once
  the portfolio holds ``cap_from_lines`` lines (default 5; before that, no cap, so the
  first deposits are not left in cash): the cash that cannot be placed waits for the next
  signal. A line grown above the cap by its own rise is kept (no forced sale), just not
  reinforced.

  Which stocks may be bought, and when a line is sold, is decided by the caller: by default
  the point-in-time top 20 S&P 100 stocks by Quality Score (>= 60), a line being sold in
  full once its Quality Score falls below 60 (see :mod:`src.analytics.quality_history`).

Frictions follow a French taxable account at Interactive Brokers: IBKR Pro *Tiered*
commissions (monthly volume tiers, minimum and maximum per order, pass-through third-party
fees), an FX conversion fee for non-USD stocks, dividends paid in cash net of the flat
tax, the flat tax on realised gains (net of carried-forward losses) when a line is sold,
and values shown as liquidation values (flat tax on the unrealised net gain).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

logger = logging.getLogger(__name__)

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "stock_picking.json"
PASSIVE_KEY = "sp500_dca"
PASSIVE_LABEL = "S&P 500 DCA"
CASH_LABEL = "Cash"
BUY, SELL = "Buy", "Sell"
TRADE_COLUMNS = [
    "date",
    "side",
    "ticker",
    "amount_usd",
    "price_usd",
    "shares",
    "fee_usd",
    "gain_usd",
    "tax_usd",
    "reason",
]
DELISTED_DAYS = 10  # no price for this long: the line is sold at its last close


class StockPickingConfigError(ValueError):
    """Invalid ``config/stock_picking.json``."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeeSchedule:
    """IBKR Pro Tiered commission schedule for one quote currency."""

    kind: str  # "per_share" (rate per share) or "pct_value" (rate on trade value)
    tiers: tuple[tuple[float, float], ...]  # (monthly volume upper bound, rate), inf last
    min_per_order: float  # in the quote currency
    max_pct_of_value: float
    third_party_per_share: float = 0.0
    pass_through_pct_of_commission: float = 0.0

    def commission(self, shares: float, value: float, month_volume: float) -> float:
        """Commission of one order in the quote currency, ``month_volume`` traded before it
        (shares or trade value, depending on ``kind``). Rates are marginal: each part of the
        order pays the rate of the volume band it falls in."""
        size = shares if self.kind == "per_share" else value
        raw, low = 0.0, month_volume
        remaining = size
        for upper, rate in self.tiers:
            if remaining <= 0:
                break
            band = max(0.0, min(remaining, upper - low))
            raw += band * rate
            remaining -= band
            low += band
        fee = max(raw, self.min_per_order)
        fee = min(fee, self.max_pct_of_value * value)  # the cap wins over the minimum
        fee *= 1.0 + self.pass_through_pct_of_commission
        return fee + self.third_party_per_share * shares

    def volume(self, shares: float, value: float) -> float:
        return shares if self.kind == "per_share" else value


@dataclass(frozen=True)
class FxFee:
    pct_of_value: float
    min_usd: float

    def fee(self, value_usd: float) -> float:
        return max(self.pct_of_value * value_usd, self.min_usd)


@dataclass(frozen=True)
class ActiveStrategy:
    key: str
    label: str
    std: float  # buy at or below the lower ``std`` band


@dataclass(frozen=True)
class PickingConfig:
    default_pool: dict[str, str]
    benchmark: str
    cash_proxy: str | None
    monthly_contribution: float
    tax_rate: float
    channel_days: int
    rsi_window: int
    rsi_threshold: float
    min_order_usd: float
    default_years: int
    strategies: tuple[ActiveStrategy, ...]
    fees: dict[str, FeeSchedule]
    fx_fee: FxFee
    default_strategy: dict = field(default_factory=dict)
    yahoo_lag_days: int = 90
    min_score_coverage: float = 0.8
    share_class_preference: tuple[str, ...] = ()
    cik_predecessors: dict[str, tuple[int, ...]] = field(default_factory=dict)
    max_position_weight: float = 1.0  # a buy never takes a line above this share...
    cap_from_lines: int = 0  # ...once the portfolio holds at least this many lines

    def schedule(self, currency: str) -> FeeSchedule:
        return self.fees.get(currency) or self.fees["EUR"]


def _schedule(raw: Mapping) -> FeeSchedule:
    tiers = tuple(
        (float("inf") if upper is None else float(upper), float(rate))
        for upper, rate in raw["tiers"]
    )
    return FeeSchedule(
        kind=str(raw["kind"]),
        tiers=tiers,
        min_per_order=float(raw["min_per_order"]),
        max_pct_of_value=float(raw["max_pct_of_value"]),
        third_party_per_share=float(raw.get("third_party_per_share", 0.0)),
        pass_through_pct_of_commission=float(raw.get("pass_through_pct_of_commission", 0.0)),
    )


def parse_config(raw: Mapping) -> PickingConfig:
    fees_raw = raw["fees"]
    cfg = PickingConfig(
        default_pool={str(k): str(v) for k, v in raw["default_pool"].items()},
        benchmark=str(raw["benchmark"]),
        cash_proxy=raw.get("cash_proxy"),
        monthly_contribution=float(raw["monthly_contribution"]),
        tax_rate=float(raw["tax_rate"]),
        channel_days=int(raw["channel_days"]),
        rsi_window=int(raw["rsi_window"]),
        rsi_threshold=float(raw["rsi_threshold"]),
        min_order_usd=float(raw.get("min_order_usd", 0.0)),
        max_position_weight=float(raw.get("max_position_weight", 1.0)),
        cap_from_lines=int(raw.get("cap_from_lines", 0)),
        default_years=int(raw.get("default_years", 10)),
        strategies=tuple(
            ActiveStrategy(str(s["key"]), str(s["label"]), float(s["std"]))
            for s in raw["strategies"]
        ),
        fees={k: _schedule(v) for k, v in fees_raw.items() if k not in ("fx", "_comment")},
        fx_fee=FxFee(float(fees_raw["fx"]["pct_of_value"]), float(fees_raw["fx"]["min_usd"])),
        default_strategy={
            k: v for k, v in raw.get("default_strategy", {}).items() if not k.startswith("_")
        },
        yahoo_lag_days=int(raw.get("yahoo_lag_days", 90)),
        min_score_coverage=float(raw.get("min_score_coverage", 0.8)),
        share_class_preference=tuple(raw.get("share_class_preference", ())),
        cik_predecessors={
            str(k): tuple(int(c) for c in v)
            for k, v in raw.get("cik_predecessors", {}).items()
            if not str(k).startswith("_")
        },
    )
    validate_config(cfg)
    return cfg


def validate_config(cfg: PickingConfig) -> None:
    if not cfg.default_pool:
        raise StockPickingConfigError("default_pool is empty")
    if cfg.monthly_contribution <= 0:
        raise StockPickingConfigError("monthly_contribution must be positive")
    if not 0 <= cfg.tax_rate < 1:
        raise StockPickingConfigError("tax_rate must be in [0, 1)")
    if cfg.channel_days < 20 or cfg.rsi_window < 2:
        raise StockPickingConfigError("channel_days >= 20 and rsi_window >= 2 are required")
    if not cfg.strategies or any(s.std <= 0 for s in cfg.strategies):
        raise StockPickingConfigError("strategies need a positive 'std'")
    if not 0.05 <= cfg.max_position_weight <= 1:
        raise StockPickingConfigError("max_position_weight must be between 0.05 and 1")
    if "USD" not in cfg.fees or "EUR" not in cfg.fees:
        raise StockPickingConfigError("fees need 'USD' and 'EUR' schedules")
    for cur, sched in cfg.fees.items():
        if sched.kind not in ("per_share", "pct_value"):
            raise StockPickingConfigError(f"fees.{cur}.kind must be per_share or pct_value")
        if not sched.tiers or sched.tiers[-1][0] != float("inf"):
            raise StockPickingConfigError(f"fees.{cur}: the last tier needs a null bound")


def load_config(path: Path = CONFIG_PATH) -> PickingConfig:
    with path.open(encoding="utf-8") as fh:
        return parse_config(json.load(fh))


# ---------------------------------------------------------------------------
# Point-in-time signals
# ---------------------------------------------------------------------------


def rolling_channel(close: pd.Series, window: int) -> pd.DataFrame:
    """Trailing linear regression channel at every date (``Trend`` and residual ``Std`` of
    the fit on the last ``window`` closes, evaluated at the window's last point). Same maths
    as :func:`src.analytics.opportunity.fit_regression_channel` (OLS on the trading-day
    ordinal, population std of the residuals), computed with rolling sums."""
    y = close.astype(float)
    n = float(window)
    j = pd.Series(np.arange(len(y), dtype=float), index=y.index)
    s_y = y.rolling(window).sum()
    s_yy = (y * y).rolling(window).sum()
    s_jy = (j * y).rolling(window).sum()
    start = j - (window - 1)  # ordinal of the window's first point
    s_xy = s_jy - start * s_y  # sum of x * y with x = 0 .. n-1 inside the window
    s_x = n * (n - 1) / 2
    s_xx = (n - 1) * n * (2 * n - 1) / 6
    var_x = s_xx / n - (s_x / n) ** 2
    mean_y = s_y / n
    cov = s_xy / n - (s_x / n) * mean_y
    slope = cov / var_x
    trend = mean_y + slope * ((n - 1) - s_x / n)
    var_res = (s_yy / n - mean_y**2) - slope**2 * var_x
    std = np.sqrt(var_res.clip(lower=0.0))
    return pd.DataFrame({"Trend": trend, "Std": std})


def rsi_series(close: pd.Series, window: int = 14) -> pd.Series:
    """RSI with simple rolling means of gains/losses (as :func:`opportunity.rsi`)."""
    delta = close.astype(float).diff()
    gain = delta.clip(lower=0.0).rolling(window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window).mean()
    rs = gain / loss
    out = 100 - 100 / (1 + rs)
    out = out.where(loss != 0, np.where(gain > 0, 100.0, 50.0))
    return out.where(gain.notna() & loss.notna())


def buy_signals(close: pd.Series, std: float, cfg: PickingConfig) -> pd.Series:
    """True on the closes where the stock is at or below its lower ``std`` band and its RSI
    crosses back above the threshold (bullish reversal)."""
    channel = rolling_channel(close, cfg.channel_days)
    lower = channel["Trend"] - std * channel["Std"]
    in_zone = close <= lower
    rsi = rsi_series(close, cfg.rsi_window)
    crossed = (rsi.shift(1) <= cfg.rsi_threshold) & (rsi > cfg.rsi_threshold)
    return (in_zone & crossed & lower.notna()).fillna(False).astype(bool)


# ---------------------------------------------------------------------------
# Market inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PickingMarket:
    """Daily inputs on the benchmark's trading calendar.

    ``signal_close``: adjusted closes in the quote currency (signals, own calendar).
    ``price_usd``: split-adjusted closes in USD (execution and valuation, forward-filled).
    ``dividend_usd``: cash dividend per share in USD on its ex-date (0 elsewhere).
    ``benchmark``: benchmark adjusted close (accumulating ETF). ``cash_return``: daily
    return of the cash proxy (0 when unavailable).
    """

    signal_close: dict[str, pd.Series]
    price_usd: pd.DataFrame
    dividend_usd: pd.DataFrame
    fx_usd: pd.DataFrame  # USD per unit of each ticker's quote currency
    currency: dict[str, str]
    benchmark: pd.Series
    cash_return: pd.Series
    names: dict[str, str] = field(default_factory=dict)

    @property
    def tickers(self) -> list[str]:
        return list(self.price_usd.columns)


def signals_on_calendar(
    market: PickingMarket, std: float, cfg: PickingConfig, calendar: pd.DatetimeIndex
) -> pd.DataFrame:
    """Buy signals mapped onto ``calendar``: a signal on a stock's own trading day lands on
    the first calendar day on or after it (exchange holidays differ)."""
    out = pd.DataFrame(False, index=calendar, columns=market.tickers)
    for ticker in market.tickers:
        sig = buy_signals(market.signal_close[ticker], std, cfg)
        dates = sig.index[sig.to_numpy()]
        if len(dates) == 0:
            continue
        pos = calendar.searchsorted(dates)
        pos = pos[pos < len(calendar)]
        out.iloc[np.unique(pos), out.columns.get_loc(ticker)] = True
    return out


# ---------------------------------------------------------------------------
# Allocation
# ---------------------------------------------------------------------------


def _fill(values: np.ndarray, cash: float) -> np.ndarray:
    order = np.sort(values)
    level = order[0] + cash
    for i in range(1, len(order) + 1):
        level = (cash + order[:i].sum()) / i
        if i == len(order) or level <= order[i]:
            break
    return np.clip(level - values, 0.0, None)


def water_fill(values: np.ndarray, cash: float, caps: np.ndarray | None = None) -> np.ndarray:
    """Split ``cash`` so the smallest positions are topped up first towards a common level
    (equal weights among the receivers when the cash allows it). With ``caps`` (the most
    each position may receive), a capped position stops there and the rest of the cash
    goes on filling the others; what nobody can take is left unspent."""
    values = np.asarray(values, dtype=float)
    out = np.zeros_like(values)
    if cash <= 0 or len(values) == 0:
        return out
    if caps is None:
        return _fill(values, cash)
    room = np.clip(np.asarray(caps, dtype=float), 0.0, None)
    open_ = room > 1e-9
    left = float(cash)
    while left > 1e-9 and open_.any():
        idx = np.flatnonzero(open_)
        give = _fill(values[idx] + out[idx], left)
        over = give >= room[idx] - out[idx] - 1e-9
        if not over.any():
            out[idx] += give
            break
        hit = idx[over]  # capped lines take their room and leave the fill
        left -= float((room[hit] - out[hit]).sum())
        out[hit] = room[hit]
        open_[hit] = False
    return out


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


@dataclass
class _Book:
    """State of one active strategy."""

    tickers: list[str]
    cash: float = 0.0
    shares: np.ndarray = field(default_factory=lambda: np.zeros(0))
    basis: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fees: float = 0.0
    taxes: float = 0.0
    loss_carryforward: float = 0.0  # realised net losses, offset against later gains
    month_volume: dict[str, float] = field(default_factory=dict)

    def liquidation_tax(self, market_value: float, rate: float) -> float:
        gain = market_value - float(self.basis.sum()) - self.loss_carryforward
        return rate * max(gain, 0.0)

    def __post_init__(self) -> None:
        self.shares = np.zeros(len(self.tickers))
        self.basis = np.zeros(len(self.tickers))


@dataclass(frozen=True)
class StrategyResult:
    key: str
    label: str
    value: pd.Series  # liquidation value (after the flat tax on unrealised gains)
    invested: pd.Series  # cumulative contributions
    cash: pd.Series
    holdings: pd.Series  # final market value per ticker (USD)
    trades: pd.DataFrame  # date, side, ticker, amount_usd, price_usd, shares, fee_usd, ...
    fees: float
    taxes: float  # flat tax paid along the way (dividends, cash interest, realised gains)

    @property
    def final_tax(self) -> float:
        """Flat tax that liquidating everything on the last day would cost."""
        gross = float(self.holdings.sum()) + float(self.cash.iloc[-1])
        return gross - float(self.value.iloc[-1])


@dataclass(frozen=True)
class PickingResult:
    cfg: PickingConfig
    start: pd.Timestamp
    end: pd.Timestamp
    strategies: dict[str, StrategyResult]
    contribution_dates: pd.DatetimeIndex
    names: dict[str, str]

    def metrics(self) -> pd.DataFrame:
        rows = []
        for res in self.strategies.values():
            final = float(res.value.iloc[-1])
            invested = float(res.invested.iloc[-1])
            rows.append(
                {
                    "strategy": res.label,
                    "final_value_usd": final,
                    "invested_usd": invested,
                    "gain_before_tax_usd": final + res.final_tax - invested,
                    "gain_usd": final - invested,
                    "cash_usd": float(res.cash.iloc[-1]),
                    "xirr_pct": 100
                    * xirr(
                        self.contribution_dates,
                        self.cfg.monthly_contribution,
                        res.value.index[-1],
                        final,
                    ),
                    "max_drawdown_pct": 100
                    * float(drawdown(time_weighted_index(res.value, res.invested)).min()),
                    "buys": int((res.trades["side"] == BUY).sum()) if len(res.trades) else 0,
                    "sells": int((res.trades["side"] == SELL).sum()) if len(res.trades) else 0,
                    "fees_usd": res.fees,
                    "taxes_paid_usd": res.taxes,
                    "tax_if_sold_usd": res.final_tax,
                }
            )
        return pd.DataFrame(rows).set_index("strategy")

    def composition(self, key: str) -> pd.Series:
        """Final market value per holding plus idle cash (USD), largest first."""
        res = self.strategies[key]
        comp = res.holdings[res.holdings > 0].sort_values(ascending=False)
        cash = float(res.cash.iloc[-1])
        if cash > 0.005:
            comp = pd.concat([comp, pd.Series({CASH_LABEL: cash})])
        return comp


def contribution_days(calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First trading day of each month."""
    months = calendar.to_period("M")
    first = np.r_[True, months[1:] != months[:-1]]
    return calendar[first]


def time_weighted_index(value: pd.Series, invested: pd.Series) -> pd.Series:
    """Growth of 1 that ignores the deposits (they are not performance)."""
    flows = invested.diff().fillna(invested.iloc[0])
    prev = value.shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(prev > 0, (value - flows) / prev, 1.0)
    return pd.Series(np.cumprod(np.nan_to_num(r, nan=1.0, posinf=1.0)), index=value.index)


def drawdown(index: pd.Series) -> pd.Series:
    return index / index.cummax() - 1.0


def xirr(dates: pd.DatetimeIndex, amount: float, end: pd.Timestamp, final_value: float) -> float:
    """Annual money-weighted return of monthly deposits of ``amount`` worth ``final_value``
    at ``end``."""
    if len(dates) == 0 or final_value <= 0:
        return np.nan
    years = np.asarray((end - dates).days, dtype=float) / 365.25

    def npv(rate: float) -> float:
        return final_value - amount * np.sum((1 + rate) ** years)

    try:
        return float(brentq(npv, -0.99, 10.0))
    except ValueError:
        return np.nan


def _buy(
    book: _Book,
    i: int,
    amount: float,
    price_usd: float,
    currency: str,
    fx: float,
    cfg: PickingConfig,
) -> tuple[float, float]:
    """Spend ``amount`` USD (fees included) on asset ``i``; returns (shares, fee_usd)."""
    sched = cfg.schedule(currency)
    fx_fee = cfg.fx_fee.fee(amount) if currency != "USD" else 0.0
    gross = amount - fx_fee
    shares_est = gross / price_usd
    local_value = gross / fx
    commission = (
        sched.commission(shares_est, local_value, book.month_volume.get(currency, 0.0)) * fx
    )
    net = gross - commission
    if net <= 0:
        return 0.0, 0.0
    shares = net / price_usd
    book.month_volume[currency] = book.month_volume.get(currency, 0.0) + sched.volume(
        shares, net / fx
    )
    fee = fx_fee + commission
    book.shares[i] += shares
    book.basis[i] += amount  # French cost basis includes the fees
    book.cash -= amount
    book.fees += fee
    return shares, fee


def _sell(
    book: _Book,
    i: int,
    price_usd: float,
    currency: str,
    fx: float,
    cfg: PickingConfig,
    tax_rate: float,
) -> dict[str, float]:
    """Sell the whole line ``i`` at ``price_usd``; the flat tax applies to the realised gain
    net of carried-forward losses (French rule). Returns proceeds, fee, gain and tax."""
    shares = float(book.shares[i])
    gross = shares * price_usd
    sched = cfg.schedule(currency)
    commission = sched.commission(shares, gross / fx, book.month_volume.get(currency, 0.0)) * fx
    book.month_volume[currency] = book.month_volume.get(currency, 0.0) + sched.volume(
        shares, gross / fx
    )
    fx_fee = cfg.fx_fee.fee(gross) if currency != "USD" else 0.0
    fee = min(commission + fx_fee, gross)
    proceeds = gross - fee
    gain = proceeds - float(book.basis[i])
    if gain >= 0:
        used = min(book.loss_carryforward, gain)
        book.loss_carryforward -= used
        tax = tax_rate * (gain - used)
    else:
        book.loss_carryforward += -gain
        tax = 0.0
    book.shares[i] = 0.0
    book.basis[i] = 0.0
    book.cash += proceeds - tax
    book.fees += fee
    book.taxes += tax
    return {"proceeds": proceeds, "fee": fee, "gain": gain, "tax": tax, "shares": shares}


def simulate(
    market: PickingMarket,
    cfg: PickingConfig,
    start: pd.Timestamp,
    end: pd.Timestamp,
    tax_rate: float | None = None,
    buyable: pd.DataFrame | None = None,
    sell: pd.DataFrame | None = None,
) -> PickingResult:
    """Run the passive DCA and every active strategy between ``start`` and ``end``.

    ``buyable`` (optional, dates x tickers): a buy signal only counts where it is True
    (e.g. the stock is in the point-in-time quality top N). ``sell`` (optional): a held
    line is sold in full at the next close where it is True (e.g. its Quality Score fell
    below the threshold). Lines whose quote disappears are sold at their last close."""
    tax = cfg.tax_rate if tax_rate is None else tax_rate
    calendar = market.benchmark.loc[start:end].dropna().index
    if len(calendar) < 2:
        raise ValueError("The simulation window needs at least two trading days")
    deposits = contribution_days(calendar)
    is_deposit = calendar.isin(deposits)
    tickers = market.tickers
    prices = market.price_usd.reindex(calendar).ffill(limit=5).to_numpy()
    divs = market.dividend_usd.reindex(calendar).fillna(0.0).to_numpy()
    fx = market.fx_usd.reindex(calendar).ffill().bfill().to_numpy()
    cash_ret = market.cash_return.reindex(calendar).fillna(0.0).to_numpy()
    bench = market.benchmark.reindex(calendar).to_numpy()
    currencies = [market.currency.get(t, "USD") for t in tickers]
    months = calendar.to_period("M")
    can_buy = (
        buyable.reindex(index=calendar, columns=tickers).fillna(False).to_numpy(dtype=bool)
        if buyable is not None
        else np.ones((len(calendar), len(tickers)), dtype=bool)
    )
    must_sell = (
        sell.reindex(index=calendar, columns=tickers).fillna(False).to_numpy(dtype=bool)
        if sell is not None
        else np.zeros((len(calendar), len(tickers)), dtype=bool)
    )
    raw_prices = market.price_usd.reindex(calendar).to_numpy()
    last_seen = np.full(len(tickers), -1)

    # --- passive: S&P 500 DCA (accumulating ETF, no tax before the sale) ---
    p_book = _Book([cfg.benchmark])
    p_value, p_cash = np.zeros(len(calendar)), np.zeros(len(calendar))
    p_trades: list[dict] = []
    # --- active strategies ---
    books = {s.key: _Book(list(tickers)) for s in cfg.strategies}
    signals = {
        s.key: signals_on_calendar(market, s.std, cfg, calendar).to_numpy() & can_buy
        for s in cfg.strategies
    }
    values = {s.key: np.zeros(len(calendar)) for s in cfg.strategies}
    cash_hist = {s.key: np.zeros(len(calendar)) for s in cfg.strategies}
    trades: dict[str, list[dict]] = {s.key: [] for s in cfg.strategies}
    invested = np.zeros(len(calendar))
    total_in = 0.0

    for t, day in enumerate(calendar):
        new_month = t == 0 or months[t] != months[t - 1]
        quoted = np.isfinite(raw_prices[t])
        last_seen[quoted] = t
        if is_deposit[t]:
            total_in += cfg.monthly_contribution
        invested[t] = total_in

        # Passive: buy the benchmark with the whole contribution.
        if new_month:
            p_book.month_volume.clear()
        if is_deposit[t]:
            p_book.cash += cfg.monthly_contribution
            shares, fee = _buy(p_book, 0, p_book.cash, bench[t], "USD", 1.0, cfg)
            p_trades.append(
                {
                    "date": day,
                    "side": BUY,
                    "ticker": cfg.benchmark,
                    "amount_usd": cfg.monthly_contribution,
                    "price_usd": bench[t],
                    "shares": shares,
                    "fee_usd": fee,
                }
            )
        mv = p_book.shares[0] * bench[t]
        p_value[t] = p_book.cash + mv - tax * max(mv - p_book.basis[0], 0.0)
        p_cash[t] = p_book.cash

        for s in cfg.strategies:
            book = books[s.key]
            if new_month:
                book.month_volume.clear()
            # Idle cash earns the T-bill return, taxed as it accrues.
            interest = book.cash * cash_ret[t]
            if interest > 0:
                book.taxes += tax * interest
                interest *= 1 - tax
            book.cash += interest
            # Dividends on the ex-date, net of the flat tax.
            paid = float(np.nansum(book.shares * divs[t]))
            if paid > 0:
                book.taxes += tax * paid
                book.cash += paid * (1 - tax)
            if is_deposit[t]:
                book.cash += cfg.monthly_contribution
            # Sales first: quality lost (yesterday's flag) or quote gone (delisted).
            for i in np.flatnonzero(book.shares > 0):
                gone = (
                    last_seen[i] >= 0
                    and not quoted[i]
                    and (day - calendar[last_seen[i]]).days > DELISTED_DAYS
                )
                flagged = t > 0 and must_sell[t - 1, i] and np.isfinite(prices[t, i])
                if not (gone or flagged):
                    continue
                price = prices[t, i] if flagged else raw_prices[last_seen[i], i]
                done = _sell(book, i, price, currencies[i], fx[t, i], cfg, tax)
                trades[s.key].append(
                    {
                        "date": day,
                        "side": SELL,
                        "ticker": tickers[i],
                        "amount_usd": done["proceeds"],
                        "price_usd": price,
                        "shares": done["shares"],
                        "fee_usd": done["fee"],
                        "gain_usd": done["gain"],
                        "tax_usd": done["tax"],
                        "reason": "Quality Score below threshold"
                        if flagged
                        else "No longer quoted",
                    }
                )
            # Execute yesterday's signals at today's close with all the cash.
            if t > 0:
                live = signals[s.key][t - 1] & np.isfinite(prices[t])
                if live.any() and book.cash >= cfg.min_order_usd:
                    idx = np.flatnonzero(live)
                    current = book.shares[idx] * prices[t, idx]
                    # No line above max_position_weight of the portfolio after the buys,
                    # once it holds cap_from_lines lines (no cap while it is being built).
                    held = book.shares * np.nan_to_num(prices[t])
                    total = float(held.sum()) + book.cash
                    caps = (
                        np.clip(cfg.max_position_weight * total - current, 0.0, None)
                        if int((book.shares > 1e-12).sum()) >= cfg.cap_from_lines
                        else None
                    )
                    alloc = water_fill(current, book.cash, caps)
                    keep = alloc >= cfg.min_order_usd
                    if keep.any() and (~keep).any():  # small slices go to the others
                        alloc = np.where(keep, alloc, 0.0)
                        if caps is None:
                            alloc *= book.cash / alloc.sum()
                        else:
                            alloc += water_fill(
                                current + alloc,
                                book.cash - alloc.sum(),
                                np.where(keep, caps - alloc, 0.0),
                            )
                    if keep.any():
                        for i, amount in zip(idx, alloc, strict=True):
                            if amount <= 0:
                                continue
                            shares, fee = _buy(
                                book, i, amount, prices[t, i], currencies[i], fx[t, i], cfg
                            )
                            trades[s.key].append(
                                {
                                    "date": day,
                                    "side": BUY,
                                    "ticker": tickers[i],
                                    "amount_usd": amount,
                                    "price_usd": prices[t, i],
                                    "shares": shares,
                                    "fee_usd": fee,
                                }
                            )
                        book.cash = max(book.cash, 0.0)
            held_value = np.where(np.isfinite(prices[t]), book.shares * prices[t], 0.0)
            mv = float(held_value.sum())
            values[s.key][t] = book.cash + mv - book.liquidation_tax(mv, tax)
            cash_hist[s.key][t] = book.cash

    last_prices = np.where(np.isfinite(prices[-1]), prices[-1], 0.0)
    inv = pd.Series(invested, index=calendar)
    results = {
        PASSIVE_KEY: StrategyResult(
            PASSIVE_KEY,
            PASSIVE_LABEL,
            pd.Series(p_value, index=calendar),
            inv,
            pd.Series(p_cash, index=calendar),
            pd.Series({cfg.benchmark: p_book.shares[0] * bench[-1]}),
            pd.DataFrame(p_trades, columns=TRADE_COLUMNS),
            p_book.fees,
            0.0,
        )
    }
    for s in cfg.strategies:
        book = books[s.key]
        results[s.key] = StrategyResult(
            s.key,
            s.label,
            pd.Series(values[s.key], index=calendar),
            inv,
            pd.Series(cash_hist[s.key], index=calendar),
            pd.Series(book.shares * last_prices, index=tickers),
            pd.DataFrame(trades[s.key], columns=TRADE_COLUMNS),
            book.fees,
            book.taxes,
        )
    return PickingResult(cfg, calendar[0], calendar[-1], results, deposits, market.names)


# ---------------------------------------------------------------------------
# Loading from Yahoo Finance
# ---------------------------------------------------------------------------


def to_calendar(events: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """Sum dated amounts (e.g. dividends on a foreign ex-date) onto the first calendar day on
    or after each date; amounts after the calendar's end are dropped."""
    events = events[events != 0].dropna()
    pos = calendar.searchsorted(events.index)
    keep = pos < len(calendar)
    out = pd.Series(0.0, index=calendar)
    if keep.any():
        sums = pd.Series(events.to_numpy()[keep]).groupby(pos[keep]).sum()
        out.iloc[sums.index.to_numpy()] = sums.to_numpy()
    return out


def _fx_pair(currency: str) -> tuple[str | None, float]:
    """Yahoo FX ticker giving USD per unit, and a scale (GBp = pence)."""
    if currency == "USD":
        return None, 1.0
    if currency == "GBp":
        return "GBPUSD=X", 0.01
    return f"{currency.upper()}USD=X", 1.0


def load_market(
    cfg: PickingConfig,
    pool: Mapping[str, str],
    on_progress=None,
) -> tuple[PickingMarket, dict[str, str]]:
    """Fetch the pool, the benchmark and the cash proxy. Returns the market and the tickers
    that could not be loaded (with the reason)."""
    from src.data import yf_client

    tickers = list(pool)
    batch = yf_client.fetch_many(tickers, yf_client.fetch_trading_history, on_progress=on_progress)
    failures = dict(batch.failures)
    loaded = list(batch.results)
    if not loaded:
        raise ValueError("None of the pool's tickers could be loaded from Yahoo Finance")
    bench = yf_client.fetch_trading_history(cfg.benchmark)["Adj Close"]
    cash_return = pd.Series(0.0, index=bench.index)
    if cfg.cash_proxy:
        try:
            cash_close = yf_client.fetch_trading_history(cfg.cash_proxy)["Adj Close"]
            cash_return = cash_close.pct_change().reindex(bench.index).fillna(0.0)
        except yf_client.TICKER_ERRORS as exc:
            logger.warning("Cash proxy %s unavailable: %s", cfg.cash_proxy, exc)

    calendar = bench.dropna().index
    currency = {t: yf_client.fetch_quote_currency(t) or "USD" for t in loaded}
    fx_cache: dict[str, pd.Series] = {}
    fx_cols, price_cols, div_cols, signal_close = {}, {}, {}, {}
    for t in loaded:
        hist = batch.results[t]
        pair, scale = _fx_pair(currency[t])
        if pair is None:
            rate = pd.Series(1.0, index=calendar.union(hist.index))
        else:
            if pair not in fx_cache:
                fx_cache[pair] = yf_client.download_closes((pair,))[pair].dropna()
            rate = fx_cache[pair].reindex(calendar.union(hist.index)).ffill().bfill() * scale
        rate_on_hist = rate.reindex(hist.index)
        signal_close[t] = hist["Adj Close"].dropna()
        price_cols[t] = (hist["Close"] * rate_on_hist).reindex(calendar).ffill(limit=5)
        div_cols[t] = to_calendar(hist["Dividends"].fillna(0.0) * rate_on_hist, calendar)
        fx_cols[t] = rate.reindex(calendar)

    market = PickingMarket(
        signal_close=signal_close,
        price_usd=pd.DataFrame(price_cols),
        dividend_usd=pd.DataFrame(div_cols),
        fx_usd=pd.DataFrame(fx_cols),
        currency=currency,
        benchmark=bench.dropna(),
        cash_return=cash_return,
        names={t: pool[t] for t in loaded},
    )
    return market, failures


def default_start(end: pd.Timestamp, cfg: PickingConfig) -> pd.Timestamp:
    return end - pd.DateOffset(years=cfg.default_years)


def current_status(market: PickingMarket, cfg: PickingConfig) -> pd.DataFrame:
    """Where each pool stock stands at its last close: position in its 3-year channel
    (in standard deviations) and RSI."""
    rows = []
    for ticker in market.tickers:
        close = market.signal_close[ticker]
        channel = rolling_channel(close, cfg.channel_days).iloc[-1]
        z = (
            (close.iloc[-1] - channel["Trend"]) / channel["Std"]
            if np.isfinite(channel["Std"]) and channel["Std"] > 0
            else np.nan
        )
        row = {
            "ticker": ticker,
            "name": market.names.get(ticker, ticker),
            "date": close.index[-1],
            "channel_z": float(z),
            "rsi": float(rsi_series(close, cfg.rsi_window).iloc[-1]),
        }
        rows.append(row)
    return pd.DataFrame(rows).set_index("ticker")
