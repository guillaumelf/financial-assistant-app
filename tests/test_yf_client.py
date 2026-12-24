import numpy as np
import pandas as pd
import pytest
import requests
from yfinance.exceptions import YFRateLimitError

from src.data import yf_client
from src.data.yf_client import (
    DataUnavailableError,
    extract_closes,
    fetch_many,
    flatten_columns,
    with_retry,
)

INDEX = pd.date_range("2025-01-01", periods=3, freq="D")


def test_flatten_columns_single_ticker_multiindex():
    cols = pd.MultiIndex.from_product([["Close", "Volume"], ["AAPL"]], names=["Price", "Ticker"])
    df = pd.DataFrame(np.ones((3, 2)), index=INDEX, columns=cols)
    flat = flatten_columns(df)
    assert list(flat.columns) == ["Close", "Volume"]


def test_flatten_columns_noop_on_flat_frame():
    df = pd.DataFrame({"Close": [1.0, 2.0, 3.0]}, index=INDEX)
    assert flatten_columns(df) is df


def test_extract_closes_multi_ticker():
    cols = pd.MultiIndex.from_product(
        [["Close", "Open"], ["SPY", "GLD"]], names=["Price", "Ticker"]
    )
    df = pd.DataFrame(np.arange(12, dtype=float).reshape(3, 4), index=INDEX, columns=cols)
    closes = extract_closes(df, ["SPY", "GLD", "MISSING"])
    assert list(closes.columns) == ["SPY", "GLD", "MISSING"]
    assert closes["SPY"].tolist() == [0.0, 4.0, 8.0]
    assert closes["MISSING"].isna().all()


def test_extract_closes_single_flat_ticker():
    df = pd.DataFrame({"Close": [1.0, 2.0, 3.0], "Open": [0.0, 0.0, 0.0]}, index=INDEX)
    closes = extract_closes(df, ["SPY"])
    assert list(closes.columns) == ["SPY"]


def test_with_retry_recovers_after_transient_errors():
    calls = {"n": 0}
    delays: list[float] = []

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise YFRateLimitError()
        return "ok"

    assert with_retry(flaky, attempts=3, base_delay=1.0, sleep=delays.append) == "ok"
    assert calls["n"] == 3
    assert len(delays) == 2
    assert 1.0 <= delays[0] <= 1.25 and 2.0 <= delays[1] <= 2.5  # exponential backoff + jitter


def test_with_retry_gives_up_after_max_attempts():
    def always_down():
        raise requests.ConnectionError("down")

    with pytest.raises(requests.ConnectionError):
        with_retry(always_down, attempts=2, sleep=lambda _: None)


def test_with_retry_does_not_retry_non_transient_errors():
    calls = {"n": 0}

    def broken():
        calls["n"] += 1
        raise KeyError("bad payload")

    with pytest.raises(KeyError):
        with_retry(broken, attempts=5, sleep=lambda _: None)
    assert calls["n"] == 1


def test_fetch_many_collects_results_failures_and_progress():
    def fetch(ticker: str) -> int:
        if ticker == "BAD":
            raise DataUnavailableError("no data")
        return len(ticker)

    progress: list[tuple[int, int]] = []
    out = fetch_many(
        ["AAPL", "BAD", "MSFT", "AAPL", " "],
        fetch,
        max_workers=2,
        on_progress=lambda done, total, _t: progress.append((done, total)),
    )
    assert out.results == {"AAPL": 4, "MSFT": 4}
    assert list(out.results) == ["AAPL", "MSFT"]  # caller order preserved, duplicates removed
    assert set(out.failures) == {"BAD"}
    assert "DataUnavailableError" in out.failures["BAD"]
    assert progress[-1] == (3, 3)


def test_fetch_many_propagates_unexpected_bugs():
    def buggy(_ticker: str) -> int:
        raise ZeroDivisionError

    with pytest.raises(ZeroDivisionError):
        fetch_many(["AAPL"], buggy)


def test_default_max_workers_respects_yahoo_rate_limits():
    assert yf_client.DEFAULT_MAX_WORKERS == 5


# ---------------------------------------------------------------------------
# Rate-limited (empty) Yahoo answers are retried and never cached
# ---------------------------------------------------------------------------


def fake_downloads(monkeypatch, answers):
    """``yf.download`` returning, call after call, closes for the tickers in ``answers``."""
    calls = []

    def download(tickers, **_kwargs):
        calls.append(list(tickers))
        served = answers[min(len(calls), len(answers)) - 1]
        data = {t: [1.0, 2.0, 3.0] if t in served else [np.nan] * 3 for t in tickers}
        frame = pd.DataFrame(data, index=INDEX)
        frame.columns = pd.MultiIndex.from_product([["Close"], frame.columns])
        return frame

    monkeypatch.setattr(yf_client.yf, "download", download)
    monkeypatch.setattr(yf_client.time, "sleep", lambda _s: None)
    yf_client._download_complete.clear()
    return calls


def test_empty_tickers_are_downloaded_again(monkeypatch):
    calls = fake_downloads(monkeypatch, [{"A"}, {"A", "B"}])
    closes = yf_client.download_closes(("A", "B"), "max")
    assert calls == [["A", "B"], ["B"]]  # only the missing ticker is retried
    assert closes.notna().all().all() and list(closes.columns) == ["A", "B"]


def test_incomplete_downloads_are_not_cached(monkeypatch):
    calls = fake_downloads(monkeypatch, [{"A"}])  # B never served (Yahoo blocking)
    first = yf_client.download_closes(("A", "B"), "max")
    assert first["B"].isna().all() and first["A"].notna().all()
    assert len(calls) == 1 + yf_client.MISSING_RETRIES
    yf_client.download_closes(("A", "B"), "max")
    assert len(calls) == 2 * (1 + yf_client.MISSING_RETRIES)  # downloaded again, not cached


def test_complete_downloads_are_cached(monkeypatch):
    calls = fake_downloads(monkeypatch, [{"A", "B"}])
    yf_client.download_closes(("A", "B"), "max")
    yf_client.download_closes(("A", "B"), "max")
    assert len(calls) == 1


def test_unknown_quote_currency_is_not_cached(monkeypatch):
    answers = iter([{}, {"currency": "eur"}])
    monkeypatch.setattr(yf_client, "fetch_info", lambda _t: next(answers))
    yf_client._quote_currency.clear()
    assert yf_client.fetch_quote_currency("ZZZ.DE") is None
    assert yf_client.fetch_quote_currency("ZZZ.DE") == "EUR"  # asked again, then cached
    assert yf_client.fetch_quote_currency("ZZZ.DE") == "EUR"
