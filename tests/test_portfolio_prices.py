"""justETF client (offline fake HTTP) and the justETF -> Yahoo price fallback."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest
import requests

from src.data import justetf_client as je
from src.portfolio import prices
from src.portfolio.prices import Price, latest_price, price_table

QUOTE = {
    "latestQuote": {"raw": 4.43, "localized": "4.43"},
    "latestQuoteDate": "2026-12-25",
    "quoteTradingVenue": "XETRA",
}
HISTORY = {
    "series": [
        {"date": "2026-12-02", "value": {"raw": 130.0}},
        {"date": "2026-12-01", "value": {"raw": 129.43}},
    ]
}


class FakeResponse:
    def __init__(self, status: int, payload: object) -> None:
        self.status_code, self._payload = status, payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> object:
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


@pytest.fixture(autouse=True)
def _clear_cache():
    je._quote.clear()
    je._history.clear()
    yield
    je._quote.clear()
    je._history.clear()


def _fake_get(monkeypatch, responses: list[FakeResponse]) -> list[dict]:
    calls: list[dict] = []

    def get(url, params=None, headers=None, timeout=None):
        calls.append({"url": url, "params": params})
        return responses.pop(0)

    monkeypatch.setattr(je.requests, "get", get)
    monkeypatch.setattr(je, "with_retry", lambda fn: fn())
    return calls


def test_isin_check():
    assert je.is_isin("IE000VAHT5T0") and je.is_isin(" us5949181045 ")
    assert not je.is_isin("MSFT") and not je.is_isin("") and not je.is_isin(None)
    assert not je.is_isin("IE000VAHT5TX")  # last character must be a digit


def test_quote_parsed_and_cached(monkeypatch):
    calls = _fake_get(monkeypatch, [FakeResponse(200, QUOTE)])
    q = je.fetch_eur_quote("ie000vaht5t0")
    assert q == je.EurQuote(4.43, date(2026, 12, 25), "XETRA")
    assert je.fetch_eur_quote("IE000VAHT5T0") == q  # second call served by the cache
    assert len(calls) == 1
    assert calls[0]["url"].endswith("/IE000VAHT5T0/quote")
    assert calls[0]["params"]["currency"] == "EUR"


def test_failures_return_none_and_are_not_cached(monkeypatch):
    calls = _fake_get(
        monkeypatch,
        [
            FakeResponse(404, {}),
            FakeResponse(500, {}),
            FakeResponse(200, ValueError("not json")),
            FakeResponse(200, {"latestQuote": {"raw": 0}}),
            FakeResponse(200, QUOTE),
        ],
    )
    for _ in range(4):
        assert je.fetch_eur_quote("IE000VAHT5T0") is None
    assert je.fetch_eur_quote("IE000VAHT5T0").price == 4.43
    assert len(calls) == 5
    assert je.fetch_eur_quote("NOT-AN-ISIN") is None  # no request at all
    assert len(calls) == 5


def test_history_parsed_sorted(monkeypatch):
    calls = _fake_get(monkeypatch, [FakeResponse(200, HISTORY), FakeResponse(200, {})])
    h = je.fetch_eur_history("IE00B4L5Y983", date(2026, 12, 1))
    assert list(h.index) == [pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02")]
    assert h.iloc[-1] == 130.0
    assert calls[0]["params"]["dateFrom"] == "2026-12-01"
    assert je.fetch_eur_history("IE00B4L5Y983", date(2026, 11, 1)) is None  # empty series


def test_latest_price_prefers_justetf_then_yahoo():
    def justetf(isin):
        return je.EurQuote(10.0, date(2026, 12, 28)) if isin == "IE00B4L5Y983" else None

    def yahoo(ticker):
        return Price(20.0, date(2026, 12, 24), prices.SOURCE_YAHOO) if ticker == "X.DE" else None

    assert latest_price("IE00B4L5Y983", "X.DE", justetf, yahoo).source == prices.SOURCE_JUSTETF
    assert latest_price("IE000VAHT5T0", "X.DE", justetf, yahoo).value == 20.0  # fallback
    assert latest_price(None, "X.DE", justetf, yahoo).value == 20.0
    assert latest_price("bad", None, justetf, yahoo) is None

    instruments = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "isin": ["IE00B4L5Y983", None, None],
            "ticker": [None, "X.DE", None],
            "pricing": ["market", "market", "manual"],
        }
    )
    t = price_table(instruments, justetf, yahoo).set_index("id")
    assert list(t.index) == [1, 2]  # manual instruments are valued by hand
    assert t.loc[1, "source"] == "justETF" and t.loc[2, "price"] == 20.0


def test_yahoo_price_converted_to_euros(monkeypatch):
    idx = pd.to_datetime(["2026-12-23", "2026-12-24"])
    data = {
        "VUSA.L": [100.0, 110.0],
        "EURGBP=X": [0.85, 0.88],
        "MSFT": [500.0, None],
        "EURUSD=X": [1.25, 1.25],
    }

    def closes(tickers, period):
        return pd.DataFrame({t: data[t] for t in tickers}, index=idx)

    currencies = {"VUSA.L": "GBP", "SEMB.L": "GBp", "MSFT": "USD"}
    monkeypatch.setattr(prices, "download_closes", closes)
    monkeypatch.setattr(
        prices, "fetch_quote_currency", lambda t: currencies[t].upper() if t in currencies else None
    )
    monkeypatch.setattr(prices, "fetch_info", lambda t: {"currency": currencies.get(t)})
    p = prices.yahoo_eur_price("VUSA.L")
    assert p.value == pytest.approx(110.0 / 0.88) and p.day == date(2026, 12, 24)
    assert prices.yahoo_eur_price("MSFT").value == pytest.approx(400.0)  # last valid close
    data["SEMB.L"] = [1000.0, 1000.0]  # pence
    assert prices.yahoo_eur_price("SEMB.L").value == pytest.approx(10.0 / 0.88)
    assert prices.yahoo_eur_price("UNKNOWN") is None
