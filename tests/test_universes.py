import json

import pandas as pd
import pytest

from src.data import universes
from src.data.universes import (
    ScrapeError,
    UniverseName,
    listing_to_yahoo,
    normalize_ticker,
    parse_eurostoxx50_table,
    parse_sp100_table,
    resolve_eurostoxx_ticker,
)


@pytest.mark.parametrize(
    ("listing", "expected"),
    [
        ("Euronext Paris: AI", "AI.PA"),
        ("FWB: MUV2", "MUV2.DE"),
        ("Euronext Amsterdam: ASML", "ASML.AS"),
        ("BIT: ENEL", "ENEL.MI"),
        ("BMAD: ITX", "ITX.MC"),
        ("Euronext Brussels: ABI", "ABI.BR"),
        ("Nasdaq Helsinki: NDA FI", "NDA-FI.HE"),
    ],
)
def test_listing_to_yahoo_suffixes(listing, expected):
    assert listing_to_yahoo(listing) == expected


@pytest.mark.parametrize("listing", ["NYSE: X", "no-colon"])
def test_listing_to_yahoo_rejects_unknown(listing):
    with pytest.raises(ScrapeError):
        listing_to_yahoo(listing)


def test_resolve_eurostoxx_prefers_suffixed_ticker_column():
    assert resolve_eurostoxx_ticker("ads.de", "FWB: ADS") == "ADS.DE"
    assert resolve_eurostoxx_ticker("ADS", "FWB: ADS") == "ADS.DE"  # no suffix -> map listing
    assert resolve_eurostoxx_ticker(float("nan"), "Euronext Paris: MC") == "MC.PA"


def test_parse_sp100_converts_share_class_dots():
    symbols = [f"T{i}" for i in range(99)] + ["BRK.B", "BF.B"]
    table = pd.DataFrame({"Symbol": symbols, "Name": symbols, "Sector": "x"})
    noise = pd.DataFrame({"Year": range(50)})
    out = parse_sp100_table([noise, table])
    assert "BRK-B" in out and "BF-B" in out and len(out) == 101


def test_parse_sp100_rejects_truncated_table():
    table = pd.DataFrame({"Symbol": ["AAPL"] * 10, "Name": ["Apple"] * 10})
    with pytest.raises(ScrapeError):
        parse_sp100_table([table])


def test_parse_eurostoxx50_table():
    listings = [f"Euronext Paris: S{i}" for i in range(50)]
    table = pd.DataFrame(
        {"Ticker": [None] * 50, "Main listing": listings, "Name": [f"N{i}" for i in range(50)]}
    )
    out = parse_eurostoxx50_table([table])
    assert len(out) == 50 and out["S0.PA"] == "N0"


@pytest.mark.parametrize("raw", ["aapl", " brk-b ", "AI.PA", "^GSPC", "EURUSD=X"])
def test_normalize_ticker_accepts(raw):
    assert normalize_ticker(raw) == raw.strip().upper()


@pytest.mark.parametrize("raw", ["", "AAPL; rm", "a b", "TOOLONGTICKERSYMBOL"])
def test_normalize_ticker_rejects(raw):
    with pytest.raises(ValueError):
        normalize_ticker(raw)


def test_personal_watchlist_persistence_roundtrip(tmp_path):
    default_path = tmp_path / "watchlists.json"
    default_path.write_text(json.dumps({"personal_watchlist": {"tickers": {"MSFT": "Microsoft"}}}))
    user_path = tmp_path / "user_watchlist.json"

    tickers, source = universes.load_personal_watchlist(user_path, default_path)
    assert (tickers, source) == ({"MSFT": "Microsoft"}, "default")

    universes.save_personal_watchlist({"MSFT": "Microsoft", "AI.PA": "Air Liquide"}, user_path)
    tickers, source = universes.load_personal_watchlist(user_path, default_path)
    assert source == "user" and tickers["AI.PA"] == "Air Liquide"

    universes.reset_personal_watchlist(user_path)
    assert not user_path.exists()


def test_malformed_user_watchlist_falls_back_to_default(tmp_path):
    default_path = tmp_path / "watchlists.json"
    default_path.write_text(json.dumps({"personal_watchlist": {"tickers": {"MSFT": "Microsoft"}}}))
    user_path = tmp_path / "user_watchlist.json"
    user_path.write_text("{not json")
    assert universes.load_personal_watchlist(user_path, default_path)[1] == "default"


def test_get_universe_falls_back_when_scraping_fails(monkeypatch):
    def boom():
        raise ScrapeError("wikipedia down")

    monkeypatch.setattr(universes, "scrape_sp100", boom)
    uni = universes.get_universe(UniverseName.SP100)
    assert uni.source == "fallback"
    assert uni.warning and "wikipedia down" in uni.warning
    assert "BRK-B" in uni.tickers and len(uni.tickers) >= 90


def test_shipped_fallback_snapshots_are_consistent():
    cfg = universes.load_watchlists_config()
    assert len(cfg["personal_watchlist"]["tickers"]) >= 30
    assert len(cfg["sp100_fallback"]["tickers"]) >= 95
    es = cfg["eurostoxx50_fallback"]["tickers"]
    assert len(es) == 50
    assert all(any(t.endswith(s) for s in universes.KNOWN_SUFFIXES) for t in es)
