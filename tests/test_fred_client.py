"""FRED CSV parsing (offline)."""

import pytest

from src.data.fred_client import FredError, parse_fred_csv


def test_parse_drops_missing_prints():
    text = (
        "observation_date,CPIAUCSL\n2025-09-01,324.245\n2025-10-01,\n"
        "2025-11-01,.\n2025-12-01,326.031\n"
    )
    series = parse_fred_csv(text, "CPIAUCSL")
    assert series.tolist() == [324.245, 326.031]
    assert str(series.index[0].date()) == "2025-09-01"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("observation_date,OTHER\n2025-09-01,1.0\n", "no CPIAUCSL column"),
        ("observation_date,CPIAUCSL\n2025-09-01,.\n", "empty"),
    ],
)
def test_parse_errors(text, message):
    with pytest.raises(FredError, match=message):
        parse_fred_csv(text, "CPIAUCSL")
