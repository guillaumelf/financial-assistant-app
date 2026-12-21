from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.ui.common import Gradient, _cell_style, clicked_ticker, incomplete_rows, style_table


def test_cell_style_bounds_and_reverse():
    low = _cell_style(0.0, Gradient(0, 10))
    high = _cell_style(10.0, Gradient(0, 10))
    assert low.startswith("background-color: rgb(165, 0, 38)")  # RdYlGn red end
    assert high.startswith("background-color: rgb(0, 104, 55)")  # RdYlGn green end
    assert _cell_style(10.0, Gradient(0, 10, reverse=True)) == low
    assert _cell_style(99.0, Gradient(0, 10)) == high  # clipped to the fixed bound


def test_cell_style_text_contrast_and_missing():
    assert "color: #ffffff" in _cell_style(0.0, Gradient(0, 10))  # dark red -> white text
    assert "color: #1f2328" in _cell_style(5.0, Gradient(0, 10))  # yellow mid -> dark text
    assert _cell_style(np.nan, Gradient(0, 10)) == ""
    assert _cell_style("N/A", Gradient(0, 10)) == ""


def test_style_table_formats_na():
    df = pd.DataFrame({"Ticker": ["A", "B"], "ROIC (%)": [12.345, np.nan]})
    html = style_table(df, {"ROIC (%)": Gradient(5, 25)}, {"ROIC (%)": "{:.1f}%"}).to_html()
    assert "12.3%" in html and "N/A" in html


def test_incomplete_rows():
    df = pd.DataFrame({"Ticker": ["A", "B"], "x": [1.0, np.nan], "y": [np.nan, np.nan]})
    assert incomplete_rows(df, ["x", "y", "missing_col"]) == {"A": ["y"], "B": ["x", "y"]}


def test_clicked_ticker():
    df = pd.DataFrame({"Ticker": ["A", "B", "C"]})
    event = SimpleNamespace(selection=SimpleNamespace(rows=[2]))
    assert clicked_ticker(event, df) == "C"
    assert clicked_ticker(SimpleNamespace(selection=SimpleNamespace(rows=[])), df) is None
    assert clicked_ticker(event, df.iloc[:1]) is None  # stale index after filtering
    assert clicked_ticker(None, df) is None
