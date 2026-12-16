import numpy as np
import pandas as pd
import pytest

from backtester.indicators import atr, bollinger_bands, crossover, crossunder, ema, rsi, sma


def test_sma():
    s = pd.Series([1, 2, 3, 4, 5], dtype=float)
    out = sma(s, 3)
    assert out.isna().sum() == 2
    assert out.tolist()[2:] == [2.0, 3.0, 4.0]


def test_ema_matches_pandas():
    s = pd.Series(np.arange(1, 21), dtype=float)
    pd.testing.assert_series_equal(ema(s, 5), s.ewm(span=5, adjust=False, min_periods=5).mean())


def test_invalid_window():
    with pytest.raises(ValueError):
        sma(pd.Series([1.0]), 0)


def test_rsi_extremes():
    up = pd.Series(np.arange(1, 40), dtype=float)
    down = up[::-1].reset_index(drop=True)
    assert rsi(up, 14).dropna().eq(100).all()
    assert rsi(down, 14).dropna().lt(1).all()


def test_rsi_range(prices):
    values = rsi(prices["close"]).dropna()
    assert values.between(0, 100).all()
    assert len(values) == len(prices) - 14


def test_bollinger_bands(prices):
    bands = bollinger_bands(prices["close"], 20, 2).dropna()
    assert (bands["upper"] > bands["middle"]).all()
    assert np.allclose(bands["upper"] - bands["middle"], bands["middle"] - bands["lower"])


def test_atr_positive(prices):
    assert atr(prices).dropna().gt(0).all()


def test_crossover_and_crossunder():
    a = pd.Series([1, 2, 3, 2, 1], dtype=float)
    b = pd.Series([2, 2, 2, 2, 2], dtype=float)
    assert crossover(a, b).tolist() == [False, False, True, False, False]
    assert crossunder(a, b).tolist() == [False, False, False, False, True]
