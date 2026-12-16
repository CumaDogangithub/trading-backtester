import numpy as np
import pandas as pd
import pytest

from backtester.data import generate_gbm


@pytest.fixture
def prices() -> pd.DataFrame:
    return generate_gbm(periods=500, seed=7)


def make_ohlcv(closes, start="2024-01-01") -> pd.DataFrame:
    """Kapanışlardan basit OHLCV üretir (open = önceki kapanış)."""
    close = pd.Series(closes, dtype=float)
    open_ = close.shift(1).fillna(close.iloc[0])
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * 0.999
    index = pd.date_range(start, periods=len(close), freq="B", name="date")
    return pd.DataFrame({"open": open_.values, "high": high.values, "low": low.values, "close": close.values}, index=index)


@pytest.fixture
def ohlcv_factory():
    return make_ohlcv
