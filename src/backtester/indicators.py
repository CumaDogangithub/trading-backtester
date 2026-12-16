"""Teknik göstergeler. Hepsi ``pandas.Series`` alır ve döndürür; ileriye bakmaz."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _check_window(window: int) -> None:
    if window < 1:
        raise ValueError("Pencere en az 1 olmalı")


def sma(series: pd.Series, window: int) -> pd.Series:
    _check_window(window)
    return series.rolling(window, min_periods=window).mean()


def ema(series: pd.Series, window: int) -> pd.Series:
    _check_window(window)
    return series.ewm(span=window, adjust=False, min_periods=window).mean()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Wilder'ın RSI'ı (0-100)."""
    _check_window(window)
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss
    out = 100 - 100 / (1 + rs)
    # Hiç düşüş yoksa RSI 100'dür
    out = out.where(avg_loss != 0, 100.0)
    return out.where(avg_gain.notna())
