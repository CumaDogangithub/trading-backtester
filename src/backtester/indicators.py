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


def bollinger_bands(series: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    """Orta bant (SMA) ve ± ``num_std`` standart sapmalık bantlar."""
    _check_window(window)
    middle = sma(series, window)
    std = series.rolling(window, min_periods=window).std(ddof=0)
    return pd.DataFrame(
        {"middle": middle, "upper": middle + num_std * std, "lower": middle - num_std * std},
        index=series.index,
    )


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    ranges = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()], axis=1
    )
    return ranges.max(axis=1, skipna=True)


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    """Ortalama gerçek aralık (Wilder yumuşatması)."""
    _check_window(window)
    return true_range(df).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()


def crossover(a: pd.Series, b: pd.Series) -> pd.Series:
    """``a`` bu bar ``b``'yi aşağıdan yukarı kestiyse True."""
    return (a > b) & (a.shift(1) <= b.shift(1))


def crossunder(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a < b) & (a.shift(1) >= b.shift(1))


def log_returns(series: pd.Series) -> pd.Series:
    return np.log(series / series.shift(1))
