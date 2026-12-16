from __future__ import annotations

import pandas as pd

from ..indicators import rsi
from .base import Strategy, positions_from_signals, register


@register
class RSIReversion(Strategy):
    name = "rsi"
    description = "RSI aşırı satımın altına inince al, aşırı alımın üstüne çıkınca sat."
    PARAMS = {"window": 14, "oversold": 30.0, "overbought": 70.0}

    def validate(self) -> None:
        if self.window < 2:
            raise ValueError("window en az 2 olmalı")
        if not 0 < self.oversold < self.overbought < 100:
            raise ValueError("0 < oversold < overbought < 100 olmalı")

    def generate_positions(self, df: pd.DataFrame) -> pd.Series:
        value = rsi(df["close"], self.window)
        low = value < self.oversold
        high = value > self.overbought
        if self.allow_short:
            return positions_from_signals(df.index, low, high, short_entry=high, short_exit=low)
        return positions_from_signals(df.index, low, high)
