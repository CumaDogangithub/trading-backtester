from __future__ import annotations

import pandas as pd

from ..indicators import bollinger_bands
from .base import Strategy, positions_from_signals, register


@register
class BollingerBands(Strategy):
    name = "bollinger"
    description = (
        "reversion: alt bandın altında al, orta banda dönünce çık. "
        "breakout: üst bandı kırınca al, orta bandın altına inince çık."
    )
    PARAMS = {"window": 20, "num_std": 2.0, "mode": "reversion"}

    def validate(self) -> None:
        if self.window < 2:
            raise ValueError("window en az 2 olmalı")
        if self.num_std <= 0:
            raise ValueError("num_std pozitif olmalı")
        if self.mode not in ("reversion", "breakout"):
            raise ValueError("mode 'reversion' ya da 'breakout' olmalı")

    def generate_positions(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        bands = bollinger_bands(close, self.window, self.num_std)
        if self.mode == "reversion":
            long_entry = close < bands["lower"]
            long_exit = close >= bands["middle"]
            short_entry = close > bands["upper"]
            short_exit = close <= bands["middle"]
        else:
            long_entry = close > bands["upper"]
            long_exit = close < bands["middle"]
            short_entry = close < bands["lower"]
            short_exit = close > bands["middle"]
        if self.allow_short:
            return positions_from_signals(df.index, long_entry, long_exit, short_entry, short_exit)
        return positions_from_signals(df.index, long_entry, long_exit)
