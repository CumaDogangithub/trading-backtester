from __future__ import annotations

import pandas as pd

from ..indicators import ema, sma
from .base import Strategy, register


@register
class MovingAverageCross(Strategy):
    name = "ma_cross"
    description = "Hızlı ortalama yavaşın üstündeyken uzun (kısa açıksa altındayken kısa)."
    PARAMS = {"fast": 20, "slow": 50, "kind": "sma"}

    def validate(self) -> None:
        if self.fast < 1 or self.slow < 2:
            raise ValueError("Pencere uzunlukları pozitif olmalı")
        if self.fast >= self.slow:
            raise ValueError("fast, slow'dan küçük olmalı")
        if self.kind not in ("sma", "ema"):
            raise ValueError("kind 'sma' ya da 'ema' olmalı")

    def generate_positions(self, df: pd.DataFrame) -> pd.Series:
        average = sma if self.kind == "sma" else ema
        fast = average(df["close"], self.fast)
        slow = average(df["close"], self.slow)
        position = (fast > slow).astype(float)
        if self.allow_short:
            position = position.where(fast > slow, -1.0)
        # Ortalamalar oluşana kadar pozisyon yok
        return position.where(slow.notna(), 0.0).rename("position")
