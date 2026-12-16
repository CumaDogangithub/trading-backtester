"""Pozisyon serisinden işlem (trade) listesi çıkarır."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .engine import BacktestConfig

TRADE_COLUMNS = [
    "direction",
    "entry_date",
    "exit_date",
    "entry_price",
    "exit_price",
    "bars",
    "return_pct",
    "is_open",
]


def extract_trades(
    close: pd.Series, positions: pd.Series, bar_returns: pd.Series, config: "BacktestConfig"
) -> pd.DataFrame:
    """Aynı yönde kesintisiz pozisyon tutulan her dilim bir işlemdir.

    ``positions[i]`` i. barın getirisini kazanan pozisyondur; yani işlem ``i-1``
    kapanışında açılır. İşlem getirisi bar getirilerinin bileşik çarpımıdır; giriş ve
    (kapandıysa) çıkış maliyeti eklenir.
    """
    pos = positions.to_numpy()
    rets = bar_returns.to_numpy()
    index = positions.index
    cost = config.cost_per_side
    rows = []
    i, n = 0, len(pos)
    while i < n:
        if pos[i] == 0:
            i += 1
            continue
        direction = pos[i]
        j = i
        while j + 1 < n and pos[j + 1] == direction:
            j += 1
        is_open = j == n - 1
        gross = float(np.prod(1 + direction * rets[i : j + 1]) - 1)
        sides = 1 if is_open else 2
        net = (1 + gross) * (1 - cost) ** sides - 1
        entry_idx = max(i - 1, 0)
        rows.append(
            {
                "direction": "long" if direction > 0 else "short",
                "entry_date": index[entry_idx],
                "exit_date": index[j],
                "entry_price": float(close.iloc[entry_idx]),
                "exit_price": float(close.iloc[j]),
                "bars": j - i + 1,
                "return_pct": round(net * 100, 4),
                "is_open": is_open,
            }
        )
        i = j + 1
    return pd.DataFrame(rows, columns=TRADE_COLUMNS)
