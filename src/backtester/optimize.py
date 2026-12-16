"""Parametre ızgarası taraması ve örneklem dışı doğrulama."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import pandas as pd

from .engine import BacktestConfig, run_backtest
from .strategies import get_strategy

HIGHER_IS_BETTER = {"sharpe", "sortino", "total_return", "cagr", "calmar", "win_rate", "profit_factor"}
LOWER_IS_BETTER = {"max_drawdown_duration", "volatility"}


@dataclass
class OptimizationResult:
    table: pd.DataFrame  # her kombinasyon için metrikler (örneklem içi)
    best_params: dict[str, Any]
    metric: str
    out_of_sample: dict | None = None  # en iyi parametrelerin test dönemindeki metrikleri


def parameter_grid(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]


def split_data(df: pd.DataFrame, train_ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio 0 ile 1 arasında olmalı")
    cut = int(len(df) * train_ratio)
    if cut < 2 or len(df) - cut < 2:
        raise ValueError("Bölme sonrası her iki parçada da en az 2 bar olmalı")
    return df.iloc[:cut], df.iloc[cut:]


def grid_search(
    df: pd.DataFrame,
    strategy_name: str,
    grid: dict[str, list[Any]],
    config: BacktestConfig | None = None,
    metric: str = "sharpe",
    allow_short: bool = False,
    train_ratio: float | None = None,
) -> OptimizationResult:
    """Izgaradaki her kombinasyonu dener; geçersiz kombinasyonlar (ör. fast >= slow) atlanır.

    ``train_ratio`` verilirse tarama ilk kısımda yapılır, en iyi parametreler kalan
    kısımda test edilir. Aşırı uyumu (overfitting) görmek için önerilir.
    """
    if metric not in HIGHER_IS_BETTER | LOWER_IS_BETTER | {"max_drawdown"}:
        raise ValueError(f"Bu metrikle sıralama yapılamaz: {metric}")
    train, test = split_data(df, train_ratio) if train_ratio else (df, None)

    rows = []
    for params in parameter_grid(grid):
        try:
            strategy = get_strategy(strategy_name, allow_short=allow_short, **params)
        except ValueError:
            continue
        result = run_backtest(train, strategy, config)
        rows.append({**{k: strategy.params[k] for k in params}, **{k: result.metrics[k] for k in ("sharpe", "total_return", "max_drawdown", "trades", "win_rate")}, metric: result.metrics[metric]})
    if not rows:
        raise ValueError("Izgarada geçerli parametre kombinasyonu yok")

    ascending = metric in LOWER_IS_BETTER
    # max_drawdown negatiftir; daha yüksek (sıfıra yakın) daha iyidir
    table = pd.DataFrame(rows).sort_values(metric, ascending=ascending, kind="stable").reset_index(drop=True)
    best = {k: table.iloc[0][k] for k in grid}
    best = {k: (v.item() if hasattr(v, "item") else v) for k, v in best.items()}

    oos = None
    if test is not None:
        oos = run_backtest(test, get_strategy(strategy_name, allow_short=allow_short, **best), config).metrics
    return OptimizationResult(table=table, best_params=best, metric=metric, out_of_sample=oos)
