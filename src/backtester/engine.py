"""Vektörize backtest motoru.

Zamanlama: strateji ``t`` barının kapanışında karar verir; pozisyon ``t`` kapanışında
açılır ve ``t+1`` barının getirisini kazanır. Böylece hiçbir bar kendi gelecekteki
verisini görmez (lookahead yok).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

from .data import validate_ohlcv
from .strategies import Strategy


@dataclass(frozen=True)
class BacktestConfig:
    initial_capital: float = 10_000.0
    periods_per_year: int = 252
    risk_free_rate: float = 0.0  # yıllık

    def __post_init__(self) -> None:
        if self.initial_capital <= 0:
            raise ValueError("Başlangıç sermayesi pozitif olmalı")
        if self.periods_per_year <= 0:
            raise ValueError("periods_per_year pozitif olmalı")


@dataclass
class BacktestResult:
    strategy: str
    params: dict
    config: BacktestConfig
    positions: pd.Series  # her barda tutulan pozisyon (getiriyi kazanan)
    returns: pd.Series  # stratejinin bar getirileri (maliyetler düşülmüş)
    equity: pd.Series
    benchmark: pd.Series  # al-tut sermaye eğrisi

    def summary(self) -> dict:
        return {
            "strategy": self.strategy,
            "params": self.params,
            "config": asdict(self.config),
            "start": self.equity.index[0].isoformat(),
            "end": self.equity.index[-1].isoformat(),
            "bars": len(self.equity),
            "final_equity": round(float(self.equity.iloc[-1]), 2),
        }


def run_backtest(df: pd.DataFrame, strategy: Strategy, config: BacktestConfig | None = None) -> BacktestResult:
    config = config or BacktestConfig()
    df = validate_ohlcv(df)
    if len(df) < 2:
        raise ValueError("Backtest için en az 2 bar gerekli")

    target = strategy.generate_positions(df).reindex(df.index).fillna(0.0).clip(-1, 1)
    if not strategy.allow_short:
        target = target.clip(lower=0)

    positions = target.shift(1).fillna(0.0).rename("position")
    bar_returns = df["close"].pct_change().fillna(0.0)
    gross = positions * bar_returns
    returns = gross.rename("returns")

    equity = (config.initial_capital * (1 + returns).cumprod()).rename("equity")
    benchmark = (config.initial_capital * df["close"] / df["close"].iloc[0]).rename("benchmark")

    result = BacktestResult(
        strategy=strategy.name,
        params=dict(strategy.params, allow_short=strategy.allow_short),
        config=config,
        positions=positions,
        returns=returns,
        equity=equity,
        benchmark=benchmark,
    )
    return result
