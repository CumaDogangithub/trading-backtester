"""Performans metrikleri."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .engine import BacktestResult


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Her bar için zirveden düşüş oranı (0 ya da negatif)."""
    peak = equity.cummax()
    return equity / peak - 1


def max_drawdown(equity: pd.Series) -> float:
    return float(drawdown_series(equity).min())


def max_drawdown_duration(equity: pd.Series) -> int:
    """Yeni zirveye dönülemeyen en uzun dönem (bar sayısı)."""
    underwater = (drawdown_series(equity) < 0).to_numpy()
    longest = current = 0
    for flag in underwater:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return longest


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 252, risk_free_rate: float = 0.0) -> float:
    excess = returns - risk_free_rate / periods_per_year
    std = excess.std(ddof=1)
    if not std or math.isnan(std):
        return 0.0
    return float(excess.mean() / std * math.sqrt(periods_per_year))


def sortino_ratio(returns: pd.Series, periods_per_year: int = 252, risk_free_rate: float = 0.0) -> float:
    excess = returns - risk_free_rate / periods_per_year
    downside = np.minimum(excess, 0)
    dd = math.sqrt(float((downside**2).mean()))
    if dd == 0:
        return 0.0
    return float(excess.mean() / dd * math.sqrt(periods_per_year))


def cagr(equity: pd.Series, periods_per_year: int = 252) -> float:
    periods = len(equity) - 1
    if periods <= 0 or equity.iloc[0] <= 0:
        return 0.0
    total = equity.iloc[-1] / equity.iloc[0]
    if total <= 0:
        return -1.0
    return float(total ** (periods_per_year / periods) - 1)


def trade_stats(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {"trades": 0, "win_rate": 0.0, "avg_trade_pct": 0.0, "best_trade_pct": 0.0,
                "worst_trade_pct": 0.0, "profit_factor": 0.0}
    r = trades["return_pct"]
    wins, losses = r[r > 0], r[r < 0]
    profit_factor = float(wins.sum() / -losses.sum()) if len(losses) else float("inf")
    return {
        "trades": int(len(trades)),
        "win_rate": round(float(len(wins) / len(trades)), 4),
        "avg_trade_pct": round(float(r.mean()), 4),
        "best_trade_pct": round(float(r.max()), 4),
        "worst_trade_pct": round(float(r.min()), 4),
        "profit_factor": round(profit_factor, 4) if math.isfinite(profit_factor) else profit_factor,
    }


def compute_metrics(result: "BacktestResult") -> dict:
    cfg = result.config
    equity, returns = result.equity, result.returns
    mdd = max_drawdown(equity)
    growth = cagr(equity, cfg.periods_per_year)
    metrics = {
        "total_return": round(float(equity.iloc[-1] / cfg.initial_capital - 1), 6),
        "cagr": round(growth, 6),
        "volatility": round(float(returns.std(ddof=1) * math.sqrt(cfg.periods_per_year)), 6),
        "sharpe": round(sharpe_ratio(returns, cfg.periods_per_year, cfg.risk_free_rate), 4),
        "sortino": round(sortino_ratio(returns, cfg.periods_per_year, cfg.risk_free_rate), 4),
        "max_drawdown": round(mdd, 6),
        "max_drawdown_duration": max_drawdown_duration(equity),
        "calmar": round(growth / abs(mdd), 4) if mdd < 0 else 0.0,
        "exposure": round(float((result.positions != 0).mean()), 4),
        "buy_and_hold_return": round(float(result.benchmark.iloc[-1] / cfg.initial_capital - 1), 6),
    }
    metrics.update(trade_stats(result.trades))
    return metrics
