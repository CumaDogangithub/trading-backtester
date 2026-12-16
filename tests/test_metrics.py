import math

import pandas as pd
import pytest

from backtester.engine import run_backtest
from backtester.metrics import (
    cagr,
    max_drawdown,
    max_drawdown_duration,
    sharpe_ratio,
    sortino_ratio,
    trade_stats,
)
from backtester.strategies import get_strategy


def test_max_drawdown():
    equity = pd.Series([100, 120, 90, 95, 130, 117])
    assert max_drawdown(equity) == pytest.approx(-0.25)
    assert max_drawdown_duration(equity) == 2


def test_sharpe_known_value():
    returns = pd.Series([0.01, -0.005, 0.02, 0.0, 0.015])
    expected = returns.mean() / returns.std(ddof=1) * math.sqrt(252)
    assert sharpe_ratio(returns) == pytest.approx(expected)


def test_sharpe_and_sortino_zero_volatility():
    flat = pd.Series([0.0] * 10)
    assert sharpe_ratio(flat) == 0.0
    assert sortino_ratio(flat) == 0.0


def test_risk_free_lowers_sharpe():
    returns = pd.Series([0.01, -0.005, 0.02, 0.0, 0.015])
    assert sharpe_ratio(returns, risk_free_rate=0.5) < sharpe_ratio(returns)


def test_cagr_doubling_in_one_year():
    equity = pd.Series([100.0] + [0.0] * 251 + [200.0])
    equity.iloc[1:-1] = 150
    assert cagr(equity) == pytest.approx(1.0)


def test_trade_stats():
    trades = pd.DataFrame({"return_pct": [10.0, -5.0, 5.0, -5.0]})
    stats = trade_stats(trades)
    assert stats["trades"] == 4
    assert stats["win_rate"] == 0.5
    assert stats["profit_factor"] == pytest.approx(1.5)
    assert trade_stats(pd.DataFrame({"return_pct": []}))["trades"] == 0


def test_full_metrics_present(prices):
    metrics = run_backtest(prices, get_strategy("rsi")).metrics
    for key in ("total_return", "cagr", "sharpe", "sortino", "max_drawdown", "calmar", "exposure", "win_rate"):
        assert key in metrics
    assert -1 <= metrics["max_drawdown"] <= 0
    assert 0 <= metrics["exposure"] <= 1
