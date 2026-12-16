import numpy as np
import pandas as pd
import pytest

from backtester.engine import BacktestConfig, run_backtest
from backtester.strategies import Strategy, get_strategy


class Fixed(Strategy):
    """Testler için önceden verilen pozisyon dizisini döndürür."""

    name = "fixed"

    def __init__(self, positions, allow_short=True):
        self._positions = positions
        super().__init__(allow_short=allow_short)

    def generate_positions(self, df):
        return pd.Series(self._positions, index=df.index, dtype=float)


def test_no_lookahead(ohlcv_factory):
    # Sinyal 2. barda (indeks 1) veriliyor; getiri 3. bardan itibaren kazanılmalı
    df = ohlcv_factory([100, 100, 110, 121])
    result = run_backtest(df, Fixed([0, 1, 1, 1]))
    assert result.positions.tolist() == [0, 0, 1, 1]
    assert result.equity.iloc[-1] == pytest.approx(10_000 * 1.1 * 1.1)


def test_buy_and_hold_matches_benchmark(prices):
    result = run_backtest(prices, Fixed([1] * len(prices), allow_short=False))
    # ilk bar pozisyonsuz geçtiği için al-tut ile aynı olmalı
    assert result.equity.iloc[-1] == pytest.approx(result.benchmark.iloc[-1])


def test_short_profits_when_price_falls(ohlcv_factory):
    df = ohlcv_factory([100, 90, 81])
    result = run_backtest(df, Fixed([-1, -1, -1]))
    assert result.equity.iloc[-1] == pytest.approx(10_000 * 1.1 * 1.1)


def test_long_only_strategy_clips_shorts(ohlcv_factory):
    df = ohlcv_factory([100, 90, 81])
    result = run_backtest(df, Fixed([-1, -1, -1], allow_short=False))
    assert result.equity.iloc[-1] == pytest.approx(10_000)


def test_costs_reduce_equity(prices):
    strategy = get_strategy("ma_cross", fast=5, slow=20)
    free = run_backtest(prices, strategy)
    paid = run_backtest(prices, strategy, BacktestConfig(commission_bps=10, slippage_bps=5))
    assert paid.equity.iloc[-1] < free.equity.iloc[-1]


def test_cost_per_round_trip(ohlcv_factory):
    df = ohlcv_factory([100, 100, 100, 100])
    result = run_backtest(df, Fixed([1, 1, 0, 0]), BacktestConfig(commission_bps=50))
    # giriş + çıkış: iki kez %0.5
    assert result.equity.iloc[-1] == pytest.approx(10_000 * 0.995 * 0.995)


def test_invalid_config():
    with pytest.raises(ValueError):
        BacktestConfig(initial_capital=0)
    with pytest.raises(ValueError):
        BacktestConfig(commission_bps=-1)


def test_trades_compound_to_total_return(prices):
    result = run_backtest(prices, get_strategy("ma_cross", fast=10, slow=30, allow_short=True))
    trades = result.trades
    assert len(trades) > 3
    compounded = np.prod(1 + trades["return_pct"] / 100) - 1
    assert compounded == pytest.approx(result.metrics["total_return"], abs=1e-5)
    assert trades["direction"].isin(["long", "short"]).all()
    assert trades["is_open"].sum() <= 1


def test_trade_entry_is_signal_bar(ohlcv_factory):
    df = ohlcv_factory([100, 100, 110, 121, 121])
    trades = run_backtest(df, Fixed([0, 1, 1, 0, 0])).trades
    assert len(trades) == 1
    trade = trades.iloc[0]
    assert trade["entry_date"] == df.index[1]
    assert trade["exit_date"] == df.index[3]
    assert trade["entry_price"] == 100 and trade["exit_price"] == 121
    assert trade["return_pct"] == pytest.approx(21.0)
