import pandas as pd
import pytest

from backtester.strategies import get_strategy, list_strategies, positions_from_signals


def test_registry_lists_builtin_strategies():
    names = [s["name"] for s in list_strategies()]
    assert names == ["bollinger", "ma_cross", "rsi"]


def test_param_coercion_and_validation():
    s = get_strategy("ma_cross", fast="10", slow="30")
    assert s.fast == 10 and s.slow == 30
    with pytest.raises(ValueError, match="küçük"):
        get_strategy("ma_cross", fast=50, slow=20)
    with pytest.raises(ValueError, match="bilinmeyen parametre"):
        get_strategy("ma_cross", speed=3)
    with pytest.raises(ValueError, match="int"):
        get_strategy("ma_cross", fast="1.5")
    with pytest.raises(ValueError, match="Bilinmeyen strateji"):
        get_strategy("macd")


def test_positions_state_machine():
    idx = pd.RangeIndex(6)
    entry = pd.Series([False, True, False, True, False, False])
    exit_ = pd.Series([False, False, False, False, True, False])
    assert positions_from_signals(idx, entry, exit_).tolist() == [0, 1, 1, 1, 0, 0]


def test_ma_cross_long_only(prices):
    pos = get_strategy("ma_cross", fast=5, slow=20).generate_positions(prices)
    assert set(pos.unique()) <= {0.0, 1.0}
    assert (pos.iloc[:19] == 0).all()  # yavaş ortalama oluşmadan pozisyon yok


def test_ma_cross_with_short(prices):
    pos = get_strategy("ma_cross", fast=5, slow=20, allow_short=True).generate_positions(prices)
    assert set(pos.iloc[20:].unique()) == {-1.0, 1.0}


@pytest.mark.parametrize("name", ["rsi", "bollinger"])
def test_reversion_strategies_produce_positions(prices, name):
    pos = get_strategy(name).generate_positions(prices)
    assert pos.index.equals(prices.index)
    assert set(pos.unique()) <= {0.0, 1.0}
    assert pos.sum() > 0


def test_bollinger_breakout_mode(prices):
    assert get_strategy("bollinger", mode="breakout").generate_positions(prices).sum() > 0
    with pytest.raises(ValueError):
        get_strategy("bollinger", mode="trend")


def test_rsi_thresholds_validated():
    with pytest.raises(ValueError):
        get_strategy("rsi", oversold=80, overbought=70)
