import json

import pytest

from backtester.cli import main
from backtester.engine import run_backtest
from backtester.optimize import grid_search, parameter_grid, split_data
from backtester.report import format_metrics, format_trades, save_equity_csv, to_json
from backtester.strategies import get_strategy


@pytest.fixture
def result(prices):
    return run_backtest(prices, get_strategy("ma_cross", fast=10, slow=30))


def test_format_metrics(result):
    text = format_metrics(result)
    assert "Sharpe oranı" in text and "Maksimum düşüş" in text
    assert "ma_cross" in text


def test_format_trades(result):
    assert format_trades(result, limit=3).count("\n") >= 3


def test_json_roundtrip(result):
    data = json.loads(to_json(result))
    assert data["strategy"] == "ma_cross"
    assert data["params"]["fast"] == 10
    assert len(data["trades"]) == data["metrics"]["trades"]


def test_equity_csv(result, tmp_path):
    path = save_equity_csv(result, tmp_path / "eq.csv")
    header = path.read_text().splitlines()[0]
    assert header == "date,equity,benchmark,position"


def test_parameter_grid():
    assert parameter_grid({"a": [1, 2], "b": [3]}) == [{"a": 1, "b": 3}, {"a": 2, "b": 3}]


def test_grid_search_skips_invalid_and_sorts(prices):
    opt = grid_search(prices, "ma_cross", {"fast": [5, 10, 40], "slow": [20, 30]})
    # fast=40 her iki slow için de geçersiz -> 4 kombinasyon
    assert len(opt.table) == 4
    assert opt.table["sharpe"].is_monotonic_decreasing
    assert opt.best_params == {"fast": int(opt.table.iloc[0]["fast"]), "slow": int(opt.table.iloc[0]["slow"])}


def test_grid_search_out_of_sample(prices):
    opt = grid_search(prices, "rsi", {"window": [7, 14]}, train_ratio=0.7)
    assert opt.out_of_sample is not None and "sharpe" in opt.out_of_sample


def test_split_data(prices):
    train, test = split_data(prices, 0.8)
    assert len(train) == 400 and len(test) == 100
    with pytest.raises(ValueError):
        split_data(prices, 1.2)


def test_cli_strategies(capsys):
    assert main(["strategies"]) == 0
    assert "ma_cross" in capsys.readouterr().out


def test_cli_sample_data_and_run(tmp_path, capsys):
    data = tmp_path / "d.csv"
    assert main(["sample-data", "-o", str(data), "--periods", "300"]) == 0
    out_json = tmp_path / "r.json"
    code = main(["run", "-d", str(data), "-s", "bollinger", "-p", "window=15", "--json", str(out_json), "--trades", "3"])
    assert code == 0
    assert "Sharpe" in capsys.readouterr().out
    assert json.loads(out_json.read_text())["params"]["window"] == 15


def test_cli_reports_errors(capsys):
    assert main(["run", "-s", "ma_cross", "-p", "fast=60", "-p", "slow=20"]) == 2
    assert "Hata" in capsys.readouterr().err


def test_cli_optimize_with_range(capsys):
    code = main(["optimize", "-s", "ma_cross", "-g", "fast=5:15:5", "-g", "slow=30,60", "--periods", "400", "--split", "0.7"])
    assert code == 0
    out = capsys.readouterr().out
    assert "6 kombinasyon" in out and "Örneklem dışı" in out
