import json

import pytest

from backtester.cli import main
from backtester.engine import run_backtest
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
