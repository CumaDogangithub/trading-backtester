import pandas as pd
import pytest

from backtester.data import DataError, generate_gbm, load_csv, validate_ohlcv


def test_load_csv_with_turkish_headers(tmp_path):
    path = tmp_path / "veri.csv"
    path.write_text(
        "Tarih,Açılış,Yüksek,Düşük,Kapanış,Hacim\n"
        "2024-01-03,10,11,9.5,10.5,1000\n"
        "2024-01-02,9,10.2,8.8,10,900\n",
        encoding="utf-8",
    )
    df = load_csv(path)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.is_monotonic_increasing
    assert df["close"].iloc[0] == 10


def test_missing_column_raises(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("date,open,close\n2024-01-01,1,2\n")
    with pytest.raises(DataError, match="Eksik"):
        load_csv(path)


def test_missing_file():
    with pytest.raises(DataError):
        load_csv("yok.csv")


def test_inconsistent_candle_rejected(ohlcv_factory):
    df = ohlcv_factory([10, 11, 12])
    df.loc[df.index[1], "high"] = 5
    with pytest.raises(DataError, match="Tutarsız"):
        validate_ohlcv(df)


def test_duplicates_and_nan_rows_removed(ohlcv_factory):
    df = ohlcv_factory([10, 11, 12])
    df = pd.concat([df, df.iloc[[1]]])
    df.loc[df.index[0], "close"] = float("nan")
    clean = validate_ohlcv(df)
    assert len(clean) == 2


def test_gbm_is_reproducible_and_valid():
    a, b = generate_gbm(200, seed=1), generate_gbm(200, seed=1)
    pd.testing.assert_frame_equal(a, b)
    validate_ohlcv(a)
    assert len(a) == 200
