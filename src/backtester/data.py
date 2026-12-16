"""OHLCV verisini okuma, doğrulama ve örnek veri üretme."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("open", "high", "low", "close")
COLUMN_ALIASES = {
    "date": "date",
    "datetime": "date",
    "time": "date",
    "timestamp": "date",
    "tarih": "date",
    "open": "open",
    "acilis": "open",
    "açılış": "open",
    "high": "high",
    "yuksek": "high",
    "yüksek": "high",
    "low": "low",
    "dusuk": "low",
    "düşük": "low",
    "close": "close",
    "adj close": "adj_close",
    "kapanis": "close",
    "kapanış": "close",
    "volume": "volume",
    "hacim": "volume",
}


class DataError(ValueError):
    """Veri beklenen OHLCV biçiminde değil."""


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    renamed = {c: COLUMN_ALIASES.get(str(c).strip().lower(), str(c).strip().lower()) for c in df.columns}
    return df.rename(columns=renamed)


def validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Sütunları, sıralamayı ve fiyat tutarlılığını kontrol eder; temizlenmiş kopya döndürür."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"Eksik sütun(lar): {', '.join(missing)}")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise DataError("İndeks tarih (DatetimeIndex) olmalı")

    out = df.copy()
    for col in (*REQUIRED_COLUMNS, "volume"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=list(REQUIRED_COLUMNS))
    if out.empty:
        raise DataError("Geçerli satır yok")

    out = out[~out.index.duplicated(keep="last")].sort_index()
    if (out[list(REQUIRED_COLUMNS)] <= 0).any().any():
        raise DataError("Fiyatlar pozitif olmalı")
    bad = (out["high"] < out[["open", "close", "low"]].max(axis=1)) | (out["low"] > out[["open", "close"]].min(axis=1))
    if bad.any():
        first = out.index[bad.argmax()]
        raise DataError(f"Tutarsız mum (high/low) ilk olarak {first.date()} tarihinde")
    return out


def load_csv(path: str | Path, date_column: str | None = None) -> pd.DataFrame:
    """CSV'den OHLCV okur. Sütun adları İngilizce ya da Türkçe olabilir."""
    path = Path(path)
    if not path.exists():
        raise DataError(f"Dosya bulunamadı: {path}")
    df = normalize_columns(pd.read_csv(path))
    date_col = date_column.lower() if date_column else "date"
    if date_col not in df.columns:
        raise DataError("Tarih sütunu bulunamadı (date / tarih)")
    df[date_col] = pd.to_datetime(df[date_col], utc=False, errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col)
    df.index.name = "date"
    return validate_ohlcv(df)


def generate_gbm(
    periods: int = 1000,
    start_price: float = 100.0,
    mu: float = 0.08,
    sigma: float = 0.25,
    start: str = "2020-01-01",
    freq: str = "B",
    seed: int | None = 42,
) -> pd.DataFrame:
    """Geometrik Brown hareketiyle sentetik günlük OHLCV üretir (demo ve testler için).

    ``mu`` ve ``sigma`` yıllıktır; 252 işlem günü varsayılır.
    """
    if periods < 2:
        raise ValueError("periods en az 2 olmalı")
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    shocks = rng.normal((mu - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt), periods)
    close = start_price * np.exp(np.cumsum(shocks))
    open_ = np.concatenate([[start_price], close[:-1]]) * np.exp(rng.normal(0, sigma * np.sqrt(dt) / 4, periods))
    spread = np.abs(rng.normal(0, sigma * np.sqrt(dt) / 2, periods))
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    volume = rng.integers(100_000, 1_000_000, periods)
    index = pd.date_range(start=start, periods=periods, freq=freq, name="date")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=index)
