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
