"""Strateji temel sınıfı ve kayıt defteri."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import numpy as np
import pandas as pd

REGISTRY: dict[str, type["Strategy"]] = {}


def register(cls: type["Strategy"]) -> type["Strategy"]:
    if not getattr(cls, "name", None):
        raise TypeError(f"{cls.__name__} için 'name' tanımlanmalı")
    REGISTRY[cls.name] = cls
    return cls


class Strategy(ABC):
    """Her bar kapanışında hedef pozisyonu (1 uzun, 0 nakit, -1 kısa) üretir.

    Alt sınıflar ``PARAMS`` içinde varsayılan parametreleri tanımlar. Kullanıcıdan gelen
    değerler varsayılanın tipine çevrilir, bilinmeyen parametreler reddedilir.
    """

    name: ClassVar[str] = ""
    description: ClassVar[str] = ""
    PARAMS: ClassVar[dict[str, Any]] = {}

    def __init__(self, allow_short: bool = False, **params: Any):
        unknown = set(params) - set(self.PARAMS)
        if unknown:
            raise ValueError(
                f"{self.name}: bilinmeyen parametre(ler): {', '.join(sorted(unknown))}. "
                f"Geçerli: {', '.join(self.PARAMS) or '-'}"
            )
        self.allow_short = bool(allow_short)
        self.params: dict[str, Any] = {}
        for key, default in self.PARAMS.items():
            value = params.get(key, default)
            self.params[key] = _coerce(value, default, key)
        self.validate()

    def validate(self) -> None:
        """Parametre tutarlılığını kontrol eder; hatalıysa ValueError fırlatır."""

    @abstractmethod
    def generate_positions(self, df: pd.DataFrame) -> pd.Series:
        """``df`` ile aynı indekse sahip hedef pozisyon serisi."""

    def __getattr__(self, item: str) -> Any:
        params = self.__dict__.get("params", {})
        if item in params:
            return params[item]
        raise AttributeError(item)

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        short = ", allow_short=True" if self.allow_short else ""
        return f"{type(self).__name__}({args}{short})"


def _coerce(value: Any, default: Any, key: str) -> Any:
    if isinstance(default, bool):
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "evet", "on"}
        return bool(value)
    try:
        if isinstance(default, int):
            as_float = float(value)
            if not as_float.is_integer():
                raise ValueError
            return int(as_float)
        if isinstance(default, float):
            return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} parametresi {type(default).__name__} olmalı: {value!r}") from None
    return type(default)(value) if default is not None else value


def positions_from_signals(
    index: pd.Index,
    long_entry: pd.Series,
    long_exit: pd.Series,
    short_entry: pd.Series | None = None,
    short_exit: pd.Series | None = None,
) -> pd.Series:
    """Giriş/çıkış sinyallerinden pozisyon serisi üretir (durum makinesi).

    Aynı barda hem giriş hem çıkış varsa çıkış önceliklidir.
    """
    le = long_entry.reindex(index, fill_value=False).to_numpy(dtype=bool)
    lx = long_exit.reindex(index, fill_value=False).to_numpy(dtype=bool)
    se = (short_entry if short_entry is not None else pd.Series(False, index=index)).reindex(index, fill_value=False).to_numpy(dtype=bool)
    sx = (short_exit if short_exit is not None else pd.Series(False, index=index)).reindex(index, fill_value=False).to_numpy(dtype=bool)

    out = np.zeros(len(index), dtype=float)
    state = 0.0
    for i in range(len(index)):
        if state > 0 and lx[i]:
            state = 0.0
        elif state < 0 and sx[i]:
            state = 0.0
        if state == 0:
            if le[i] and not lx[i]:
                state = 1.0
            elif se[i] and not sx[i]:
                state = -1.0
        out[i] = state
    return pd.Series(out, index=index, name="position")


def get_strategy(name: str, **params: Any) -> Strategy:
    try:
        cls = REGISTRY[name]
    except KeyError:
        raise ValueError(f"Bilinmeyen strateji: {name}. Mevcut: {', '.join(sorted(REGISTRY))}") from None
    return cls(**params)


def list_strategies() -> list[dict[str, Any]]:
    return [
        {"name": cls.name, "description": cls.description, "params": dict(cls.PARAMS)}
        for cls in sorted(REGISTRY.values(), key=lambda c: c.name)
    ]
