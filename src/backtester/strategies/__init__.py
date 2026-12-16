"""Hazır stratejiler. Modüller içe aktarıldığında kayıt defterine eklenir."""

from .base import REGISTRY, Strategy, get_strategy, list_strategies, positions_from_signals, register
from . import ma_cross  # noqa: F401  (kayıt için)
from . import bollinger, rsi  # noqa: F401

__all__ = ["REGISTRY", "Strategy", "get_strategy", "list_strategies", "positions_from_signals", "register"]
