"""Sonuçları metin tablo, JSON ve CSV olarak dışa aktarır."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .engine import BacktestResult

LABELS = [
    ("total_return", "Toplam getiri", "pct"),
    ("buy_and_hold_return", "Al-tut getirisi", "pct"),
    ("cagr", "Yıllık bileşik getiri (CAGR)", "pct"),
    ("volatility", "Yıllık oynaklık", "pct"),
    ("sharpe", "Sharpe oranı", "num"),
    ("sortino", "Sortino oranı", "num"),
    ("max_drawdown", "Maksimum düşüş", "pct"),
    ("max_drawdown_duration", "En uzun düşüş süresi (bar)", "int"),
    ("calmar", "Calmar oranı", "num"),
    ("exposure", "Piyasada kalma oranı", "pct"),
    ("trades", "İşlem sayısı", "int"),
    ("win_rate", "Kazanma oranı", "pct"),
    ("avg_trade_pct", "Ortalama işlem getirisi (%)", "num"),
    ("best_trade_pct", "En iyi işlem (%)", "num"),
    ("worst_trade_pct", "En kötü işlem (%)", "num"),
    ("profit_factor", "Kâr faktörü", "num"),
]


def _fmt(value, kind: str) -> str:
    if isinstance(value, float) and math.isinf(value):
        return "∞"
    if kind == "pct":
        return f"{value * 100:,.2f}%"
    if kind == "int":
        return f"{int(value):,}"
    return f"{value:,.2f}"


def format_metrics(result: BacktestResult) -> str:
    params = ", ".join(f"{k}={v}" for k, v in result.params.items())
    header = [
        f"Strateji : {result.strategy} ({params})",
        f"Dönem    : {result.equity.index[0].date()} → {result.equity.index[-1].date()} ({len(result.equity)} bar)",
        f"Sermaye  : {result.config.initial_capital:,.2f} → {result.equity.iloc[-1]:,.2f}",
        "",
    ]
    width = max(len(label) for _, label, _ in LABELS)
    rows = [f"{label:<{width}}  {_fmt(result.metrics[key], kind):>12}" for key, label, kind in LABELS if key in result.metrics]
    return "\n".join(header + rows)


def format_trades(result: BacktestResult, limit: int = 20) -> str:
    trades = result.trades
    if trades.empty:
        return "İşlem yok."
    lines = [f"{'Yön':<6} {'Giriş':<11} {'Çıkış':<11} {'Bar':>5} {'Getiri %':>9}"]
    for row in trades.tail(limit).itertuples():
        mark = " (açık)" if row.is_open else ""
        lines.append(
            f"{row.direction:<6} {row.entry_date.date()!s:<11} {row.exit_date.date()!s:<11} {row.bars:>5} {row.return_pct:>9.2f}{mark}"
        )
    if len(trades) > limit:
        lines.insert(1, f"... ilk {len(trades) - limit} işlem gizlendi")
    return "\n".join(lines)


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def to_json(result: BacktestResult, include_trades: bool = True) -> str:
    data = result.summary()
    data["metrics"] = {k: _json_safe(v) for k, v in data["metrics"].items()}
    if include_trades:
        trades = result.trades.copy()
        for col in ("entry_date", "exit_date"):
            trades[col] = trades[col].map(lambda d: d.isoformat())
        data["trades"] = trades.to_dict(orient="records")
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)


def save_equity_csv(result: BacktestResult, path: str | Path) -> Path:
    path = Path(path)
    frame = result.equity.to_frame().join(result.benchmark).join(result.positions)
    frame.to_csv(path, float_format="%.6f")
    return path


def save_plot(result: BacktestResult, path: str | Path) -> Path:
    """Sermaye eğrisi ve düşüş grafiği (matplotlib gerekir: pip install .[plot])."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - isteğe bağlı bağımlılık
        raise RuntimeError("Grafik için matplotlib gerekli: pip install '.[plot]'") from exc

    from .metrics import drawdown_series

    path = Path(path)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    result.equity.plot(ax=ax1, label=f"{result.strategy}")
    result.benchmark.plot(ax=ax1, label="Al-tut", alpha=0.7)
    ax1.set_ylabel("Sermaye")
    ax1.legend()
    ax1.grid(alpha=0.3)
    (drawdown_series(result.equity) * 100).plot(ax=ax2, color="tab:red")
    ax2.set_ylabel("Düşüş %")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
