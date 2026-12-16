"""Komut satırı arayüzü: ``backtest run | strategies | sample-data | optimize``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .data import DataError, generate_gbm, load_csv
from .engine import BacktestConfig, run_backtest
from .optimize import grid_search
from .report import format_metrics, format_trades, save_equity_csv, save_plot, to_json
from .strategies import get_strategy, list_strategies


def _parse_params(items: list[str] | None) -> dict[str, str]:
    params = {}
    for item in items or []:
        if "=" not in item:
            raise argparse.ArgumentTypeError(f"Parametre ad=değer biçiminde olmalı: {item}")
        key, value = item.split("=", 1)
        params[key.strip()] = value.strip()
    return params


def _parse_grid(items: list[str]) -> dict[str, list[str]]:
    grid = {}
    for key, value in _parse_params(items).items():
        if ":" in value and "," not in value:
            # aralık: start:stop:step (stop dahil)
            start, stop, *step = (float(x) for x in value.split(":"))
            step_size = step[0] if step else 1.0
            values, current = [], start
            while current <= stop + 1e-9:
                values.append(str(int(current)) if current.is_integer() else str(round(current, 10)))
                current += step_size
            grid[key] = values
        else:
            grid[key] = [v.strip() for v in value.split(",") if v.strip()]
    return grid


def _config(args: argparse.Namespace) -> BacktestConfig:
    return BacktestConfig(
        initial_capital=args.capital,
        commission_bps=args.commission_bps,
        slippage_bps=args.slippage_bps,
        periods_per_year=args.periods_per_year,
        risk_free_rate=args.risk_free,
    )


def _load(args: argparse.Namespace):
    if args.data:
        return load_csv(args.data)
    return generate_gbm(periods=args.periods, seed=args.seed)


def cmd_strategies(args: argparse.Namespace) -> int:
    for info in list_strategies():
        params = ", ".join(f"{k}={v}" for k, v in info["params"].items())
        print(f"{info['name']:<10} {info['description']}")
        print(f"{'':<10} parametreler: {params}")
    return 0


def cmd_sample_data(args: argparse.Namespace) -> int:
    df = generate_gbm(periods=args.periods, seed=args.seed, mu=args.mu, sigma=args.sigma)
    df.to_csv(args.out, float_format="%.4f")
    print(f"{len(df)} bar yazıldı: {args.out}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    df = _load(args)
    strategy = get_strategy(args.strategy, allow_short=args.short, **_parse_params(args.param))
    result = run_backtest(df, strategy, _config(args))
    print(format_metrics(result))
    if args.trades:
        print()
        print(format_trades(result, limit=args.trades))
    if args.json:
        Path(args.json).write_text(to_json(result), encoding="utf-8")
        print(f"\nJSON rapor: {args.json}")
    if args.equity_csv:
        save_equity_csv(result, args.equity_csv)
        print(f"Sermaye eğrisi: {args.equity_csv}")
    if args.plot:
        save_plot(result, args.plot)
        print(f"Grafik: {args.plot}")
    return 0


def cmd_optimize(args: argparse.Namespace) -> int:
    df = _load(args)
    opt = grid_search(
        df,
        args.strategy,
        _parse_grid(args.grid),
        config=_config(args),
        metric=args.metric,
        allow_short=args.short,
        train_ratio=args.split,
    )
    print(f"{len(opt.table)} kombinasyon denendi, sıralama: {opt.metric}\n")
    print(opt.table.head(args.top).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nEn iyi parametreler: {opt.best_params}")
    if opt.out_of_sample is not None:
        oos = opt.out_of_sample
        print(
            f"Örneklem dışı (son %{(1 - args.split) * 100:.0f}): sharpe={oos['sharpe']:.2f}, "
            f"getiri={oos['total_return'] * 100:.2f}%, max düşüş={oos['max_drawdown'] * 100:.2f}%"
        )
    return 0


def _add_common(p: argparse.ArgumentParser) -> None:
    src = p.add_argument_group("veri")
    src.add_argument("--data", "-d", help="OHLCV CSV dosyası (boşsa sentetik veri)")
    src.add_argument("--periods", type=int, default=1000, help="sentetik veri bar sayısı")
    src.add_argument("--seed", type=int, default=42, help="sentetik veri tohumu")
    p.add_argument("--strategy", "-s", required=True, help="strateji adı (bkz. 'backtest strategies')")
    p.add_argument("--short", action="store_true", help="kısa pozisyona izin ver")
    cost = p.add_argument_group("sermaye ve maliyet")
    cost.add_argument("--capital", type=float, default=10_000.0)
    cost.add_argument("--commission-bps", type=float, default=10.0, help="işlem başı komisyon, baz puan")
    cost.add_argument("--slippage-bps", type=float, default=0.0)
    cost.add_argument("--periods-per-year", type=int, default=252, help="günlük: 252, kripto günlük: 365")
    cost.add_argument("--risk-free", type=float, default=0.0, help="yıllık risksiz faiz (0.4 = %%40)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="backtest", description="Hazır stratejilerle backtest.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("strategies", help="hazır stratejileri listele")
    p.set_defaults(func=cmd_strategies)

    p = sub.add_parser("sample-data", help="sentetik OHLCV CSV üret")
    p.add_argument("--out", "-o", default="ornek_veri.csv")
    p.add_argument("--periods", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mu", type=float, default=0.08, help="yıllık beklenen getiri")
    p.add_argument("--sigma", type=float, default=0.25, help="yıllık oynaklık")
    p.set_defaults(func=cmd_sample_data)

    p = sub.add_parser("run", help="tek backtest çalıştır")
    _add_common(p)
    p.add_argument("--param", "-p", action="append", metavar="AD=DEĞER", help="strateji parametresi")
    p.add_argument("--trades", type=int, nargs="?", const=20, default=0, help="son N işlemi göster")
    p.add_argument("--json", help="JSON rapor dosyası")
    p.add_argument("--equity-csv", help="sermaye eğrisi CSV dosyası")
    p.add_argument("--plot", help="PNG grafik (matplotlib gerekir)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("optimize", help="parametre ızgarası tara")
    _add_common(p)
    p.add_argument("--grid", "-g", action="append", required=True, metavar="AD=a,b,c|start:stop:step")
    p.add_argument("--metric", default="sharpe")
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--split", type=float, help="eğitim oranı (ör. 0.7); kalan kısım örneklem dışı test")
    p.set_defaults(func=cmd_optimize)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (DataError, ValueError, RuntimeError) as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
