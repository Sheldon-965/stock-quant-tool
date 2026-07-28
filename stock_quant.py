#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简单股票量化回测工具

数据源：Yahoo Finance chart API（无需第三方依赖、无需 API Key）
策略：双均线金叉/死叉
成交假设：信号在收盘后产生，下一交易日开盘成交，支持手续费

仅用于学习和技术演示，不构成投资建议。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass
class Bar:
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: int


@dataclass
class Trade:
    date: str
    side: str
    price: float
    shares: float
    fee: float


def fetch_daily_bars(symbol: str, range_: str = "1y", interval: str = "1d", timeout: int = 30) -> tuple[list[Bar], dict[str, Any]]:
    """从 Yahoo Finance 下载日线数据。"""
    url = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range={range}&interval={interval}".format(
        symbol=urllib.parse.quote(symbol, safe=""),
        range=urllib.parse.quote(range_, safe=""),
        interval=urllib.parse.quote(interval, safe=""),
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"下载数据失败：HTTP {exc.code}。请检查股票代码 {symbol} 是否正确。") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"网络连接失败：{exc.reason}") from exc

    chart = payload.get("chart", {})
    if chart.get("error"):
        raise RuntimeError(f"数据接口返回错误：{chart['error']}")

    results = chart.get("result") or []
    if not results:
        raise RuntimeError("接口没有返回数据。")

    result = results[0]
    meta = result.get("meta", {})
    timestamps = result.get("timestamp") or []
    indicators = result.get("indicators", {})
    quotes = indicators.get("quote") or []
    if not timestamps or not quotes:
        raise RuntimeError("接口没有返回可用K线数据。")

    q = quotes[0]
    bars: list[Bar] = []
    for i, ts in enumerate(timestamps):
        try:
            o = q.get("open", [])[i]
            h = q.get("high", [])[i]
            low = q.get("low", [])[i]
            c = q.get("close", [])[i]
            v = q.get("volume", [])[i]
            if o is None or h is None or low is None or c is None:
                continue
            day = datetime.fromtimestamp(int(ts), tz=timezone.utc).date().isoformat()
            bars.append(Bar(day, float(o), float(h), float(low), float(c), int(v or 0)))
        except (IndexError, TypeError, ValueError):
            continue

    if not bars:
        raise RuntimeError("下载成功，但没有可用K线。")
    return bars, meta


def filter_bars(bars: list[Bar], start: str | None = None, end: str | None = None) -> list[Bar]:
    return [
        b for b in bars
        if (start is None or b.date >= start) and (end is None or b.date <= end)
    ]


def sma(values: list[float], window: int) -> list[float | None]:
    if window <= 0:
        raise ValueError("均线窗口必须大于 0")
    out: list[float | None] = [None] * len(values)
    running = 0.0
    for i, value in enumerate(values):
        running += value
        if i >= window:
            running -= values[i - window]
        if i >= window - 1:
            out[i] = running / window
    return out


def crossover_signals(fast: list[float | None], slow: list[float | None]) -> list[int]:
    """1=金叉买入，-1=死叉卖出，0=无信号。"""
    signals = [0] * len(fast)
    for i in range(1, len(fast)):
        if fast[i] is None or slow[i] is None or fast[i - 1] is None or slow[i - 1] is None:
            continue
        if fast[i - 1] <= slow[i - 1] and fast[i] > slow[i]:
            signals[i] = 1
        elif fast[i - 1] >= slow[i - 1] and fast[i] < slow[i]:
            signals[i] = -1
    return signals


def max_drawdown(curve: list[dict[str, Any]]) -> float:
    peak = float("-inf")
    mdd = 0.0
    for point in curve:
        equity = float(point["equity"])
        if equity > peak:
            peak = equity
        if peak > 0:
            mdd = min(mdd, equity / peak - 1.0)
    return mdd


def round_trip_stats(trades: list[Trade], fee_rate: float) -> dict[str, Any]:
    round_trips = []
    open_buy: Trade | None = None
    for trade in trades:
        if trade.side == "BUY":
            open_buy = trade
        elif trade.side == "SELL" and open_buy is not None:
            buy_cost = open_buy.price * open_buy.shares * (1.0 + fee_rate)
            sell_proceeds = trade.price * trade.shares * (1.0 - fee_rate)
            pnl = sell_proceeds - buy_cost
            round_trips.append({
                "buy_date": open_buy.date,
                "sell_date": trade.date,
                "pnl": pnl,
                "return": pnl / buy_cost if buy_cost else 0.0,
            })
            open_buy = None

    wins = sum(1 for item in round_trips if item["pnl"] > 0)
    return {
        "closed_trades": len(round_trips),
        "wins": wins,
        "win_rate": wins / len(round_trips) if round_trips else None,
        "total_closed_pnl": sum(item["pnl"] for item in round_trips),
    }


def backtest(
    bars: list[Bar],
    fast_window: int = 5,
    slow_window: int = 20,
    initial_cash: float = 100000.0,
    fee_rate: float = 0.0003,
) -> dict[str, Any]:
    if fast_window <= 0 or slow_window <= 0:
        raise ValueError("均线窗口必须大于 0")
    if fast_window >= slow_window:
        raise ValueError("快线窗口 fast 必须小于慢线窗口 slow")
    if len(bars) < slow_window + 2:
        raise ValueError("K线数量太少，无法完成回测")

    closes = [b.close for b in bars]
    fast = sma(closes, fast_window)
    slow = sma(closes, slow_window)
    signals = crossover_signals(fast, slow)

    cash = float(initial_cash)
    shares = 0.0
    position = 0
    pending_signal = 0
    trades: list[Trade] = []
    curve: list[dict[str, Any]] = []

    for i, bar in enumerate(bars):
        # 上一交易日收盘产生的信号，在今天开盘成交
        if pending_signal == 1 and position == 0 and cash > 0:
            price = bar.open
            shares = cash / (price * (1.0 + fee_rate))
            fee = shares * price * fee_rate
            cash = 0.0
            position = 1
            trades.append(Trade(bar.date, "BUY", price, shares, fee))
        elif pending_signal == -1 and position == 1 and shares > 0:
            price = bar.open
            gross = shares * price
            fee = gross * fee_rate
            cash = gross - fee
            trades.append(Trade(bar.date, "SELL", price, shares, fee))
            shares = 0.0
            position = 0

        pending_signal = signals[i]
        equity = cash + shares * bar.close
        curve.append({
            "date": bar.date,
            "close": bar.close,
            "signal": signals[i],
            "position": position,
            "equity": equity,
        })

    final_equity = curve[-1]["equity"]
    stats = round_trip_stats(trades, fee_rate)
    metrics = {
        "initial_cash": initial_cash,
        "final_equity": final_equity,
        "total_return": final_equity / initial_cash - 1.0 if initial_cash else 0.0,
        "buy_hold_return": closes[-1] / closes[0] - 1.0 if closes and closes[0] else 0.0,
        "max_drawdown": max_drawdown(curve),
        "trades": len(trades),
        "closed_trades": stats["closed_trades"],
        "win_rate": stats["win_rate"],
        "open_position": position,
    }

    return {
        "closes": closes,
        "fast": fast,
        "slow": slow,
        "signals": signals,
        "curve": curve,
        "trades": trades,
        "metrics": metrics,
    }


def write_signal_csv(path: str, bars: list[Bar], result: dict[str, Any], fast_window: int, slow_window: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "date", "open", "high", "low", "close", "volume",
            f"sma_{fast_window}", f"sma_{slow_window}", "signal", "position", "equity",
        ])
        for bar, fast_value, slow_value, signal, point in zip(
            bars, result["fast"], result["slow"], result["signals"], result["curve"]
        ):
            writer.writerow([
                bar.date,
                f"{bar.open:.4f}",
                f"{bar.high:.4f}",
                f"{bar.low:.4f}",
                f"{bar.close:.4f}",
                bar.volume,
                "" if fast_value is None else f"{fast_value:.4f}",
                "" if slow_value is None else f"{slow_value:.4f}",
                signal,
                point["position"],
                f"{point['equity']:.4f}",
            ])


def pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.2f}%"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="简单股票量化回测工具：双均线策略")
    parser.add_argument("--symbol", default="600519.SS", help="股票代码，例如 600519.SS、000001.SZ、AAPL、0700.HK")
    parser.add_argument("--range", dest="range_", default="1y", help="数据范围：1mo、3mo、6mo、1y、2y、5y、10y、max")
    parser.add_argument("--interval", default="1d", help="K线周期，第一版建议用 1d")
    parser.add_argument("--fast", type=int, default=5, help="快线窗口，默认 5")
    parser.add_argument("--slow", type=int, default=20, help="慢线窗口，默认 20")
    parser.add_argument("--cash", type=float, default=100000.0, help="初始资金，默认 100000")
    parser.add_argument("--fee", type=float, default=0.0003, help="单边手续费率，默认 0.0003")
    parser.add_argument("--start", default=None, help="开始日期 YYYY-MM-DD，可选")
    parser.add_argument("--end", default=None, help="结束日期 YYYY-MM-DD，可选")
    parser.add_argument("--output", default="output", help="输出目录，默认 output")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        bars, meta = fetch_daily_bars(args.symbol, range_=args.range_, interval=args.interval)
        bars = filter_bars(bars, args.start, args.end)
        if not bars:
            raise RuntimeError("筛选日期后没有剩余K线。")

        result = backtest(
            bars,
            fast_window=args.fast,
            slow_window=args.slow,
            initial_cash=args.cash,
            fee_rate=args.fee,
        )

        safe_symbol = args.symbol.replace(".", "_").replace("/", "_")
        csv_path = os.path.join(args.output, f"{safe_symbol}_{args.fast}_{args.slow}_signals.csv")
        write_signal_csv(csv_path, bars, result, args.fast, args.slow)

        metrics = result["metrics"]
        trades = result["trades"]
        last_trade = trades[-1] if trades else None
        signal_map = {1: "买入", -1: "卖出", 0: "无"}
        last_signal = result["signals"][-1] if result["signals"] else 0

        name = meta.get("longName") or meta.get("shortName") or args.symbol
        print(f"标的：{name} ({args.symbol})")
        print(f"区间：{bars[0].date} ~ {bars[-1].date}，K线数：{len(bars)}")
        print(f"策略：SMA{args.fast} / SMA{args.slow} 金叉买入，死叉卖出；下一交易日开盘成交")
        print(f"初始资金：{args.cash:.2f}")
        print(f"期末权益：{metrics['final_equity']:.2f}")
        print(f"策略收益：{pct(metrics['total_return'])}")
        print(f"买入持有：{pct(metrics['buy_hold_return'])}")
        print(f"最大回撤：{pct(metrics['max_drawdown'])}")
        print(f"成交次数：{metrics['trades']}，完整买卖回合：{metrics['closed_trades']}，胜率：{pct(metrics['win_rate'])}")
        print(f"当前持仓：{'有' if metrics['open_position'] else '无'}，最新信号：{signal_map.get(last_signal, '无')}")
        if last_trade:
            print(f"最近交易：{last_trade.date} {last_trade.side} @ {last_trade.price:.2f}")
        print(f"明细CSV：{csv_path}")
        return 0
    except Exception as exc:  # noqa: BLE001 - 命令行工具需要友好报错
        print(f"错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
