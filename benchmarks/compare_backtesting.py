"""Compare QuantForge with the backtesting.py library on the same signal.

Run from the repo root with the benchmark extra installed:

    python benchmarks/compare_backtesting.py

Both engines trade a long/flat momentum signal at the signal bar's close and
pay the same proportional commission. Short positions are not compared because
backtesting.py holds a constant share quantity while QuantForge rebalances to
the target weight every period. backtesting.py also sizes each order to 99.99%
of equity instead of 100%, which leaves a small difference in returns.
"""

from __future__ import annotations

from contextlib import redirect_stderr
from dataclasses import dataclass
from io import StringIO
import time
from typing import Callable, TypeVar
import warnings

import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy
from backtesting import __version__ as backtesting_version

from quantforge import backtest, momentum, summarize

_CASH = 100_000.0
_T = TypeVar("_T")


class LongFlat(Strategy):
    def init(self) -> None:
        pass

    def next(self) -> None:
        target = self.data.Signal[-1]
        if target and self.position.size <= 0:
            self.buy()
        elif not target and self.position.size > 0:
            self.position.close()


@dataclass(frozen=True)
class BacktestingResult:
    total_return: float
    max_drawdown: float
    equity: pd.Series


@dataclass(frozen=True)
class EngineResult:
    total_return: float
    max_drawdown: float
    seconds: float


def long_flat_momentum(prices: pd.Series, lookback: int = 20) -> pd.Series:
    """Long when trailing return is positive, flat otherwise."""
    return (momentum(prices, lookback) > 0).astype(float)


def backtest_data(prices: pd.Series, signal: pd.Series) -> pd.DataFrame:
    """OHLC frame with the signal as a column, aligned to prices."""
    signal = signal.reindex(prices.index)
    if signal.isna().any():
        raise ValueError("signal must cover every price timestamp")
    if not signal.isin([0.0, 1.0]).all():
        raise ValueError("signal must be long/flat: values 0 or 1")
    if signal.iloc[0] != 0.0:
        raise ValueError("signal must start flat; backtesting.py skips the first bar")
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices,
            "Low": prices,
            "Close": prices,
            "Signal": signal,
        }
    )


def _make_backtest(prices: pd.Series, signal: pd.Series, cost_bps: float) -> Backtest:
    return Backtest(
        backtest_data(prices, signal),
        LongFlat,
        cash=_CASH,
        commission=cost_bps / 10_000.0,
        trade_on_close=True,
    )


def _run_quiet(portfolio: Backtest) -> BacktestingResult:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Some trades remain open.*")
        with redirect_stderr(StringIO()):
            stats = portfolio.run()
    return BacktestingResult(
        total_return=float(stats["Return [%]"] / 100.0),
        max_drawdown=float(stats["Max. Drawdown [%]"] / 100.0),
        equity=stats["_equity_curve"]["Equity"] / _CASH,
    )


def run_backtesting(
    prices: pd.Series, signal: pd.Series, *, cost_bps: float = 0.0
) -> BacktestingResult:
    """Run a long/flat signal through backtesting.py at the signal bar's close."""
    return _run_quiet(_make_backtest(prices, signal, cost_bps))


def _measure(run: Callable[[], _T], repeats: int) -> tuple[_T, float]:
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    value = run()
    times: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        value = run()
        times.append(time.perf_counter() - start)
    return value, float(np.median(times))


def compare(
    prices: pd.Series,
    signal: pd.Series,
    *,
    cost_bps: float = 5.0,
    repeats: int = 5,
) -> dict[str, EngineResult]:
    """Time both engines and compare their return and drawdown."""
    portfolio = _make_backtest(prices, signal, cost_bps)
    metrics, quantforge_seconds = _measure(
        lambda: summarize(backtest(prices, signal, cost_bps=cost_bps)), repeats
    )
    backtesting_result, backtesting_seconds = _measure(
        lambda: _run_quiet(portfolio), repeats
    )
    return {
        "quantforge": EngineResult(
            total_return=metrics.total_return,
            max_drawdown=metrics.max_drawdown,
            seconds=quantforge_seconds,
        ),
        "backtesting": EngineResult(
            total_return=backtesting_result.total_return,
            max_drawdown=backtesting_result.max_drawdown,
            seconds=backtesting_seconds,
        ),
    }


def main() -> None:
    rng = np.random.default_rng(7)
    index = pd.bdate_range("2023-01-02", periods=500)
    prices = pd.Series(
        100.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.012, 500)), index=index
    )
    signal = long_flat_momentum(prices, lookback=20)

    print(
        f"long/flat momentum(20), 500 simulated daily bars,"
        f" backtesting.py {backtesting_version}"
    )
    print(
        f"{'cost':<8} {'engine':<12} {'return':>9} {'max dd':>9} {'median ms':>10}"
    )
    for cost_bps in (0.0, 5.0):
        results = compare(prices, signal, cost_bps=cost_bps)
        for engine, result in results.items():
            print(
                f"{cost_bps:g} bps   {engine:<12}"
                f" {result.total_return:>9.2%} {result.max_drawdown:>9.2%}"
                f" {result.seconds * 1000:>10.2f}"
            )


if __name__ == "__main__":
    main()
