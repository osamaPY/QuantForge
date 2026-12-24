"""Vectorized daily backtester with explicit next-bar execution.

Timing convention
-----------------
A signal at date ``t`` is computed from prices up to and including the close of
``t``. The resulting target weight is entered at that same close and earns the
close-to-close return over the following period. In other words, the position
used for the return from ``t-1`` to ``t`` is ``signal[t-1]``. Future prices
never enter a return, so look-ahead requires an explicit shift error in the
signal itself, not in the engine.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .data import to_price_series


@dataclass(frozen=True)
class BacktestResult:
    """Daily outputs of a backtest. All series share the return index."""

    returns: pd.Series
    equity: pd.Series
    positions: pd.Series
    turnover: pd.Series
    costs: pd.Series


def backtest(
    prices: pd.Series | pd.DataFrame,
    signal: pd.Series,
    *,
    cost_bps: float = 0.0,
    slippage_bps: float = 0.0,
) -> BacktestResult:
    """Run a long/short backtest on one asset.

    ``signal`` holds target weights between -1 and 1. Proportional trading
    transaction costs of ``cost_bps`` basis points and ``slippage_bps`` are
    charged on the absolute change in position at the start of each holding
    period.
    """
    close = to_price_series(prices)
    for name, value in (("cost_bps", cost_bps), ("slippage_bps", slippage_bps)):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if not isinstance(signal, pd.Series):
        raise TypeError("signal must be a pandas Series")
    signal = signal.reindex(close.index)
    if signal.isna().any():
        raise ValueError("signal must cover every price timestamp")
    values = signal.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("signal must be finite")
    if (np.abs(values) > 1.0).any():
        raise ValueError("signal weights must be between -1 and 1")

    daily_returns = close.pct_change()
    positions = signal.shift(1).fillna(0.0)
    turnover = positions.diff().abs()
    turnover.iloc[0] = positions.iloc[0]
    costs = turnover * ((cost_bps + slippage_bps) / 10_000.0)
    strategy_returns = (positions * daily_returns - costs).iloc[1:]

    equity = (1.0 + strategy_returns).cumprod()
    return BacktestResult(
        returns=strategy_returns,
        equity=equity,
        positions=positions.loc[strategy_returns.index],
        turnover=turnover.loc[strategy_returns.index],
        costs=costs.loc[strategy_returns.index],
    )
