"""Measure how common backtesting mistakes distort performance.

Each variant runs the same vectorized engine on the same prices and a signal
the caller supplied as causal:

- ``correct``: the engine's normal one-bar lag and the configured costs.
- ``lookahead``: the signal at close ``t`` is applied to the return that ends
  at close ``t``, so each position is chosen with hindsight.
- ``zero_cost``: normal timing, but costs and slippage are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .data import to_price_series
from .engine import backtest
from .metrics import Metrics, summarize


@dataclass(frozen=True)
class DistortionStudy:
    correct: Metrics
    lookahead: Metrics
    zero_cost: Metrics


def distortion_study(
    prices: pd.Series | pd.DataFrame,
    signal: pd.Series,
    *,
    cost_bps: float = 5.0,
    slippage_bps: float = 0.0,
) -> DistortionStudy:
    """Compare normal execution, same-bar execution, and zero trading costs.

    The supplied signal is assumed to be causal. ``cost_bps`` defaults to 5
    (unlike ``backtest``, which defaults to 0) so the zero-cost variant shows
    a visible difference for a typical signal.
    """
    correct = summarize(
        backtest(prices, signal, cost_bps=cost_bps, slippage_bps=slippage_bps)
    )
    close = to_price_series(prices)
    aligned = signal.reindex(close.index)
    # The engine shifts by one bar, so shifting the signal backwards makes
    # each bar trade on the signal computed at that bar's own close.
    lookahead = summarize(
        backtest(
            prices,
            aligned.shift(-1, fill_value=0.0),
            cost_bps=cost_bps,
            slippage_bps=slippage_bps,
        )
    )
    zero_cost = summarize(
        backtest(prices, signal, cost_bps=0.0, slippage_bps=0.0)
    )
    return DistortionStudy(
        correct=correct, lookahead=lookahead, zero_cost=zero_cost
    )
