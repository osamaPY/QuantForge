"""Check that QuantForge agrees with backtesting.py on a long/flat signal."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("backtesting")

from benchmarks.compare_backtesting import (  # noqa: E402
    backtest_data,
    long_flat_momentum,
    run_backtesting,
)
from quantforge import backtest, summarize  # noqa: E402


def _prices() -> pd.Series:
    rng = np.random.default_rng(11)
    index = pd.bdate_range("2024-01-02", periods=240)
    return pd.Series(
        50.0 * np.cumprod(1.0 + rng.normal(0.0002, 0.011, 240)), index=index
    )


def test_momentum_signal_is_binary_and_active() -> None:
    signal = long_flat_momentum(_prices(), lookback=10)
    assert set(signal.unique()) == {0.0, 1.0}


@pytest.mark.parametrize("cost_bps", [0.0, 5.0])
def test_equity_curve_matches_backtesting(cost_bps: float) -> None:
    prices = _prices()
    signal = long_flat_momentum(prices, lookback=10)
    ours = backtest(prices, signal, cost_bps=cost_bps)
    theirs = run_backtesting(prices, signal, cost_bps=cost_bps)

    # backtesting.py sizes orders to 99.99% of equity; observed differences are
    # under 1.5e-4, while one missed 5 bps round trip is about 1e-3.
    tolerance = 5e-4
    metrics = summarize(ours)
    assert metrics.total_return == pytest.approx(
        theirs.total_return, abs=tolerance
    )
    assert metrics.max_drawdown == pytest.approx(
        theirs.max_drawdown, abs=tolerance
    )
    common = ours.equity.index
    np.testing.assert_allclose(
        ours.equity.to_numpy(),
        theirs.equity.loc[common].to_numpy(),
        atol=tolerance,
    )


def test_backtest_data_rejects_invalid_signals() -> None:
    prices = _prices()
    with pytest.raises(ValueError):
        backtest_data(prices, pd.Series(0.5, index=prices.index))
    starts_long = pd.Series(1.0, index=prices.index)
    with pytest.raises(ValueError):
        backtest_data(prices, starts_long)
