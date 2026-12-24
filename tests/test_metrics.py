import math

import pandas as pd
import pytest

from quantforge import backtest, summarize


def make_prices(values):
    index = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def test_max_drawdown_matches_manual_equity_path():
    prices = make_prices([100, 120, 90, 130, 80])
    signal = pd.Series(1.0, index=prices.index)

    metrics = summarize(backtest(prices, signal), periods_per_year=252)

    # Equity path: 1.0 -> 1.2 -> 0.9 -> 1.3 -> 0.8; worst peak-to-trough is 0.8/1.3 - 1.
    assert metrics.max_drawdown == pytest.approx(0.8 / 1.3 - 1.0)
    assert metrics.total_return == pytest.approx(0.8 - 1.0)


def test_non_negative_returns_have_no_downside_sortino():
    prices = make_prices([100, 102, 103, 105])
    signal = pd.Series(1.0, index=prices.index)

    metrics = summarize(backtest(prices, signal), periods_per_year=252)

    assert math.isfinite(metrics.sharpe)
    assert math.isnan(metrics.sortino)
    assert metrics.max_drawdown == 0.0


def test_flat_returns_have_no_sharpe():
    prices = make_prices([100, 101, 102, 103])
    signal = pd.Series(0.0, index=prices.index)

    metrics = summarize(backtest(prices, signal), periods_per_year=252)

    assert math.isnan(metrics.sharpe)
    assert math.isnan(metrics.sortino)


def test_turnover_and_cost_totals():
    prices = make_prices([100, 100, 100, 100, 100])
    signal = pd.Series([0.0, 1.0, 1.0, -1.0, 0.0], index=prices.index)

    metrics = summarize(backtest(prices, signal, cost_bps=10), periods_per_year=252)

    assert metrics.annualized_turnover == pytest.approx(3.0 / 4 * 252)
    assert metrics.total_cost == pytest.approx(3.0 * 10 / 10_000)


def test_summarize_rejects_empty_result():
    with pytest.raises(ValueError):
        summarize(backtest(make_prices([100]), pd.Series([1.0], index=make_prices([100]).index)))
