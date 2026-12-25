import pandas as pd
import pytest

from quantforge import backtest, distortion_study, summarize


def make_prices(values):
    index = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def test_correct_and_zero_cost_match_engine_runs():
    prices = make_prices([100, 102, 99, 105, 101, 108])
    signal = pd.Series([1.0, -1.0, 1.0, 1.0, -1.0, 0.0], index=prices.index)

    study = distortion_study(prices, signal, cost_bps=10, slippage_bps=5)

    assert study.correct == summarize(
        backtest(prices, signal, cost_bps=10, slippage_bps=5)
    )
    assert study.zero_cost == summarize(
        backtest(prices, signal, cost_bps=0, slippage_bps=0)
    )
    assert study.correct.total_cost > 0.0
    assert study.zero_cost.total_cost == 0.0
    assert study.zero_cost.total_return > study.correct.total_return


def test_lookahead_variant_uses_same_bar_positions_and_costs():
    prices = make_prices([100, 110, 121, 110, 99, 108])
    signal = pd.Series([0.0, 1.0, 1.0, -1.0, 0.0, 1.0], index=prices.index)

    study = distortion_study(prices, signal, cost_bps=10, slippage_bps=5)

    positions = signal.iloc[1:]
    returns = prices.pct_change().iloc[1:]
    turnover = positions.diff().abs()
    turnover.iloc[0] = abs(positions.iloc[0])
    costs = turnover * (15 / 10_000.0)
    expected = (1.0 + positions * returns - costs).prod() - 1.0

    assert study.lookahead.total_return == pytest.approx(expected)
    assert study.lookahead.total_cost == pytest.approx(costs.sum())
    assert study.lookahead.total_return > study.correct.total_return


def test_zero_signal_makes_all_variants_identical():
    prices = make_prices([100, 104, 98, 107])
    signal = pd.Series(0.0, index=prices.index)

    study = distortion_study(prices, signal)

    assert study.correct == study.lookahead == study.zero_cost


def test_invalid_signal_raises():
    prices = make_prices([100, 101, 102])
    with pytest.raises(ValueError):
        distortion_study(prices, pd.Series([2.0, 0.0, 0.0], index=prices.index))
    with pytest.raises(ValueError):
        distortion_study(prices, pd.Series([0.0, 0.0], index=prices.index[:2]))
