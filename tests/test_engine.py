import math

import pandas as pd
import pytest

from quantforge import backtest


def make_prices(values):
    index = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def test_constant_long_matches_buy_and_hold():
    prices = make_prices([100, 110, 99, 121, 115])
    signal = pd.Series(1.0, index=prices.index)

    result = backtest(prices, signal, cost_bps=0)

    pd.testing.assert_series_equal(
        result.returns, prices.pct_change().iloc[1:], check_names=False
    )
    assert result.equity.iloc[-1] == pytest.approx(prices.iloc[-1] / prices.iloc[0])


def test_flat_signal_earns_nothing():
    prices = make_prices([100, 120, 90, 130])
    signal = pd.Series(0.0, index=prices.index)

    result = backtest(prices, signal)

    assert (result.returns == 0).all()
    assert (result.equity == 1.0).all()


def test_costs_are_charged_once_on_entry():
    prices = make_prices([100, 101, 102, 103])
    signal = pd.Series(1.0, index=prices.index)

    result = backtest(prices, signal, cost_bps=10)

    assert result.turnover.iloc[0] == pytest.approx(1.0)
    assert result.turnover.iloc[1:].sum() == 0.0
    expected = result.positions * prices.pct_change().iloc[1:] - result.costs
    pd.testing.assert_series_equal(result.returns, expected, check_names=False)


def test_slippage_is_added_to_transaction_costs():
    prices = make_prices([100, 101, 102])
    signal = pd.Series([1.0, 1.0, -1.0], index=prices.index)

    result = backtest(prices, signal, cost_bps=10, slippage_bps=5)

    assert result.costs.tolist() == pytest.approx(
        result.turnover * (15 / 10_000.0)
    )
    with pytest.raises(ValueError):
        backtest(prices, signal, slippage_bps=float("inf"))


def test_turnover_tracks_weight_changes():
    prices = make_prices([100, 100, 100, 100, 100])
    signal = pd.Series([0.0, 1.0, 1.0, -0.5, 0.0], index=prices.index)

    result = backtest(prices, signal, cost_bps=0)

    # Returns start at the second date; position there is signal[0] = 0.
    assert result.turnover.tolist() == pytest.approx([0.0, 1.0, 0.0, 1.5])


def test_future_signal_does_not_change_past_returns():
    prices = make_prices([100, 102, 101, 105, 108, 104])
    signal = make_prices([1, -1, 0, 1, -1, 1])

    base = backtest(prices, signal)
    altered_signal = signal.copy()
    altered_signal.iloc[-1] = 0.0
    altered = backtest(prices, altered_signal)

    pd.testing.assert_series_equal(
        base.returns.iloc[:-1], altered.returns.iloc[:-1], check_names=False
    )


def test_short_position_profits_when_price_falls():
    prices = make_prices([100, 90])
    signal = pd.Series([-1.0, -1.0], index=prices.index)

    result = backtest(prices, signal)

    assert result.returns.iloc[0] == pytest.approx(0.1)


def test_validation_rejects_bad_inputs():
    prices = make_prices([100, 101, 102])
    with pytest.raises(ValueError):
        backtest(prices, pd.Series([2.0, 0.0, 0.0], index=prices.index))
    with pytest.raises(ValueError):
        backtest(prices, pd.Series([0.0, 0.0], index=prices.index[:2]))
    with pytest.raises(ValueError):
        backtest(prices, pd.Series(0.0, index=prices.index), cost_bps=-1)


def test_compounding_is_multiplicative():
    prices = make_prices([100, 110, 99, 121, 115])
    signal = pd.Series([1.0, -1.0, 1.0, 0.5, 0.0], index=prices.index)

    result = backtest(prices, signal, cost_bps=5)

    expected_equity = (1.0 + result.returns).cumprod()
    pd.testing.assert_series_equal(result.equity, expected_equity, check_names=False)
    assert math.isfinite(result.equity.iloc[-1])
