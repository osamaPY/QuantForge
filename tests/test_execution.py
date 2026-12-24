import math

import pandas as pd
import pytest

from quantforge import Fill, Order, Position, event_backtest


def make_prices(values):
    index = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def test_event_loop_fills_at_signal_close_and_marks_positions():
    prices = make_prices([100, 110])
    targets = pd.Series([2.0, 2.0], index=prices.index)

    result = event_backtest(prices, targets, initial_cash=1_000)

    assert len(result.fills) == 1
    assert result.fills[0].order.quantity == 2.0
    assert result.fills[0].price == 100.0
    assert result.positions.tolist() == [2.0, 2.0]
    assert result.equity.tolist() == pytest.approx([1_000, 1_020])
    assert result.returns.tolist() == pytest.approx([0.0, 0.02])


def test_commission_and_slippage_are_separate_fill_costs():
    prices = make_prices([100, 110])
    targets = pd.Series([2.0, 2.0], index=prices.index)

    result = event_backtest(
        prices,
        targets,
        initial_cash=1_000,
        commission_bps=10,
        slippage_bps=50,
    )
    fill = result.fills[0]

    assert fill.price == pytest.approx(100.5)
    assert fill.slippage == pytest.approx(1.0)
    assert fill.commission == pytest.approx(0.201)
    assert result.costs.iloc[0] == pytest.approx(1.201)
    assert result.equity.iloc[0] == pytest.approx(998.799)


def test_event_results_do_not_depend_on_future_prices():
    prices = make_prices([100, 101, 103, 99, 110, 90])
    targets = pd.Series([1.0, 1.0, -1.0, -1.0, 0.0, 1.0], index=prices.index)
    altered_prices = prices.copy()
    altered_prices.iloc[4:] = [50.0, 200.0]

    base = event_backtest(prices, targets)
    altered = event_backtest(altered_prices, targets)

    pd.testing.assert_series_equal(base.returns.iloc[:4], altered.returns.iloc[:4])


def test_order_fill_and_position_validation_and_cost_basis():
    timestamp = pd.Timestamp("2024-01-01")
    with pytest.raises(ValueError):
        Order(timestamp, 0.0)
    with pytest.raises(ValueError):
        Fill(Order(timestamp, 1.0), 0.0)
    with pytest.raises(ValueError):
        Position(0.0, 10.0)

    position = Position()
    position.apply_fill(Fill(Order(timestamp, 2.0), 100.0))
    position.apply_fill(Fill(Order(timestamp, 2.0), 120.0))
    assert position.quantity == 4.0
    assert position.average_price == pytest.approx(110.0)

    position.apply_fill(Fill(Order(timestamp, -1.0), 130.0))
    assert position.quantity == 3.0
    assert position.average_price == pytest.approx(110.0)
    position.apply_fill(Fill(Order(timestamp, -4.0), 90.0))
    assert position.quantity == -1.0
    assert position.average_price == pytest.approx(90.0)


def test_event_backtest_rejects_bad_inputs():
    prices = make_prices([100, 101])
    targets = pd.Series([1.0, 1.0], index=prices.index)

    with pytest.raises(ValueError):
        event_backtest(prices, targets, initial_cash=0)
    with pytest.raises(ValueError):
        event_backtest(prices, targets, commission_bps=-1)
    with pytest.raises(ValueError):
        event_backtest(prices, targets, slippage_bps=10_000)
    with pytest.raises(ValueError):
        event_backtest(prices, targets.iloc[:1])
    with pytest.raises(ValueError):
        event_backtest(
            prices.iloc[:0],
            pd.Series(dtype=float, index=prices.index[:0]),
        )


def test_event_costs_are_finite():
    result = event_backtest(
        make_prices([100, 101]),
        pd.Series([1.0, 0.0], index=make_prices([100, 101]).index),
        commission_bps=2,
        slippage_bps=1,
    )

    assert all(math.isfinite(value) for value in result.costs)
