import pandas as pd
import pytest

from quantforge import mean_reversion, momentum


def make_prices(values):
    index = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def test_momentum_is_flat_until_window_is_full():
    prices = make_prices([100, 101, 102, 103, 104, 105])

    signal = momentum(prices, lookback=3)

    assert signal.iloc[:3].tolist() == [0.0, 0.0, 0.0]
    assert signal.iloc[3] == 1.0


def test_momentum_signals_follow_trailing_direction():
    prices = make_prices([100, 100, 100, 90, 90, 90, 110])

    signal = momentum(prices, lookback=2)

    assert signal.iloc[3] == -1.0
    assert signal.iloc[6] == 1.0


def test_signals_do_not_depend_on_future_prices():
    prices = make_prices([100, 105, 99, 107, 120, 80, 90])
    changed = prices.copy()
    changed.iloc[4:] = [50, 200, 10]

    base = momentum(prices, lookback=2)
    altered = momentum(changed, lookback=2)

    pd.testing.assert_series_equal(base.iloc[:4], altered.iloc[:4])


def test_mean_reversion_does_not_depend_on_future_prices():
    prices = make_prices([100, 105, 99, 107, 120, 80, 90])
    changed = prices.copy()
    changed.iloc[4:] = [50, 200, 10]

    base = mean_reversion(prices, lookback=3)
    altered = mean_reversion(changed, lookback=3)

    pd.testing.assert_series_equal(base.iloc[:4], altered.iloc[:4])


def test_mean_reversion_fades_extreme_moves_within_bounds():
    prices = make_prices([100, 100, 100, 100, 150])
    signal = mean_reversion(prices, lookback=4)

    assert signal.iloc[:3].tolist() == [0.0, 0.0, 0.0]
    assert signal.iloc[4] <= 0.0
    assert signal.abs().max() <= 1.0


def test_mean_reversion_is_flat_for_constant_prices():
    prices = make_prices([100, 100, 100, 100, 100])

    signal = mean_reversion(prices, lookback=3)

    assert (signal == 0.0).all()


def test_invalid_lookbacks_raise():
    prices = make_prices([100, 101, 102])
    with pytest.raises(ValueError):
        momentum(prices, lookback=0)
    with pytest.raises(ValueError):
        mean_reversion(prices, lookback=1)
