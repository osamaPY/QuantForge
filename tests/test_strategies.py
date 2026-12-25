import numpy as np
import pandas as pd
import pytest

from quantforge import mean_reversion, momentum, ridge_signal


def make_prices(values):
    index = pd.date_range("2024-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def random_prices(seed, periods=40):
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0, 0.01, periods)
    return make_prices(100 * np.cumprod(1 + returns))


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


def test_ridge_signal_learns_a_one_lag_pattern():
    returns = [0.01, -0.01] * 40
    values = 100 * np.cumprod([1.0] + [1.0 + r for r in returns])
    prices = make_prices(values)

    signal = ridge_signal(
        prices, lookback=1, window=20, min_train=10, ridge=0.01
    )

    # Today's up move predicts tomorrow's down move, and the reverse.
    first = 1 + 10
    assert (signal.iloc[:first] == 0.0).all()
    tail = signal.iloc[first:]
    assert (tail.iloc[::2] == -1.0).all()
    assert (tail.iloc[1::2] == 1.0).all()


@pytest.mark.parametrize("cutoff", [8, 15, 25, 35])
def test_ridge_signal_does_not_depend_on_future_prices(cutoff):
    prices = random_prices(seed=4)
    kwargs = {"lookback": 2, "window": 10, "min_train": 5}

    full = ridge_signal(prices, **kwargs)
    prefix = ridge_signal(prices.iloc[:cutoff], **kwargs)

    pd.testing.assert_series_equal(full.iloc[:cutoff], prefix)


def test_ridge_signal_does_not_depend_on_changed_future_returns():
    prices = random_prices(seed=5)
    changed = prices.copy()
    changed.iloc[20:] = random_prices(seed=99).iloc[20:].to_numpy()
    assert changed.iloc[20] != prices.iloc[20]
    kwargs = {"lookback": 2, "window": 10, "min_train": 5}

    base = ridge_signal(prices, **kwargs)
    altered = ridge_signal(changed, **kwargs)

    pd.testing.assert_series_equal(base.iloc[:20], altered.iloc[:20])


def test_ridge_signal_forgets_observations_outside_the_window():
    recent = [100 * 1.01**k for k in range(12)]
    old_a = [100, 105, 99, 109, 98, 108, 100, 110, 99, 109] * 8
    old_b = [100 + 3 * k for k in range(80)]
    prices_a = make_prices(old_a + recent)
    prices_b = make_prices(old_b + recent)
    recent_only = make_prices(recent)
    kwargs = {"lookback": 2, "window": 5, "min_train": 5}

    signal_a = ridge_signal(prices_a, **kwargs)
    signal_b = ridge_signal(prices_b, **kwargs)
    signal_recent = ridge_signal(recent_only, **kwargs)

    # Old returns leave the 5-sample training window after enough new bars.
    start = len(old_a) + 2 + 5
    expected = signal_recent.iloc[7:]
    pd.testing.assert_series_equal(
        signal_a.iloc[start:].reset_index(drop=True),
        expected.reset_index(drop=True),
    )
    pd.testing.assert_series_equal(
        signal_b.iloc[start:].reset_index(drop=True),
        expected.reset_index(drop=True),
    )


def test_ridge_signal_matches_manual_ridge_regression():
    prices = make_prices([100, 105, 99, 108, 102, 112, 100])
    kwargs = {"lookback": 2, "window": 4, "min_train": 4, "ridge": 1.0}

    signal = ridge_signal(prices, **kwargs)

    returns = prices.pct_change().to_numpy()
    x = np.array([[returns[j], returns[j - 1]] for j in range(2, 6)])
    y = np.array([returns[j + 1] for j in range(2, 6)])
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    z = (x - mean) / std
    penalty = kwargs["ridge"] * np.eye(2)
    slopes = np.linalg.solve(z.T @ z + penalty, z.T @ (y - y.mean()))
    current = np.array([returns[6], returns[5]])
    forecast = y.mean() + slopes @ ((current - mean) / std)

    assert signal.iloc[-1] == np.sign(forecast)
    assert signal.iloc[-1] != 0.0


def test_ridge_signal_penalty_changes_the_forecast():
    prices = make_prices([100, 110, 99, 110.88])

    weak = ridge_signal(
        prices, lookback=1, window=2, min_train=2, ridge=0.001
    )
    strong = ridge_signal(
        prices, lookback=1, window=2, min_train=2, ridge=100.0
    )

    assert weak.iloc[-1] == -1.0
    assert strong.iloc[-1] == 1.0


def test_ridge_signal_is_flat_for_constant_prices_or_short_history():
    constant = make_prices([100.0] * 100)
    short = random_prices(seed=6, periods=12)

    assert (ridge_signal(constant) == 0.0).all()
    assert (ridge_signal(short, lookback=2, min_train=10) == 0.0).all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lookback": 0},
        {"lookback": 2.5},
        {"window": 0},
        {"min_train": 0},
        {"min_train": float("nan")},
        {"window": 10, "min_train": 11},
        {"ridge": 0.0},
        {"ridge": -1.0},
        {"ridge": np.nan},
        {"ridge": np.inf},
        {"ridge": True},
        {"ridge": "1"},
    ],
)
def test_ridge_signal_rejects_bad_parameters(kwargs):
    prices = make_prices([100, 101, 102])
    with pytest.raises(ValueError):
        ridge_signal(prices, **kwargs)
