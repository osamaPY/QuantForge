"""Simple causal signal generators.

Every signal at date ``t`` uses prices up to and including ``t`` only. The
engine shifts it by one period before it earns a return.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import to_price_series


def momentum(
    prices: pd.Series | pd.DataFrame, lookback: int = 20
) -> pd.Series:
    """Long after a positive trailing return, short after a negative one."""
    if lookback < 1:
        raise ValueError("lookback must be at least 1")
    close = to_price_series(prices)
    trailing = close.pct_change(lookback)
    return np.sign(trailing).fillna(0.0)


def mean_reversion(
    prices: pd.Series | pd.DataFrame, lookback: int = 20
) -> pd.Series:
    """Fade moves away from a trailing rolling mean, scaled by z-score.

    The target weight is ``-z / 2`` clipped to [-1, 1], where ``z`` is the
    current price's z-score over the trailing window. Flat until the window is
    full or when the rolling standard deviation is zero.
    """
    if lookback < 2:
        raise ValueError("lookback must be at least 2")
    close = to_price_series(prices)
    mean = close.rolling(lookback).mean()
    std = close.rolling(lookback).std(ddof=1)
    z = (close - mean) / std.replace(0.0, np.nan)
    signal = (-z / 2.0).clip(-1.0, 1.0)
    return signal.fillna(0.0)


def ridge_signal(
    prices: pd.Series | pd.DataFrame,
    lookback: int = 5,
    *,
    window: int = 120,
    min_train: int = 60,
    ridge: float = 1.0,
) -> pd.Series:
    """Long or short the sign of a rolling ridge forecast of next-bar return.

    At each close, a linear model maps the last ``lookback`` returns to the
    next return. Features are standardized on the training window only, then
    fit on the trailing ``window`` samples whose targets are already known,
    with an unpenalized intercept and a ``ridge`` penalty on the slopes. The
    signal stays flat until ``min_train`` samples exist.
    """
    for name, value in (
        ("lookback", lookback),
        ("window", window),
        ("min_train", min_train),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer")
    lookback = int(lookback)
    window = int(window)
    min_train = int(min_train)
    if min_train > window:
        raise ValueError("min_train must not exceed window")
    if isinstance(ridge, bool) or not isinstance(
        ridge, (int, float, np.integer, np.floating)
    ):
        raise ValueError("ridge must be finite and positive")
    ridge = float(ridge)
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")
    close = to_price_series(prices)
    signal = np.zeros(len(close))
    first = lookback + min_train
    if len(close) <= first:
        return pd.Series(signal, index=close.index)

    returns = close.pct_change()
    features = np.column_stack(
        [returns.shift(k).to_numpy() for k in range(lookback)]
    )
    targets = returns.shift(-1).to_numpy()
    penalty_sqrt = np.sqrt(ridge) * np.eye(lookback)

    for i in range(first, len(close)):
        start = max(lookback, i - window)
        x = features[start:i]
        y = targets[start:i]
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        std[std == 0] = 1.0
        z = (x - mean) / std
        y_mean = y.mean()
        system = np.vstack([z, penalty_sqrt])
        rhs = np.concatenate([y - y_mean, np.zeros(lookback)])
        slopes = np.linalg.lstsq(system, rhs, rcond=None)[0]
        forecast = y_mean + slopes @ ((features[i] - mean) / std)
        signal[i] = np.sign(forecast)
    return pd.Series(signal, index=close.index)
