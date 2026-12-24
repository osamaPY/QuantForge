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
