"""Price input validation."""

from __future__ import annotations

import numpy as np
import pandas as pd


def to_price_series(prices: pd.Series | pd.DataFrame) -> pd.Series:
    """Return a clean close-price Series indexed by increasing timestamps.

    Accepts a Series of close prices or a DataFrame with a ``close`` column.
    """
    if isinstance(prices, pd.DataFrame):
        if "close" not in prices.columns:
            raise ValueError("prices DataFrame must have a 'close' column")
        series = prices["close"].rename(None)
    elif isinstance(prices, pd.Series):
        series = prices
    else:
        raise TypeError("prices must be a pandas Series or DataFrame")

    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("prices must be indexed by timestamps")
    if not series.index.is_monotonic_increasing:
        raise ValueError("price index must be sorted ascending")
    if series.index.has_duplicates:
        raise ValueError("price index must not contain duplicate timestamps")

    clean = series.astype(float)
    if not np.isfinite(clean).all():
        raise ValueError("prices must be finite and non-missing")
    if (clean <= 0).any():
        raise ValueError("prices must be strictly positive")
    return clean
