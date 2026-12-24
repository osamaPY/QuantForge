import pandas as pd
import pytest

from quantforge.data import to_price_series


def test_accepts_series_and_close_dataframe():
    index = pd.date_range("2024-01-01", periods=3, freq="D")
    prices = pd.Series([10.0, 11.0, 12.0], index=index)
    frame = pd.DataFrame({"open": [9.0, 10.0, 11.0], "close": [10.0, 11.0, 12.0]}, index=index)

    pd.testing.assert_series_equal(to_price_series(prices), prices)
    pd.testing.assert_series_equal(to_price_series(frame), prices)


def test_rejects_unsorted_or_duplicate_index():
    index = pd.date_range("2024-01-03", periods=3, freq="D")[::-1]
    with pytest.raises(ValueError):
        to_price_series(pd.Series([1.0, 2.0, 3.0], index=index))

    dup = pd.DatetimeIndex(["2024-01-01", "2024-01-01"])
    with pytest.raises(ValueError):
        to_price_series(pd.Series([1.0, 2.0], index=dup))


def test_rejects_missing_or_non_positive_prices():
    index = pd.date_range("2024-01-01", periods=3, freq="D")
    with pytest.raises(ValueError):
        to_price_series(pd.Series([1.0, float("nan"), 3.0], index=index))
    with pytest.raises(ValueError):
        to_price_series(pd.Series([1.0, 0.0, 3.0], index=index))
    with pytest.raises(ValueError):
        to_price_series(pd.Series([1.0, -2.0, 3.0], index=index))
    with pytest.raises(ValueError):
        to_price_series(pd.Series([1.0, float("inf"), 3.0], index=index))


def test_rejects_missing_close_column_and_non_datetime_index():
    frame = pd.DataFrame({"open": [1.0, 2.0]})
    with pytest.raises(ValueError):
        to_price_series(frame)
    with pytest.raises(ValueError):
        to_price_series(pd.Series([1.0, 2.0], index=[0, 1]))
