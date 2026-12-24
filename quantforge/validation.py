"""Chronological validation helpers."""

from __future__ import annotations

import pandas as pd


def walk_forward_splits(
    index: pd.Index,
    *,
    min_train_size: int,
    test_size: int,
    gap: int = 0,
    step_size: int | None = None,
) -> list[tuple[pd.Index, pd.Index]]:
    """Return expanding-window train/test indexes in chronological order.

    ``gap`` observations are left unused between training and test data. The
    final incomplete test window is omitted.
    """
    if not isinstance(index, pd.Index):
        raise TypeError("index must be a pandas Index")
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("index must be sorted ascending without duplicates")
    if min_train_size < 1 or test_size < 1 or gap < 0:
        raise ValueError("train/test sizes must be positive and gap non-negative")
    step = test_size if step_size is None else step_size
    if step < 1:
        raise ValueError("step_size must be positive")

    splits = []
    train_end = min_train_size
    while train_end + gap + test_size <= len(index):
        test_start = train_end + gap
        test_end = test_start + test_size
        splits.append((index[:train_end], index[test_start:test_end]))
        train_end += step
    return splits
