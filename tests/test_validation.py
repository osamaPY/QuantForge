import pandas as pd
import pytest

from quantforge import walk_forward_splits


def test_walk_forward_splits_expand_training_and_respect_gap():
    index = pd.RangeIndex(10)

    splits = walk_forward_splits(
        index, min_train_size=4, test_size=2, gap=1, step_size=2
    )

    assert [(train.tolist(), test.tolist()) for train, test in splits] == [
        ([0, 1, 2, 3], [5, 6]),
        ([0, 1, 2, 3, 4, 5], [7, 8]),
    ]


def test_walk_forward_omits_incomplete_final_test_window():
    splits = walk_forward_splits(pd.RangeIndex(5), min_train_size=3, test_size=3)

    assert splits == []


def test_walk_forward_rejects_non_chronological_or_duplicate_indexes():
    with pytest.raises(ValueError):
        walk_forward_splits(pd.Index([2, 1, 3]), min_train_size=1, test_size=1)
    with pytest.raises(ValueError):
        walk_forward_splits(pd.Index([1, 1, 2]), min_train_size=1, test_size=1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_train_size": 0, "test_size": 1},
        {"min_train_size": 1, "test_size": 0},
        {"min_train_size": 1, "test_size": 1, "gap": -1},
        {"min_train_size": 1, "test_size": 1, "step_size": 0},
    ],
)
def test_walk_forward_rejects_invalid_sizes(kwargs):
    with pytest.raises(ValueError):
        walk_forward_splits(pd.RangeIndex(5), **kwargs)
