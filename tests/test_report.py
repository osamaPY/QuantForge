from pathlib import Path
import re

import numpy as np
import pandas as pd
import pytest

from quantforge import momentum
from reports.build_report import (
    build_report,
    fixed_strategy_summaries,
    walk_forward_selection,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_prices(periods=200, seed=3):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2024-01-02", periods=periods)
    returns = rng.normal(0.0, 0.01, periods)
    return pd.Series(100.0 * np.cumprod(1.0 + returns), index=index)


def constant_side(prices, lookback):
    value = 1.0 if lookback == 1 else -1.0
    return pd.Series(value, index=prices.index)


def switching_prices():
    returns = np.zeros(130)
    pattern = np.array([0.001, -0.001])
    returns[1:40] = 0.004 + np.resize(pattern, 39)
    returns[40:70] = -0.02 + np.resize(pattern, 30)
    index = pd.bdate_range("2024-01-02", periods=len(returns))
    return pd.Series(100.0 * np.cumprod(1.0 + returns), index=index)


@pytest.fixture(scope="module")
def generated_report(tmp_path_factory):
    path = tmp_path_factory.mktemp("report") / "index.html"
    build_report(path)
    return path.read_text(encoding="utf-8")


def test_walk_forward_selection_ignores_future_prices():
    prices = make_prices()
    kwargs = {
        "cost_bps": 5.0,
        "min_train_size": 40,
        "test_size": 30,
        "gap": 1,
        "fixed_lookback": 5,
    }
    base = walk_forward_selection(prices, momentum, (2, 5), **kwargs)
    alt = make_prices(seed=99)

    changed_test = prices.copy()
    changed_test.loc[
        changed_test.index >= base.folds[0].test_start
    ] = alt.loc[alt.index >= base.folds[0].test_start].to_numpy()
    altered_test = walk_forward_selection(
        changed_test, momentum, (2, 5), **kwargs
    )
    assert altered_test.folds[0].lookback == base.folds[0].lookback

    changed_later = prices.copy()
    changed_later.loc[
        changed_later.index > base.folds[0].test_end
    ] = alt.loc[alt.index > base.folds[0].test_end].to_numpy()
    altered_later = walk_forward_selection(
        changed_later, momentum, (2, 5), **kwargs
    )
    assert altered_later.folds[0] == base.folds[0]
    assert len(base.folds) > 1


def test_walk_forward_charges_boundary_turnover_and_compounds():
    prices = switching_prices()
    cost_bps = 5.0
    study = walk_forward_selection(
        prices,
        constant_side,
        (1, 2),
        cost_bps=cost_bps,
        min_train_size=40,
        test_size=30,
        gap=1,
        fixed_lookback=1,
    )

    assert len(study.folds) == 2
    assert [fold.lookback for fold in study.folds] == [1, 2]

    rate = cost_bps / 10_000.0
    returns = prices.pct_change().to_numpy()
    oos_positions = prices.index.get_indexer(
        [fold.test_start for fold in study.folds]
    )
    assert oos_positions.tolist() == [41, 71]
    expected_returns = np.concatenate(
        [
            np.ones(30) * returns[41:71],
            -np.ones(30) * returns[71:101],
        ]
    )
    expected_costs = np.concatenate(
        [np.r_[rate, np.zeros(29)], np.r_[2 * rate, np.zeros(29)]]
    )
    expected_total = float(
        np.prod(1.0 + expected_returns - expected_costs) - 1.0
    )

    assert study.selected.total_cost == pytest.approx(3 * rate)
    assert study.selected.total_return == pytest.approx(expected_total)
    compounded = float(
        np.prod([1.0 + fold.test_return for fold in study.folds]) - 1.0
    )
    assert study.selected.total_return == pytest.approx(compounded)


def test_single_candidate_matches_fixed_comparator():
    prices = switching_prices()
    study = walk_forward_selection(
        prices,
        constant_side,
        (1,),
        min_train_size=40,
        test_size=30,
        gap=1,
        fixed_lookback=1,
    )

    assert study.selected.total_return == pytest.approx(
        study.fixed.total_return
    )
    assert study.selected.total_cost == pytest.approx(study.fixed.total_cost)


def test_walk_forward_rejects_empty_lookbacks_and_short_history():
    prices = make_prices()
    with pytest.raises(ValueError, match="lookbacks"):
        walk_forward_selection(prices, momentum, ())
    with pytest.raises(ValueError, match="not enough prices"):
        walk_forward_selection(make_prices(periods=30), momentum, (2, 5))


def test_walk_forward_rejects_undefined_training_sharpe():
    prices = pd.Series(
        100.0, index=pd.bdate_range("2024-01-02", periods=200)
    )
    with pytest.raises(ValueError, match="finite training Sharpe"):
        walk_forward_selection(
            prices,
            momentum,
            (2, 5),
            min_train_size=40,
            test_size=30,
            gap=1,
        )


def test_walk_forward_rejects_signal_with_mismatched_index():
    prices = make_prices()

    def truncated_signal(prices, lookback):
        return constant_side(prices, lookback).iloc[1:]

    with pytest.raises(ValueError, match="signal index"):
        walk_forward_selection(
            prices,
            truncated_signal,
            (1,),
            min_train_size=40,
            test_size=30,
            gap=1,
            fixed_lookback=2,
        )


def test_fixed_strategy_summaries_match_prices():
    prices = make_prices(periods=80)
    summaries = fixed_strategy_summaries(prices)

    assert [summary.name for summary in summaries] == [
        "buy and hold",
        "momentum(20)",
        "mean_reversion(20)",
        "ridge_signal(5)",
    ]
    for summary in summaries:
        assert summary.equity.index.equals(prices.index)
        assert summary.equity.iloc[0] == 1.0
        assert summary.equity.iloc[-1] == pytest.approx(
            1.0 + summary.metrics.total_return
        )


def test_build_report_writes_self_contained_dashboard(generated_report):
    assert generated_report.startswith("<!doctype html>")
    assert "Walk-forward lookback selection" in generated_report
    assert "How common mistakes distort momentum(20)" in generated_report
    assert generated_report.count("<path d=") == 4
    for marker in ("<script", "<link", " src=", " href="):
        assert marker not in generated_report
    assert re.search(
        r"\b(?:nan|inf|infinity)\b", generated_report, re.IGNORECASE
    ) is None


def test_committed_dashboard_matches_generator(generated_report):
    committed = (REPO_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert generated_report == committed
