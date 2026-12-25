"""Build the self-contained QuantForge research report and dashboard.

Run from the repo root:

    python reports/build_report.py

The output is deterministic for the fixed seed, has no external assets, and is
written to ``docs/index.html``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import html
import math
from pathlib import Path

import numpy as np
import pandas as pd

from quantforge import (
    BacktestResult,
    DistortionStudy,
    Metrics,
    backtest,
    distortion_study,
    mean_reversion,
    momentum,
    ridge_signal,
    summarize,
    walk_forward_splits,
)
from quantforge.data import to_price_series

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "docs" / "index.html"
LINE_COLORS = ("#1f6f8b", "#d17a22", "#4f7d46", "#8a5fa8")
LOOKBACKS = (5, 10, 20, 40, 60)
FIXED_LOOKBACK = 20
RIDGE_LOOKBACK = 5
COST_BPS = 5.0
MIN_TRAIN_SIZE = 126
TEST_SIZE = 63
GAP = 1
SEED = 7
PERIODS = 500
START_PRICE = 100.0
MEAN_RETURN = 0.0003
VOLATILITY = 0.012


@dataclass(frozen=True)
class StrategySummary:
    name: str
    metrics: Metrics
    equity: pd.Series


@dataclass(frozen=True)
class WalkForwardFold:
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    lookback: int
    test_return: float
    test_sharpe: float


@dataclass(frozen=True)
class StrategyWalkForward:
    folds: tuple[WalkForwardFold, ...]
    selected: Metrics
    fixed_lookback: int
    fixed: Metrics


def simulated_prices(periods: int = PERIODS, seed: int = SEED) -> pd.Series:
    rng = np.random.default_rng(seed)
    daily_returns = rng.normal(MEAN_RETURN, VOLATILITY, periods)
    prices = START_PRICE * np.cumprod(1.0 + daily_returns)
    index = pd.bdate_range("2023-01-02", periods=periods)
    return pd.Series(prices, index=index)


def _slice_result(result: BacktestResult, index: pd.Index) -> BacktestResult:
    missing = index.difference(result.returns.index)
    if len(missing):
        raise ValueError("result does not cover every requested timestamp")
    returns = result.returns.loc[index]
    return BacktestResult(
        returns=returns,
        equity=(1.0 + returns).cumprod(),
        positions=result.positions.loc[index],
        turnover=result.turnover.loc[index],
        costs=result.costs.loc[index],
    )


def _signal_slice_bounds(
    close: pd.Series, test: pd.Index
) -> tuple[int, int]:
    start = close.index.get_loc(test[0]) - 1
    end = close.index.get_loc(test[-1])
    if start < 0 or start >= end:
        raise ValueError("test window must leave a signal observation")
    return start, end


def walk_forward_selection(
    prices: pd.Series,
    strategy: Callable[..., pd.Series],
    lookbacks: Sequence[int],
    *,
    cost_bps: float = COST_BPS,
    min_train_size: int = MIN_TRAIN_SIZE,
    test_size: int = TEST_SIZE,
    gap: int = GAP,
    fixed_lookback: int = FIXED_LOOKBACK,
) -> StrategyWalkForward:
    """Select a lookback on training windows and evaluate on later test windows.

    ``strategy`` must be causal: its signal at each date has to depend only on
    prices up to and including that date. Candidate signals are precomputed on
    the full series, but fold selection uses only training returns, and the
    selected signal is backtested once so costs and positions carry correctly
    across fold boundaries.
    """
    if not lookbacks:
        raise ValueError("lookbacks must not be empty")
    close = to_price_series(prices)
    splits = walk_forward_splits(
        close.index,
        min_train_size=min_train_size,
        test_size=test_size,
        gap=gap,
    )
    if not splits:
        raise ValueError("not enough prices for walk-forward selection")

    max_lookback = max(lookbacks)
    lookback_signals = {
        lookback: strategy(close, lookback=lookback)
        for lookback in lookbacks
    }
    if fixed_lookback not in lookback_signals:
        lookback_signals[fixed_lookback] = strategy(
            close, lookback=fixed_lookback
        )
    for lookback, signal in lookback_signals.items():
        if not isinstance(signal, pd.Series):
            raise TypeError("strategy must return a pandas Series")
        if not signal.index.equals(close.index):
            raise ValueError(
                f"signal index must match prices for lookback {lookback}"
            )
    candidates = {
        lookback: backtest(
            close, lookback_signals[lookback], cost_bps=cost_bps
        )
        for lookback in lookbacks
    }

    selected_signal = pd.Series(0.0, index=close.index)
    fixed_signal = pd.Series(0.0, index=close.index)
    fold_choices: list[tuple[int, pd.Index, pd.Index]] = []
    for train, test in splits:
        scoring_index = train[max_lookback + 1 :]
        if len(scoring_index) == 0:
            raise ValueError("training window is too short for the lookback grid")
        train_metrics = {
            lookback: summarize(_slice_result(candidates[lookback], scoring_index))
            for lookback in lookbacks
        }
        valid = [
            lookback
            for lookback in lookbacks
            if math.isfinite(train_metrics[lookback].sharpe)
        ]
        if not valid:
            raise ValueError("no candidate has a finite training Sharpe")
        chosen = max(
            valid,
            key=lambda lookback: (train_metrics[lookback].sharpe, -lookback),
        )
        start, end = _signal_slice_bounds(close, test)
        selected_signal.iloc[start:end] = lookback_signals[chosen].iloc[
            start:end
        ].to_numpy()
        fixed_signal.iloc[start:end] = lookback_signals[fixed_lookback].iloc[
            start:end
        ].to_numpy()
        fold_choices.append((chosen, train, test))

    selected_result = backtest(close, selected_signal, cost_bps=cost_bps)
    fixed_result = backtest(close, fixed_signal, cost_bps=cost_bps)
    oos_index = pd.Index(
        [timestamp for _, test in splits for timestamp in test]
    )
    folds = []
    for chosen, train, test in fold_choices:
        test_metrics = summarize(_slice_result(selected_result, test))
        folds.append(
            WalkForwardFold(
                train_end=train[-1],
                test_start=test[0],
                test_end=test[-1],
                lookback=chosen,
                test_return=test_metrics.total_return,
                test_sharpe=test_metrics.sharpe,
            )
        )
    return StrategyWalkForward(
        folds=tuple(folds),
        selected=summarize(_slice_result(selected_result, oos_index)),
        fixed_lookback=fixed_lookback,
        fixed=summarize(_slice_result(fixed_result, oos_index)),
    )


def fixed_strategy_summaries(
    prices: pd.Series, *, cost_bps: float = COST_BPS
) -> list[StrategySummary]:
    signals = (
        ("buy and hold", pd.Series(1.0, index=prices.index)),
        (f"momentum({FIXED_LOOKBACK})", momentum(prices, lookback=FIXED_LOOKBACK)),
        (
            f"mean_reversion({FIXED_LOOKBACK})",
            mean_reversion(prices, lookback=FIXED_LOOKBACK),
        ),
        (
            f"ridge_signal({RIDGE_LOOKBACK})",
            ridge_signal(prices, lookback=RIDGE_LOOKBACK),
        ),
    )
    summaries = []
    for name, signal in signals:
        result = backtest(prices, signal, cost_bps=cost_bps)
        equity = result.equity
        if equity.index[0] != prices.index[0]:
            equity = pd.concat(
                [pd.Series([1.0], index=[prices.index[0]]), equity]
            )
        summaries.append(
            StrategySummary(name=name, metrics=summarize(result), equity=equity)
        )
    return summaries


def _fmt_pct(value: float, *, signed: bool = False) -> str:
    if not math.isfinite(value):
        return "--"
    return f"{value:+.2%}" if signed else f"{value:.2%}"


def _fmt_num(value: float) -> str:
    if not math.isfinite(value):
        return "--"
    return f"{value:.2f}"


def _fmt_date(timestamp: pd.Timestamp) -> str:
    return timestamp.strftime("%Y-%m-%d")


def _line_chart(
    series: Sequence[tuple[str, pd.Series]], colors: Sequence[str]
) -> str:
    if len(series) != len(colors):
        raise ValueError("every chart series needs a color")
    width, height = 760, 320
    left, right, top, bottom = 56, 18, 16, 34
    plot_width = width - left - right
    plot_height = height - top - bottom
    start = min(values.index[0] for _, values in series)
    end = max(values.index[-1] for _, values in series)
    span_days = max((end - start).days, 1)
    all_values = [
        float(value) for _, values in series for value in values.to_numpy()
    ]
    if not all(math.isfinite(value) for value in all_values):
        raise ValueError("chart data must be finite")
    y_min, y_max = min(all_values), max(all_values)
    margin = (y_max - y_min) * 0.08 if y_max != y_min else 0.05
    y_min -= margin
    y_max += margin

    def x_coord(timestamp: pd.Timestamp) -> float:
        return left + (timestamp - start).days / span_days * plot_width

    def y_coord(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_height

    labels = ", ".join(name for name, _ in series)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Equity curves: {html.escape(labels)}">'
    ]
    for tick in range(5):
        value = y_min + (y_max - y_min) * tick / 4
        y = y_coord(value)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" '
            f'y2="{y:.1f}" stroke="#e4e4e4" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'class="axis-label">{value:.2f}</text>'
        )
    parts.append(
        f'<text x="{left}" y="{height - 10}" class="axis-label">'
        f"{_fmt_date(start)}</text>"
    )
    parts.append(
        f'<text x="{width - right}" y="{height - 10}" text-anchor="end" '
        f'class="axis-label">{_fmt_date(end)}</text>'
    )
    for (_, values), color in zip(series, colors, strict=True):
        coords = [
            f"{x_coord(timestamp):.1f},{y_coord(float(value)):.1f}"
            for timestamp, value in values.items()
        ]
        path = "M" + " L".join(coords)
        parts.append(
            f'<path d="{path}" fill="none" stroke="{color}" '
            'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _metrics_table(
    rows: Sequence[tuple[str, Metrics]], *, first_column: str = "strategy"
) -> str:
    body = []
    for name, metrics in rows:
        body.append(
            "<tr>"
            f"<th scope=\"row\">{html.escape(name)}</th>"
            f"<td>{_fmt_pct(metrics.total_return, signed=True)}</td>"
            f"<td>{_fmt_num(metrics.sharpe)}</td>"
            f"<td>{_fmt_pct(metrics.max_drawdown)}</td>"
            f"<td>{_fmt_num(metrics.annualized_turnover)}</td>"
            f"<td>{_fmt_pct(metrics.total_cost)}</td>"
            "</tr>"
        )
    return (
        "<div class=\"table-wrap\"><table>"
        f"<thead><tr><th>{html.escape(first_column)}</th>"
        "<th>total return</th><th>sharpe</th><th>max drawdown</th>"
        "<th>ann. turnover</th><th>total cost</th></tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def _bar_rows(items: Sequence[tuple[str, float]]) -> str:
    values = [value for _, value in items]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("bar chart values must be finite")
    low = min(0.0, min(values))
    high = max(0.0, max(values))
    span = high - low or 1.0
    zero = (0.0 - low) / span * 100
    rows = []
    for label, value in items:
        if value >= 0:
            left = zero
            width = value / span * 100
        else:
            left = (value - low) / span * 100
            width = -value / span * 100
        rows.append(
            "<div class=\"bar-row\">"
            f"<span class=\"bar-label\">{html.escape(label)}</span>"
            "<div class=\"bar-track\">"
            f"<span class=\"bar-zero\" style=\"left:{zero:.1f}%\"></span>"
            f"<span class=\"bar-fill\" style=\"left:{left:.1f}%;"
            f"width:{width:.1f}%\"></span>"
            "</div>"
            f"<span class=\"bar-value\">{_fmt_pct(value, signed=True)}</span>"
            "</div>"
        )
    return "\n".join(rows)


def _fold_table(studies: Sequence[tuple[str, StrategyWalkForward]]) -> str:
    body = []
    for name, study in studies:
        for fold in study.folds:
            body.append(
                "<tr>"
                f"<td>{html.escape(name)}</td>"
                f"<td>{_fmt_date(fold.train_end)}</td>"
                f"<td>{_fmt_date(fold.test_start)} to {_fmt_date(fold.test_end)}</td>"
                f"<td>{fold.lookback}</td>"
                f"<td>{_fmt_pct(fold.test_return, signed=True)}</td>"
                f"<td>{_fmt_num(fold.test_sharpe)}</td>"
                "</tr>"
            )
    return (
        "<div class=\"table-wrap\"><table>"
        "<thead><tr><th>strategy</th><th>train end</th><th>test window</th>"
        "<th>chosen lookback</th><th>test return</th><th>test sharpe</th>"
        "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def _walk_forward_summary(
    studies: Sequence[tuple[str, StrategyWalkForward]]
) -> str:
    rows = []
    for name, study in studies:
        rows.append((f"{name}, selected", study.selected))
        rows.append((f"{name}, fixed {study.fixed_lookback}", study.fixed))
    return _metrics_table(rows)


CSS = """
:root {
  color-scheme: light;
  --ink: #1f2328;
  --muted: #5c6570;
  --line: #d9dee3;
  --soft: #f4f6f8;
  --accent: #1f6f8b;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: #fbfcfd;
  color: var(--ink);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  line-height: 1.55;
}
main { max-width: 900px; margin: 0 auto; padding: 40px 22px 64px; }
.eyebrow {
  margin: 0 0 6px;
  color: var(--accent);
  font-size: 13px;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
h1 { margin: 0 0 12px; font-size: 30px; line-height: 1.2; }
h2 { margin: 36px 0 10px; font-size: 21px; }
.lead { max-width: 72ch; margin: 0; color: var(--muted); font-size: 17px; }
p { max-width: 76ch; }
code {
  padding: 1px 5px;
  border-radius: 4px;
  background: var(--soft);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.92em;
}
.table-wrap { overflow-x: auto; margin: 14px 0; }
table { width: 100%; border-collapse: collapse; font-size: 14px; }
th, td {
  padding: 8px 10px;
  border-bottom: 1px solid var(--line);
  text-align: right;
  white-space: nowrap;
}
th:first-child, td:first-child { text-align: left; }
thead th { color: var(--muted); font-weight: 600; }
tbody th { font-weight: 600; }
.chart { overflow-x: auto; margin: 18px 0 8px; padding: 12px; border: 1px solid var(--line); border-radius: 8px; background: #fff; }
.chart svg { display: block; width: 100%; min-width: 620px; height: auto; }
.axis-label { fill: var(--muted); font-size: 11px; font-family: inherit; }
.legend { display: flex; flex-wrap: wrap; gap: 10px 18px; margin: 8px 0 0; padding: 0; list-style: none; font-size: 13px; color: var(--muted); }
.swatch { display: inline-block; width: 10px; height: 10px; margin-right: 6px; border-radius: 2px; }
.bars { margin: 16px 0; }
.bar-row { display: grid; grid-template-columns: 110px 1fr 76px; gap: 10px; align-items: center; margin: 8px 0; font-size: 14px; }
.bar-label { color: var(--muted); }
.bar-track { position: relative; height: 18px; border-radius: 4px; background: var(--soft); }
.bar-zero { position: absolute; top: -2px; bottom: -2px; width: 1px; background: #8a949e; }
.bar-fill { position: absolute; top: 3px; bottom: 3px; border-radius: 2px; background: var(--accent); }
.bar-value { text-align: right; font-variant-numeric: tabular-nums; }
.note { padding: 10px 12px; border-left: 3px solid var(--accent); background: var(--soft); color: var(--muted); font-size: 14px; }
footer { margin-top: 40px; padding-top: 14px; border-top: 1px solid var(--line); color: var(--muted); font-size: 13px; }
@media (max-width: 560px) {
  main { padding-top: 24px; }
  h1 { font-size: 25px; }
  .bar-row { grid-template-columns: 86px 1fr 66px; font-size: 13px; }
}
"""


def build_report(output_path: Path) -> None:
    prices = simulated_prices()
    summaries = fixed_strategy_summaries(prices)
    distortion = distortion_study(
        prices, momentum(prices, lookback=FIXED_LOOKBACK), cost_bps=COST_BPS
    )
    momentum_wf = walk_forward_selection(prices, momentum, LOOKBACKS)
    mean_reversion_wf = walk_forward_selection(
        prices, mean_reversion, LOOKBACKS
    )
    walk_forward_studies = (
        ("momentum", momentum_wf),
        ("mean_reversion", mean_reversion_wf),
    )

    chart_series = [(summary.name, summary.equity) for summary in summaries]
    chart_svg = _line_chart(chart_series, LINE_COLORS)
    legend = "".join(
        f'<li><span class="swatch" style="background:{color}"></span>'
        f"{html.escape(name)}</li>"
        for (name, _), color in zip(chart_series, LINE_COLORS, strict=True)
    )
    strategy_rows = [(summary.name, summary.metrics) for summary in summaries]
    distortion_rows = (
        ("correct", distortion.correct),
        ("lookahead", distortion.lookahead),
        ("zero_cost", distortion.zero_cost),
    )

    start_text = _fmt_date(prices.index[0])
    end_text = _fmt_date(prices.index[-1])
    oos_folds = momentum_wf.folds
    oos_days = len(oos_folds) * TEST_SIZE
    oos_start = _fmt_date(oos_folds[0].test_start)
    oos_end = _fmt_date(oos_folds[-1].test_end)
    last_test_position = prices.index.get_loc(oos_folds[-1].test_end)
    unused_days = len(prices) - (last_test_position + 1)
    warmup_days = max(LOOKBACKS) + 1
    document = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QuantForge research report</title>
<style>{CSS}</style>
</head>
<body>
<main>
<header>
<p class="eyebrow">QuantForge</p>
<h1>Execution, costs, and walk-forward selection</h1>
<p class="lead">A reproducible study on a fixed simulated price series. The
point is not to find a winning strategy, but to see how accounting choices and
common backtesting mistakes change the reported numbers.</p>
</header>

<section>
<h2>Data and setup</h2>
<p>The series covers {start_text} to {end_text} ({len(prices)} business days).
A reference price of {START_PRICE:g} is compounded through seeded Gaussian
daily returns with mean {MEAN_RETURN:.2%} and standard deviation
{VOLATILITY:.1%} (seed {SEED}). Returns are independent by construction, so past
returns contain no information about future deviations from the mean;
strategies can still differ through average exposure and trading costs.</p>
<p>The strategy comparison and walk-forward baselines charge {COST_BPS:g} bps
on changes in target weight and start flat. The distortion study's zero-cost
variant keeps normal execution timing but sets the cost rate to zero.</p>
<p class="note">This is synthetic data for checking the engine and the
evaluation method. It is not evidence about any real market.</p>
</section>

<section>
<h2>Strategy comparison</h2>
<p>Buy and hold, momentum, mean reversion, and a rolling ridge model are run
through the same vectorized engine. The chart starts each curve at 1.0 before
the first holding period.</p>
{_metrics_table(strategy_rows)}
<div class="chart">
{chart_svg}
</div>
<ul class="legend">{legend}</ul>
</section>

<section>
<h2>How common mistakes distort momentum({FIXED_LOOKBACK})</h2>
<p>The same causal momentum signal is run normally, with same-bar look-ahead
execution, and with zero trading costs. The baseline and look-ahead variants
charge {COST_BPS:g} bps per unit of turnover; the look-ahead variant lets each
bar trade on the signal computed at that bar's own close, so the position sees
the return it is about to earn.</p>
{_metrics_table(distortion_rows, first_column="variant")}
<div class="bars">
{_bar_rows([
    ("correct", distortion.correct.total_return),
    ("lookahead", distortion.lookahead.total_return),
    ("zero_cost", distortion.zero_cost.total_return),
])}
</div>
</section>

<section>
<h2>Walk-forward lookback selection</h2>
<p>For momentum and mean reversion, each fold picks the lookback from
{", ".join(str(value) for value in LOOKBACKS)} with the highest net Sharpe on
the expanding training window only. Candidates are scored on a common window
starting after a {warmup_days}-bar warm-up. The chosen signal is then applied
to the next {TEST_SIZE}-bar test window after a {GAP}-bar gap, with the signal
at the end of the gap setting the position for the first test return.</p>
<p>The {len(oos_folds)} folds cover {oos_days} out-of-sample return days from
{oos_start} to {oos_end}; the final {unused_days} observations do not fill a
complete test window and are left unused.</p>
{_fold_table(walk_forward_studies)}
<p>The table below aggregates the test-window returns. It compares
walk-forward-selected lookbacks with a fixed {FIXED_LOOKBACK}-bar lookback over
the same out-of-sample dates. The selected portfolio is backtested once over
the stitched signal so positions and costs carry across fold boundaries.</p>
{_walk_forward_summary(walk_forward_studies)}
</section>

<section>
<h2>What the numbers show</h2>
<p>On this path, look-ahead execution changes momentum({FIXED_LOOKBACK})'s
total return from {_fmt_pct(distortion.correct.total_return, signed=True)} to
{_fmt_pct(distortion.lookahead.total_return, signed=True)}. That gap is
systematic: the position is chosen using the return it earns. Removing costs
changes the return to {_fmt_pct(distortion.zero_cost.total_return, signed=True)}.
Walk-forward momentum finishes at
{_fmt_pct(momentum_wf.selected.total_return, signed=True)} out of sample
versus {_fmt_pct(momentum_wf.fixed.total_return, signed=True)} for fixed
{FIXED_LOOKBACK}; mean reversion finishes at
{_fmt_pct(mean_reversion_wf.selected.total_return, signed=True)} versus
{_fmt_pct(mean_reversion_wf.fixed.total_return, signed=True)}. Because asset
returns are independent by construction, the differences between strategies
and lookbacks are not evidence of predictive skill; they reflect exposure,
trading costs, and sampling variation on one path.</p>
</section>

<section>
<h2>Limitations</h2>
<ul>
<li>One asset, daily close prices, no intraday fills, volume limits, borrow
costs, or taxes.</li>
<li>The simulated daily returns are independent Gaussian draws; any strategy
ranking on this single path reflects exposure, costs, and sampling variation
rather than skill.</li>
<li>The distortion study assumes the supplied signal is causal. Total cost is
the sum of per-period cost rates, not a compounded drag.</li>
<li>Walk-forward selection uses a small lookback grid and a single simulated
path, so it does not estimate how often the selection rule generalizes.</li>
</ul>
</section>

<footer>
<p>Generated by <code>python reports/build_report.py</code>. The output is
deterministic for the fixed seed and uses no external assets.</p>
</footer>
</main>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(document)


def main() -> None:
    build_report(DEFAULT_OUTPUT)
    print(f"wrote {DEFAULT_OUTPUT}")


if __name__ == "__main__":
    main()
