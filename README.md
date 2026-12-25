# QuantForge

Live report and dashboard: <https://osamapy.github.io/QuantForge/>

A small, explicit backtesting engine in Python. It focuses on the parts that
are easy to get wrong: execution timing, transaction costs, position accounting,
and performance measurement.

The engine includes both a vectorized long/short backtest and an event-driven
execution path, causal momentum, mean-reversion and rolling ridge-regression
strategies, standard metrics, and expanding-window walk-forward splits. It
also measures how two common backtesting mistakes distort reported
performance.

## Timing and accounting rules

- A signal at date `t` uses prices up to and including the close of `t`.
- The target weight is entered at that close and earns the close-to-close
  return over the following period. Equivalently, the position held for the
  return from `t-1` to `t` is `signal[t-1]`.
- Weights must be between `-1` (fully short) and `1` (fully long). The first
  holding period starts flat, so establishing the first position is a trade.
- Costs are `cost_bps` basis points charged on every change in absolute weight,
  `|position[t] - position[t-1]|`; `slippage_bps` adds a separate proportional
  charge.
- Returns compound multiplicatively; equity starts at `1.0`.

## Install

Requires Python 3.10+.

Install the tagged release from GitHub:

```powershell
pip install "quantforge @ git+https://github.com/osamaPY/QuantForge.git@v0.1.0"
```

For development, work in a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Example

```python
import numpy as np
import pandas as pd

from quantforge import backtest, momentum, summarize

rng = np.random.default_rng(7)
index = pd.bdate_range("2023-01-02", periods=500)
prices = pd.Series(100.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.012, 500)), index=index)

signal = momentum(prices, lookback=20)
result = backtest(prices, signal, cost_bps=5)
metrics = summarize(result)

print(metrics)
```

`python examples/demo.py` runs the included strategies on a fixed simulated
price series and prints their metrics, then compares the correct momentum
backtest against the look-ahead and zero-cost variants. The seed makes the
output reproducible.

## What is included

- `quantforge.data`: close-price validation (sorted timestamps, positive finite
  values, `Series` or `DataFrame` with a `close` column).
- `quantforge.engine.backtest`: vectorized simulator returning returns, equity,
  positions, turnover, and costs.
- `quantforge.execution.event_backtest`: event-driven single-asset execution
  using signed target quantities, explicit orders and fills, commission, and
  adverse slippage.
- `quantforge.validation.walk_forward_splits`: expanding chronological
  training windows, optional gap, and fixed-size test windows.
- `quantforge.distortions.distortion_study`: runs the same signal correctly,
  with same-bar (look-ahead) execution, and with zero costs, so the effect of
  each mistake is visible side by side.
- `quantforge.strategies`: `momentum` (sign of trailing return),
  `mean_reversion` (faded trailing z-score, clipped to `[-1, 1]`), and
  `ridge_signal` (causal rolling ridge regression on lagged returns, traded
  as the sign of its next-bar forecast; by default 5 lags, a 120-bar training
  window, and flat until 60 training samples exist).
- `quantforge.metrics.summarize`: total and annualized return, annualized
  volatility, Sharpe, Sortino, max drawdown, annualized turnover, total cost.

## Benchmark against backtesting.py

Install the optional benchmark dependency and run the comparison on a
deterministic simulated series:

```powershell
pip install -e ".[bench]"
python benchmarks/compare_backtesting.py
```

The script runs a long/flat momentum signal through both engines at the bar
close with the same commission and prints total return, max drawdown, and
median runtime. `tests/test_benchmark.py` checks that both equity curves
agree; CI installs the benchmark extra so the check runs there too.

## Research report and dashboard

`docs/index.html` is a self-contained report on the fixed simulated series. It
compares buy-and-hold with the three strategies, measures the look-ahead and
zero-cost distortions, and runs expanding-window walk-forward lookback
selection for momentum and mean reversion. The simulated daily returns are
independent Gaussian draws, so the report is a check of the engine and
evaluation method, not evidence of predictive skill.

Regenerate it with the same seed:

```powershell
python reports/build_report.py
```

## Tests

```powershell
pytest
```

The suite checks buy-and-hold equivalence, cost and fill accounting, turnover,
walk-forward ordering, future-data isolation, metric formulas, input
validation, distortion variants, and the causal behavior of each strategy. It
also checks that the committed dashboard matches the generator.

## Limitations

- One asset, daily close prices, no intraday fills, volume limits, borrow costs,
  or taxes.
- Signals are treated as known at the close they are computed from; real
  execution could occur at the next open instead.
- Weights are applied to current equity each period. Costs are charged only on
  changes in the target weight, so rebalancing drift back to a constant
  fractional weight is not charged.
- Walk-forward splits are provided, but parameter selection remains the
  caller's responsibility.
- Sharpe and Sortino are reported as `nan` when the denominator is zero (for
  example, zero volatility or no losing periods).

## License

MIT. See `LICENSE`.
