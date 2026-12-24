"""Run QuantForge on a deterministic simulated price series."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantforge import backtest, mean_reversion, momentum, summarize


def simulated_prices(periods: int = 500, seed: int = 7) -> pd.Series:
    rng = np.random.default_rng(seed)
    daily_returns = rng.normal(0.0003, 0.012, periods)
    prices = 100.0 * np.cumprod(1.0 + daily_returns)
    index = pd.bdate_range("2023-01-02", periods=periods)
    return pd.Series(prices, index=index)


def main() -> None:
    prices = simulated_prices()
    print(f"Simulated prices: {prices.index[0].date()} to {prices.index[-1].date()}")
    print()

    for name, signal in (
        ("momentum(20)", momentum(prices, lookback=20)),
        ("mean_reversion(20)", mean_reversion(prices, lookback=20)),
    ):
        result = backtest(prices, signal, cost_bps=5)
        metrics = summarize(result)
        print(f"{name}")
        print(f"  total return       {metrics.total_return:+.2%}")
        print(f"  annualized return  {metrics.annualized_return:+.2%}")
        print(f"  annualized vol     {metrics.annualized_volatility:.2%}")
        print(f"  sharpe             {metrics.sharpe:.2f}")
        print(f"  sortino            {metrics.sortino:.2f}")
        print(f"  max drawdown       {metrics.max_drawdown:.2%}")
        print(f"  annualized turnover {metrics.annualized_turnover:.2f}")
        print(f"  total cost         {metrics.total_cost:.2%}")
        print()


if __name__ == "__main__":
    main()
