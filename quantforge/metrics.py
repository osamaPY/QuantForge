"""Performance statistics for a backtest result."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .engine import BacktestResult


@dataclass(frozen=True)
class Metrics:
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    annualized_turnover: float
    total_cost: float


def _sharpe(returns: pd.Series, periods_per_year: int) -> float:
    if len(returns) < 2:
        return math.nan
    std = returns.std(ddof=1)
    if not np.isfinite(std) or std == 0:
        return math.nan
    return float(returns.mean() / std * math.sqrt(periods_per_year))


def _sortino(returns: pd.Series, periods_per_year: int) -> float:
    downside = returns.clip(upper=0.0)
    downside_deviation = math.sqrt(float((downside**2).mean()))
    if downside_deviation == 0:
        return math.nan
    return float(returns.mean() / downside_deviation * math.sqrt(periods_per_year))


def summarize(
    result: BacktestResult, *, periods_per_year: int = 252
) -> Metrics:
    """Compute standard performance metrics from a :class:`BacktestResult`."""
    returns = result.returns
    if returns.empty:
        raise ValueError("cannot summarize an empty backtest")

    growth = float((1.0 + returns).prod())
    periods = len(returns)
    total_return = growth - 1.0
    if growth <= 0:
        annualized_return = -1.0
    else:
        annualized_return = growth ** (periods_per_year / periods) - 1.0

    annualized_volatility = float(returns.std(ddof=1) * math.sqrt(periods_per_year)) if periods > 1 else math.nan

    equity = pd.concat(
        [pd.Series([1.0]), (1.0 + returns).cumprod()], ignore_index=True
    )
    drawdown = equity / equity.cummax() - 1.0
    max_drawdown = float(drawdown.min())

    return Metrics(
        total_return=total_return,
        annualized_return=float(annualized_return),
        annualized_volatility=float(annualized_volatility),
        sharpe=_sharpe(returns, periods_per_year),
        sortino=_sortino(returns, periods_per_year),
        max_drawdown=max_drawdown,
        annualized_turnover=float(result.turnover.mean() * periods_per_year),
        total_cost=float(result.costs.sum()),
    )
