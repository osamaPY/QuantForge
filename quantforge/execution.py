"""Event-driven single-asset backtesting."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .data import to_price_series
from .models import Fill, Order, Position


@dataclass(frozen=True)
class EventBacktestResult:
    """Daily marked equity and execution records from an event-driven run."""

    returns: pd.Series
    equity: pd.Series
    positions: pd.Series
    costs: pd.Series
    fills: tuple[Fill, ...]


def event_backtest(
    prices: pd.Series | pd.DataFrame,
    target_positions: pd.Series,
    *,
    initial_cash: float = 100_000.0,
    commission_bps: float = 0.0,
    slippage_bps: float = 0.0,
) -> EventBacktestResult:
    """Trade signed target quantities at each close and mark equity to market.

    Signals are applied at their own timestamp's close, so a position earns
    price changes only after it has been established. Slippage worsens the fill
    price in the direction of the trade; commission is charged on fill notional.
    """
    close = to_price_series(prices)
    if close.empty:
        raise ValueError("prices must contain at least one timestamp")
    if not isinstance(target_positions, pd.Series):
        raise TypeError("target_positions must be a pandas Series")
    targets = target_positions.reindex(close.index)
    if targets.isna().any():
        raise ValueError("target_positions must cover every price timestamp")
    target_values = targets.to_numpy(dtype=float)
    if not np.isfinite(target_values).all():
        raise ValueError("target_positions must be finite")
    if not math.isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError("initial_cash must be finite and positive")
    for name, value in (
        ("commission_bps", commission_bps),
        ("slippage_bps", slippage_bps),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if slippage_bps >= 10_000:
        raise ValueError("slippage_bps must be less than 10000")

    position = Position()
    cash = initial_cash
    equity_values: list[float] = []
    position_values: list[float] = []
    cost_values: list[float] = []
    fills: list[Fill] = []

    for timestamp, market_price, target in zip(
        close.index, close.to_numpy(), target_values
    ):
        quantity = float(target - position.quantity)
        costs = 0.0
        if quantity != 0:
            order = Order(timestamp, quantity)
            slippage_rate = slippage_bps / 10_000.0
            fill_price = float(
                market_price * (1.0 + math.copysign(slippage_rate, quantity))
            )
            slippage = abs(quantity) * abs(fill_price - market_price)
            commission = abs(quantity * fill_price) * commission_bps / 10_000.0
            fill = Fill(order, fill_price, commission, slippage)
            position.apply_fill(fill)
            cash -= quantity * fill_price + commission
            costs = commission + slippage
            fills.append(fill)

        equity_values.append(cash + position.quantity * market_price)
        position_values.append(position.quantity)
        cost_values.append(costs)

    equity = pd.Series(equity_values, index=close.index, name="equity")
    returns = equity.pct_change()
    returns.iloc[0] = equity.iloc[0] / initial_cash - 1.0
    returns.name = "returns"
    return EventBacktestResult(
        returns=returns,
        equity=equity,
        positions=pd.Series(position_values, index=close.index, name="position"),
        costs=pd.Series(cost_values, index=close.index, name="cost"),
        fills=tuple(fills),
    )
