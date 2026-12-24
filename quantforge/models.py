"""Order, fill, and position models for event-driven execution."""

from __future__ import annotations

from dataclasses import dataclass
import math

import pandas as pd


@dataclass(frozen=True)
class Order:
    """A signed quantity to trade at a timestamp; positive buys, negative sells."""

    timestamp: pd.Timestamp
    quantity: float

    def __post_init__(self) -> None:
        if not isinstance(self.timestamp, pd.Timestamp):
            raise TypeError("timestamp must be a pandas Timestamp")
        if not math.isfinite(self.quantity) or self.quantity == 0:
            raise ValueError("order quantity must be finite and non-zero")


@dataclass(frozen=True)
class Fill:
    """An executed order with price impact and commission in currency units."""

    order: Order
    price: float
    commission: float = 0.0
    slippage: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.price) or self.price <= 0:
            raise ValueError("fill price must be finite and positive")
        if not math.isfinite(self.commission) or self.commission < 0:
            raise ValueError("commission must be finite and non-negative")
        if not math.isfinite(self.slippage) or self.slippage < 0:
            raise ValueError("slippage must be finite and non-negative")


@dataclass
class Position:
    """Signed position quantity and average entry price."""

    quantity: float = 0.0
    average_price: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.quantity):
            raise ValueError("position quantity must be finite")
        if not math.isfinite(self.average_price) or self.average_price < 0:
            raise ValueError("average_price must be finite and non-negative")
        if self.quantity == 0 and self.average_price != 0:
            raise ValueError("a flat position must have a zero average price")

    def apply_fill(self, fill: Fill) -> None:
        """Update quantity and cost basis after a fill."""
        old_quantity = self.quantity
        fill_quantity = fill.order.quantity
        new_quantity = old_quantity + fill_quantity
        if not math.isfinite(new_quantity):
            raise ValueError("position quantity must remain finite")

        if old_quantity == 0 or old_quantity * fill_quantity > 0:
            self.average_price = (
                abs(old_quantity) * self.average_price
                + abs(fill_quantity) * fill.price
            ) / abs(new_quantity)
        elif new_quantity == 0:
            self.average_price = 0.0
        elif old_quantity * new_quantity < 0:
            self.average_price = fill.price

        self.quantity = new_quantity
