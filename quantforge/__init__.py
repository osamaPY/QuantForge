"""QuantForge: small, explicit backtesting primitives."""

from .engine import BacktestResult, backtest
from .execution import EventBacktestResult, event_backtest
from .metrics import Metrics, summarize
from .models import Fill, Order, Position
from .strategies import mean_reversion, momentum
from .validation import walk_forward_splits

__all__ = [
    "BacktestResult",
    "EventBacktestResult",
    "Fill",
    "Metrics",
    "Order",
    "Position",
    "backtest",
    "event_backtest",
    "mean_reversion",
    "momentum",
    "summarize",
    "walk_forward_splits",
]
