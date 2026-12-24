"""QuantForge: small, explicit backtesting primitives."""

from .engine import BacktestResult, backtest
from .metrics import Metrics, summarize
from .strategies import mean_reversion, momentum

__all__ = [
    "BacktestResult",
    "Metrics",
    "backtest",
    "mean_reversion",
    "momentum",
    "summarize",
]
