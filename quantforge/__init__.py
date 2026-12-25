"""QuantForge: small, explicit backtesting primitives."""

from .distortions import DistortionStudy, distortion_study
from .engine import BacktestResult, backtest
from .execution import EventBacktestResult, event_backtest
from .metrics import Metrics, summarize
from .models import Fill, Order, Position
from .strategies import mean_reversion, momentum, ridge_signal
from .validation import walk_forward_splits

__all__ = [
    "BacktestResult",
    "DistortionStudy",
    "EventBacktestResult",
    "Fill",
    "Metrics",
    "Order",
    "Position",
    "backtest",
    "distortion_study",
    "event_backtest",
    "mean_reversion",
    "momentum",
    "ridge_signal",
    "summarize",
    "walk_forward_splits",
]
