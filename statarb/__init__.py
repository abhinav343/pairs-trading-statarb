"""statarb: cointegration pairs trading with walk-forward validation and honest performance statistics."""
from . import backtest, kalman, metrics, selection, universe

__all__ = ["backtest", "kalman", "metrics", "selection", "universe"]
__version__ = "1.0.0"
