"""Synthetic market data generation for backtesting (Section 6.1).

Exports the DataLoader which generates realistic crypto OHLCV + LOB data
for four trading pairs with configurable time ranges and train/val/test
splits.
"""

from hrl_gridmm.data.loader import DataLoader

__all__ = ["DataLoader"]
