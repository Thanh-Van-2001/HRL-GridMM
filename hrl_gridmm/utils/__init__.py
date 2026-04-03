"""Performance metrics and utility functions (Section 6.2).

Exports convenience functions and the PerformanceMetrics dataclass for
evaluating market-making strategies.
"""

from hrl_gridmm.utils.metrics import (
    PerformanceMetrics,
    compute_dvr,
    compute_mdd,
    compute_sharpe,
)

__all__ = [
    "compute_sharpe",
    "compute_mdd",
    "compute_dvr",
    "PerformanceMetrics",
]
