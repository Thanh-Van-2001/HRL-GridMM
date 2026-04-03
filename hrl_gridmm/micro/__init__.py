"""Micro-level grid execution engine (Section 4.4).

Exports the MicroEngine which deploys V-shaped, trend-skewed quote grids
with inventory decay, dual hedging modes, and circuit-breaker logic.
"""

from hrl_gridmm.micro.engine import MicroEngine

__all__ = ["MicroEngine"]
