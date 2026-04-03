"""Event-driven market making simulator (Section 6.1).

Exports the MarketMakingSimulator which models simultaneous spot and
futures venue execution with realistic fill logic, fee structure, and
funding rate settlement.
"""

from hrl_gridmm.simulator.engine import MarketMakingSimulator

__all__ = ["MarketMakingSimulator"]
