"""TCN adverse selection predictor (Section 4.3).

Exports the TCNPredictor which estimates the probability of toxic order
flow from a 300-step microstructure feature window (30 seconds at 100ms
sampling).
"""

from hrl_gridmm.tcn.predictor import TCNPredictor

__all__ = ["TCNPredictor"]
