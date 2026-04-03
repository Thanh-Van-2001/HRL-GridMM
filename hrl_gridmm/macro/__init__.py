"""Macro-level regime classification agent (Section 4.1).

Exports the MacroAgent which classifies market regimes from 60-bar
feature windows and selects (mode, risk_posture) tuples that govern
downstream meso and micro layers.
"""

from hrl_gridmm.macro.agent import MacroAgent

__all__ = ["MacroAgent"]
