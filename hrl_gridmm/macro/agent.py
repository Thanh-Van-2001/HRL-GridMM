"""MacroAgent -- Transformer-inspired regime classifier (Section 4.1).

The macro agent ingests a 60x12 feature matrix (60 one-minute bars, each
with 12 features) and emits one of six discrete actions:

    {Mode1, Mode2} x {Conservative, Normal, Aggressive}

Architecture
------------
A lightweight Transformer encoder (2 layers, 4 heads, d_model=64) is the
target architecture for production training.  This module ships a
**feature-based heuristic** that approximates the Transformer's learned
mapping so the system can run without a PyTorch dependency.  The heuristic
is calibrated against HMM-labelled regime states (trend-up, trend-down,
sideways, high-vol) and can be swapped for a trained checkpoint later.

Feature layout (per bar, 12 dims)
----------------------------------
 0: log-return            1: realised volatility (10s)
 2: bid-ask spread        3: order-flow imbalance
 4: trade intensity       5: VWAP deviation
 6: book depth ratio      7: mid-price momentum (5-bar)
 8: Hurst exponent est.   9: funding rate
10: open interest delta  11: volume z-score
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Public enums
# ---------------------------------------------------------------------------

class HedgingMode(Enum):
    """Hedging mode selected by the macro agent."""
    MODE1 = "Mode1"  # static spot + futures sell-only
    MODE2 = "Mode2"  # dual active grid


class RiskPosture(Enum):
    """Risk aggressiveness level."""
    CONSERVATIVE = "Conservative"
    NORMAL = "Normal"
    AGGRESSIVE = "Aggressive"


class RegimeState(Enum):
    """HMM-labelled hidden states used for pre-training."""
    TREND_UP = 0
    TREND_DOWN = 1
    SIDEWAYS = 2
    HIGH_VOL = 3


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class MacroConfig:
    """Hyper-parameters for the macro agent."""
    # Transformer architecture (for documentation / future training)
    n_layers: int = 2
    n_heads: int = 4
    d_model: int = 64
    d_ff: int = 128
    dropout: float = 0.1

    # Feature window
    window_bars: int = 60
    n_features: int = 12

    # Heuristic thresholds
    vol_high_pct: float = 75.0        # percentile for high-vol regime
    trend_abs_threshold: float = 0.15  # cumulative log-return threshold
    momentum_smoothing: int = 10       # EMA bars for momentum signal
    sortino_window: int = 5            # bars for rolling Sortino (5-min)
    risk_free_rate: float = 0.0        # annualised, set to 0 for crypto

    # Sortino
    sortino_min_observations: int = 3


# ---------------------------------------------------------------------------
# MacroAgent
# ---------------------------------------------------------------------------

class MacroAgent:
    """Regime classifier that selects (mode, risk_posture) every macro tick.

    Parameters
    ----------
    config : MacroConfig, optional
        Override default hyper-parameters.

    Usage
    -----
    >>> agent = MacroAgent()
    >>> features = np.random.randn(60, 12)
    >>> mode, posture = agent.select_action(features)
    >>> reward = agent.compute_reward(returns_5min)
    """

    def __init__(self, config: Optional[MacroConfig] = None) -> None:
        self.cfg = config or MacroConfig()
        self._vol_history: List[float] = []
        self._return_buffer: List[float] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select_action(
        self, features_60x12: np.ndarray
    ) -> Tuple[HedgingMode, RiskPosture]:
        """Classify current regime and return (mode, risk_posture).

        Parameters
        ----------
        features_60x12 : np.ndarray, shape (60, 12)
            Rolling window of 60 one-minute bars with 12 features each.

        Returns
        -------
        mode : HedgingMode
        risk_posture : RiskPosture
        """
        features = np.asarray(features_60x12, dtype=np.float64)
        if features.shape != (self.cfg.window_bars, self.cfg.n_features):
            raise ValueError(
                f"Expected shape ({self.cfg.window_bars}, {self.cfg.n_features}), "
                f"got {features.shape}"
            )

        regime = self._classify_regime(features)
        mode = self._select_mode(regime, features)
        posture = self._select_posture(regime, features)
        return mode, posture

    def compute_reward(self, returns_5min: np.ndarray) -> float:
        """Rolling 5-minute Sortino ratio.

        Parameters
        ----------
        returns_5min : np.ndarray
            Array of per-bar returns within the last 5-minute window.

        Returns
        -------
        sortino : float
            Sortino ratio (0.0 if insufficient data or zero downside deviation).
        """
        returns = np.asarray(returns_5min, dtype=np.float64)
        if len(returns) < self.cfg.sortino_min_observations:
            return 0.0

        excess = returns - self.cfg.risk_free_rate
        mean_excess = float(np.mean(excess))
        downside = excess[excess < 0.0]

        if len(downside) == 0:
            # No downside observations -- treat as infinite Sortino, cap it.
            return 10.0 if mean_excess > 0 else 0.0

        downside_dev = float(np.sqrt(np.mean(downside ** 2)))
        if downside_dev < 1e-12:
            return 10.0 if mean_excess > 0 else 0.0

        sortino = mean_excess / downside_dev
        return float(np.clip(sortino, -10.0, 10.0))

    # ------------------------------------------------------------------
    # Regime classification (heuristic proxy for Transformer)
    # ------------------------------------------------------------------

    def _classify_regime(self, features: np.ndarray) -> RegimeState:
        """Heuristic regime classifier calibrated to HMM labels.

        Uses realised volatility, cumulative returns, and momentum to
        approximate the four HMM states.
        """
        log_returns = features[:, 0]   # column 0
        realised_vol = features[:, 1]  # column 1
        momentum = features[:, 7]      # column 7

        # --- volatility regime gate ---
        mean_vol = float(np.mean(realised_vol))
        self._vol_history.append(mean_vol)
        # Keep a bounded history for percentile estimation
        if len(self._vol_history) > 500:
            self._vol_history = self._vol_history[-500:]

        if len(self._vol_history) >= 20:
            vol_pct = float(
                np.percentile(self._vol_history, self.cfg.vol_high_pct)
            )
        else:
            # Not enough history -- use a multiple of current vol
            vol_pct = mean_vol * 1.5

        if mean_vol > vol_pct:
            return RegimeState.HIGH_VOL

        # --- trend detection ---
        cum_return = float(np.sum(log_returns))
        smoothed_mom = float(
            np.mean(momentum[-self.cfg.momentum_smoothing:])
        )

        if cum_return > self.cfg.trend_abs_threshold and smoothed_mom > 0:
            return RegimeState.TREND_UP
        if cum_return < -self.cfg.trend_abs_threshold and smoothed_mom < 0:
            return RegimeState.TREND_DOWN

        return RegimeState.SIDEWAYS

    def _select_mode(
        self, regime: RegimeState, features: np.ndarray
    ) -> HedgingMode:
        """Choose hedging mode based on regime.

        Mode1 (static spot + futures sell-only) is preferred in trending
        markets where one-sided exposure is desirable.
        Mode2 (dual active grid) is preferred in sideways / high-vol markets
        where two-sided market-making captures spread.
        """
        if regime in (RegimeState.TREND_UP, RegimeState.TREND_DOWN):
            return HedgingMode.MODE1
        return HedgingMode.MODE2

    def _select_posture(
        self, regime: RegimeState, features: np.ndarray
    ) -> RiskPosture:
        """Choose risk aggressiveness based on regime and feature signals.

        Conservative : high-vol or weak signal conviction
        Normal       : typical operating conditions
        Aggressive   : strong trend with favourable spread
        """
        if regime == RegimeState.HIGH_VOL:
            return RiskPosture.CONSERVATIVE

        spread = float(np.mean(features[:, 2]))    # column 2: bid-ask spread
        ofi = float(np.mean(features[:, 3]))        # column 3: order-flow imb.
        vol_zscore = float(np.mean(features[:, 11]))  # column 11: vol z-score

        # Confidence score: larger absolute OFI + tight spread + calm volume
        confidence = abs(ofi) - 0.3 * spread - 0.2 * max(vol_zscore, 0)

        if regime in (RegimeState.TREND_UP, RegimeState.TREND_DOWN):
            if confidence > 0.5:
                return RiskPosture.AGGRESSIVE
            if confidence > 0.0:
                return RiskPosture.NORMAL
            return RiskPosture.CONSERVATIVE

        # Sideways
        if confidence > 0.3:
            return RiskPosture.AGGRESSIVE
        if confidence > -0.2:
            return RiskPosture.NORMAL
        return RiskPosture.CONSERVATIVE

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear internal state between episodes."""
        self._vol_history.clear()
        self._return_buffer.clear()

    def __repr__(self) -> str:
        return (
            f"MacroAgent(window={self.cfg.window_bars}, "
            f"features={self.cfg.n_features}, "
            f"regimes=4, actions=6)"
        )
