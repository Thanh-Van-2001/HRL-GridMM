"""PerformanceMetrics -- Strategy evaluation toolkit (Section 6.2).

Computes the four key metrics reported in the paper:

    1. **Total Return** -- cumulative percentage return
    2. **Annualised Sharpe Ratio** -- risk-adjusted return (252 trading days)
    3. **Maximum Drawdown (MaxDD)** -- worst peak-to-trough decline
    4. **Delta Violation Rate (DVR)** -- fraction of time |delta_net| > delta_max

Additional helper functions are provided for modular use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TRADING_DAYS_PER_YEAR = 365  # crypto markets trade 24/7/365
SECONDS_PER_DAY = 86_400


# ---------------------------------------------------------------------------
# Standalone functions
# ---------------------------------------------------------------------------

def compute_sharpe(
    returns: Union[np.ndarray, Sequence[float]],
    annualisation_factor: Optional[float] = None,
    risk_free_rate: float = 0.0,
) -> float:
    """Compute the annualised Sharpe ratio.

    Parameters
    ----------
    returns : array-like
        Per-period simple returns (e.g., per-second, per-minute, daily).
    annualisation_factor : float, optional
        Scaling factor to annualise.  If ``None``, assumes per-second returns
        and uses ``sqrt(365 * 86400)``.
    risk_free_rate : float
        Per-period risk-free rate (default 0).

    Returns
    -------
    sharpe : float
        Annualised Sharpe ratio.  Returns 0.0 if insufficient data or
        zero standard deviation.
    """
    returns = np.asarray(returns, dtype=np.float64)
    if len(returns) < 2:
        return 0.0

    excess = returns - risk_free_rate
    mean_excess = float(np.mean(excess))
    std_excess = float(np.std(excess, ddof=1))

    if std_excess < 1e-15:
        return 0.0

    if annualisation_factor is None:
        annualisation_factor = math.sqrt(TRADING_DAYS_PER_YEAR * SECONDS_PER_DAY)

    return mean_excess / std_excess * annualisation_factor


def compute_mdd(
    nav_series: Union[np.ndarray, Sequence[float]],
) -> float:
    """Compute maximum drawdown from a NAV (equity) curve.

    Parameters
    ----------
    nav_series : array-like
        Time series of portfolio values (NAV).

    Returns
    -------
    max_drawdown : float
        Maximum peak-to-trough decline as a positive fraction in [0, 1].
        A value of 0.05 means a 5 % drawdown.  Returns 0.0 for constant
        or rising curves.
    """
    nav = np.asarray(nav_series, dtype=np.float64)
    if len(nav) < 2:
        return 0.0

    running_max = np.maximum.accumulate(nav)
    drawdowns = (running_max - nav) / (running_max + 1e-15)
    return float(np.max(drawdowns))


def compute_dvr(
    delta_history: Union[np.ndarray, Sequence[float]],
    delta_max: float,
) -> float:
    """Compute the Delta Violation Rate (DVR).

    DVR = fraction of time steps where |delta_net| > delta_max.

    Parameters
    ----------
    delta_history : array-like
        Time series of net delta exposure.
    delta_max : float
        Maximum allowed absolute delta.

    Returns
    -------
    dvr : float
        Violation rate in [0, 1].  Lower is better.  Returns 0.0 for
        empty history.
    """
    deltas = np.asarray(delta_history, dtype=np.float64)
    if len(deltas) == 0:
        return 0.0

    violations = np.abs(deltas) > delta_max
    return float(np.mean(violations))


# ---------------------------------------------------------------------------
# PerformanceMetrics dataclass
# ---------------------------------------------------------------------------

@dataclass
class PerformanceMetrics:
    """Aggregated strategy performance summary.

    Attributes
    ----------
    total_return : float
        Cumulative return as a fraction (0.05 = 5 %).
    annualised_sharpe : float
        Annualised Sharpe ratio.
    max_drawdown : float
        Maximum drawdown as a positive fraction.
    dvr : float
        Delta Violation Rate in [0, 1].
    n_steps : int
        Number of time steps in the evaluation window.
    """

    total_return: float
    annualised_sharpe: float
    max_drawdown: float
    dvr: float
    n_steps: int = 0

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_returns(
        cls,
        returns: Union[np.ndarray, Sequence[float]],
        delta_history: Union[np.ndarray, Sequence[float]],
        delta_max: float,
        initial_nav: float = 10_000.0,
        annualisation_factor: Optional[float] = None,
    ) -> "PerformanceMetrics":
        """Construct metrics from a return series and delta history.

        Parameters
        ----------
        returns : array-like
            Per-period simple returns.
        delta_history : array-like
            Net delta at each step.
        delta_max : float
            Maximum allowed |delta_net|.
        initial_nav : float
            Starting portfolio value (for NAV reconstruction).
        annualisation_factor : float, optional
            Passed to ``compute_sharpe()``.

        Returns
        -------
        metrics : PerformanceMetrics
        """
        returns_arr = np.asarray(returns, dtype=np.float64)
        n_steps = len(returns_arr)

        # --- Total return ---
        if n_steps == 0:
            return cls(
                total_return=0.0,
                annualised_sharpe=0.0,
                max_drawdown=0.0,
                dvr=0.0,
                n_steps=0,
            )

        cumulative = np.cumprod(1.0 + returns_arr)
        total_return = float(cumulative[-1] - 1.0)

        # --- NAV curve for drawdown ---
        nav = initial_nav * np.concatenate([[1.0], cumulative])

        # --- Metrics ---
        sharpe = compute_sharpe(returns_arr, annualisation_factor)
        mdd = compute_mdd(nav)
        dvr = compute_dvr(delta_history, delta_max)

        return cls(
            total_return=total_return,
            annualised_sharpe=sharpe,
            max_drawdown=mdd,
            dvr=dvr,
            n_steps=n_steps,
        )

    # ------------------------------------------------------------------
    # Factory from NAV series
    # ------------------------------------------------------------------

    @classmethod
    def from_nav(
        cls,
        nav_series: Union[np.ndarray, Sequence[float]],
        delta_history: Union[np.ndarray, Sequence[float]],
        delta_max: float,
        annualisation_factor: Optional[float] = None,
    ) -> "PerformanceMetrics":
        """Construct metrics directly from a NAV time series.

        Parameters
        ----------
        nav_series : array-like
            Portfolio NAV at each step.
        delta_history : array-like
            Net delta at each step.
        delta_max : float
            Maximum allowed |delta_net|.
        annualisation_factor : float, optional
            Passed to ``compute_sharpe()``.

        Returns
        -------
        metrics : PerformanceMetrics
        """
        nav = np.asarray(nav_series, dtype=np.float64)
        if len(nav) < 2:
            return cls(
                total_return=0.0,
                annualised_sharpe=0.0,
                max_drawdown=0.0,
                dvr=0.0,
                n_steps=0,
            )

        returns = np.diff(nav) / (nav[:-1] + 1e-15)
        total_return = float((nav[-1] / nav[0]) - 1.0)
        sharpe = compute_sharpe(returns, annualisation_factor)
        mdd = compute_mdd(nav)
        dvr = compute_dvr(delta_history, delta_max)

        return cls(
            total_return=total_return,
            annualised_sharpe=sharpe,
            max_drawdown=mdd,
            dvr=dvr,
            n_steps=len(returns),
        )

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Return a formatted summary string."""
        return (
            f"{'Total Return':.<25s} {self.total_return:>+8.2%}\n"
            f"{'Ann. Sharpe':.<25s} {self.annualised_sharpe:>8.3f}\n"
            f"{'Max Drawdown':.<25s} {self.max_drawdown:>8.2%}\n"
            f"{'Delta Violation Rate':.<25s} {self.dvr:>8.2%}\n"
            f"{'Steps':.<25s} {self.n_steps:>8d}"
        )

    def to_dict(self) -> dict:
        """Serialise to a plain dictionary."""
        return {
            "total_return": self.total_return,
            "annualised_sharpe": self.annualised_sharpe,
            "max_drawdown": self.max_drawdown,
            "dvr": self.dvr,
            "n_steps": self.n_steps,
        }

    def __repr__(self) -> str:
        return (
            f"PerformanceMetrics("
            f"ret={self.total_return:+.2%}, "
            f"sharpe={self.annualised_sharpe:.3f}, "
            f"mdd={self.max_drawdown:.2%}, "
            f"dvr={self.dvr:.2%})"
        )
