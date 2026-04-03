"""Tests for performance metrics."""
import numpy as np
import pytest
from hrl_gridmm.utils.metrics import PerformanceMetrics, compute_sharpe, compute_mdd, compute_dvr

class TestMetrics:
    def test_sharpe_positive_returns(self):
        returns = np.random.default_rng(42).normal(0.001, 0.01, 500)
        sr = compute_sharpe(returns, annualisation_factor=365)
        assert sr > 0

    def test_mdd(self):
        nav = np.cumprod(1 + np.random.default_rng(42).normal(0, 0.01, 500))
        mdd = compute_mdd(nav)
        assert np.isfinite(mdd)
        assert abs(mdd) < 1.0

    def test_dvr_all_within_limits(self):
        delta_history = np.random.default_rng(42).uniform(-0.01, 0.01, 500)
        dvr = compute_dvr(delta_history, delta_max=0.02)
        assert dvr == 0.0

    def test_dvr_some_violations(self):
        delta_history = np.array([0.01, 0.03, 0.01, -0.03, 0.005])
        dvr = compute_dvr(delta_history, delta_max=0.02)
        assert dvr > 0

    def test_performance_metrics_from_returns(self):
        returns = np.random.default_rng(42).normal(0.001, 0.01, 365)
        delta_h = np.random.default_rng(42).uniform(-0.01, 0.01, 365)
        pm = PerformanceMetrics.from_returns(returns, delta_h, delta_max=0.02)
        d = pm.to_dict()
        assert isinstance(d, dict)
