"""Tests for TCN adverse selection predictor (Section 4.3)."""
import numpy as np
import pytest
from hrl_gridmm.tcn.predictor import TCNPredictor

class TestTCNPredictor:
    def test_predict_returns_probability(self):
        tcn = TCNPredictor()
        features = np.random.default_rng(42).normal(0, 1, (300, 8))
        p = tcn.predict(features)
        assert 0.0 <= p <= 1.0

    def test_high_imbalance_is_toxic(self):
        """Strong order flow imbalance should predict toxicity."""
        tcn = TCNPredictor()
        # Simulate extreme sell-side imbalance
        features = np.zeros((300, 8))
        features[:, 2] = -1.0  # all trades are sells
        features[:, 3] = -0.8  # bid side depleted
        features[:, 5] = 0.01  # wide spread
        p = tcn.predict(features)
        assert p > 0.3  # should be elevated

    def test_batch_predict(self):
        tcn = TCNPredictor()
        batch = np.random.default_rng(42).normal(0, 1, (10, 300, 8))
        probs = tcn.predict_batch(batch)
        assert len(probs) == 10
        assert all(0 <= p <= 1 for p in probs)
