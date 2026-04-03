"""Tests for macro and meso agents (Sections 4.1-4.2)."""
import numpy as np
import pytest
from hrl_gridmm.macro.agent import MacroAgent
from hrl_gridmm.meso.agent import MesoAgent

class TestMacroAgent:
    def test_select_action_returns_tuple(self):
        agent = MacroAgent()
        features = np.random.default_rng(42).normal(0, 1, (60, 12))
        result = agent.select_action(features)
        assert isinstance(result, tuple)
        assert len(result) == 2  # (mode, risk_posture)

    def test_reward_is_finite(self):
        agent = MacroAgent()
        returns = np.random.default_rng(42).normal(0.001, 0.01, 30)
        r = agent.compute_reward(returns)
        assert np.isfinite(r)

class TestMesoAgent:
    def test_action_shape_is_4(self):
        agent = MesoAgent()
        state = np.random.default_rng(42).normal(0, 1, 38)
        action = agent.select_action(state)
        assert len(action) == 4

    def test_action_in_bounds(self):
        agent = MesoAgent()
        state = np.random.default_rng(42).normal(0, 1, 38)
        action = agent.select_action(state)
        assert 0.0003 <= action[0] <= 0.002   # delta
        assert 0.0 <= action[1] <= 1.0        # gamma
        assert 0.5 <= action[3] <= 2.0        # theta

    def test_reward_eq2(self):
        agent = MesoAgent()
        r = agent.compute_reward(
            pnl=0.005, delta_net=0.0, delta_max=0.02,
            drawdown=0.0, spread=0.001, sigma_10s=0.002,
        )
        assert np.isfinite(r)
        assert r > 0  # positive PnL, zero inventory
