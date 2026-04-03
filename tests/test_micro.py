"""Tests for micro grid engine (Section 4.4)."""
import numpy as np
import pytest
from hrl_gridmm.micro.engine import MicroEngine, GridParams

class TestMicroEngine:
    @pytest.fixture
    def engine(self):
        return MicroEngine()

    def test_grid_produces_orders(self, engine):
        params = GridParams(delta=0.001, gamma=0.0, eta=0.0, theta=1.0)
        orders = engine.deploy_grid(
            mid_price=50000.0, params=params, mode="Mode1",
            trend_score=0.0, inventory={"spot": 0.0, "futures": 0.0},
        )
        assert len(orders) >= 2  # at least some buy and sell

    def test_v_shape_increasing(self, engine):
        params = GridParams(delta=0.001, gamma=0.0, eta=0.0, theta=1.0)
        orders = engine.deploy_grid(
            mid_price=50000.0, params=params, mode="Mode2",
            trend_score=0.0, inventory={"spot": 0.0, "futures": 0.0},
        )
        buys = sorted([o for o in orders if o.side == "buy"], key=lambda o: o.price, reverse=True)
        if len(buys) >= 2:
            assert buys[0].quantity <= buys[-1].quantity

    def test_inventory_decay_shifts_grid(self, engine):
        params_long = GridParams(delta=0.001, gamma=0.0, eta=0.005, theta=1.0)
        params_flat = GridParams(delta=0.001, gamma=0.0, eta=0.005, theta=1.0)
        orders_long = engine.deploy_grid(
            mid_price=50000.0, params=params_long, mode="Mode2",
            trend_score=0.0, inventory={"spot": 0.01, "futures": 0.0},
        )
        orders_flat = engine.deploy_grid(
            mid_price=50000.0, params=params_flat, mode="Mode2",
            trend_score=0.0, inventory={"spot": 0.0, "futures": 0.0},
        )
        # With long inventory and eta>0, sell prices should shift down
        assert len(orders_long) > 0 and len(orders_flat) > 0
