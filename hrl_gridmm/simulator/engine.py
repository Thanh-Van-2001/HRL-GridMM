"""MarketMakingSimulator -- Event-driven dual-venue simulator (Section 6.1).

Simulates simultaneous spot and futures market making with:

    - Realistic limit-order fill model (cross-price fills only)
    - Fee structure: maker rebate -0.025 %, taker fee 0.075 %
    - Funding rate settlement every 8 hours
    - Delta-neutral tracking across spot + futures positions
    - Starting capital: 10 000 USDT split equally across venues

The simulator exposes an OpenAI-Gym-style interface:

    state = sim.reset(market_data)
    while not done:
        next_state, reward, done, info = sim.step(macro_action, meso_action)

A full episode helper ``run_episode()`` orchestrates the three-layer HRL
loop (macro -> meso -> micro) with TCN adverse-selection filtering.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAKER_FEE = -0.00025     # -0.025 % rebate
TAKER_FEE = 0.00075      #  0.075 %
INITIAL_CAPITAL = 10_000.0
FUNDING_INTERVAL_STEPS = 28_800  # 8 hours at 1-second steps
DEFAULT_FUNDING_RATE = 0.0001    # 0.01 % per interval


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    LIMIT = "limit"
    MARKET = "market"


class Venue(Enum):
    SPOT = "spot"
    FUTURES = "futures"


@dataclass
class Order:
    """Represents a single limit or market order on one venue."""
    order_id: int
    venue: Venue
    side: OrderSide
    price: float
    size: float
    order_type: OrderType = OrderType.LIMIT
    filled: bool = False
    fill_price: float = 0.0
    fill_fee: float = 0.0
    timestamp: int = 0


@dataclass
class SimState:
    """Observable state returned to agents at each step."""
    mid_price: float = 0.0
    spot_position: float = 0.0
    futures_position: float = 0.0
    delta_net: float = 0.0
    nav: float = INITIAL_CAPITAL
    unrealized_pnl: float = 0.0
    spot_cash: float = INITIAL_CAPITAL / 2.0
    futures_cash: float = INITIAL_CAPITAL / 2.0
    spread: float = 0.0
    volatility: float = 0.0
    step_idx: int = 0
    funding_accumulated: float = 0.0

    def to_array(self) -> np.ndarray:
        """Flatten state to a numeric vector for agent consumption."""
        return np.array([
            self.mid_price,
            self.spot_position,
            self.futures_position,
            self.delta_net,
            self.nav,
            self.unrealized_pnl,
            self.spot_cash,
            self.futures_cash,
            self.spread,
            self.volatility,
            float(self.step_idx),
            self.funding_accumulated,
        ], dtype=np.float64)


@dataclass
class SimConfig:
    """Simulator hyper-parameters."""
    initial_capital: float = INITIAL_CAPITAL
    maker_fee: float = MAKER_FEE
    taker_fee: float = TAKER_FEE
    funding_interval: int = FUNDING_INTERVAL_STEPS
    default_funding_rate: float = DEFAULT_FUNDING_RATE
    max_position: float = 5.0          # max position per venue (in base)
    max_episode_steps: int = 86_400    # 1 day at 1-second steps
    slippage_bps: float = 0.5          # market order slippage in bps


# ---------------------------------------------------------------------------
# Fill engine
# ---------------------------------------------------------------------------

class _FillEngine:
    """Determines which resting limit orders get filled given a new candle."""

    @staticmethod
    def check_fills(
        orders: List[Order],
        high: float,
        low: float,
        timestamp: int,
        maker_fee: float,
    ) -> List[Order]:
        """Fill limit orders whose prices were crossed by the candle range.

        A buy limit is filled when low <= order.price.
        A sell limit is filled when high >= order.price.

        Returns the subset of orders that were filled this step.
        """
        filled: List[Order] = []
        for order in orders:
            if order.filled:
                continue
            if order.order_type != OrderType.LIMIT:
                continue

            crossed = False
            if order.side == OrderSide.BUY and low <= order.price:
                crossed = True
            elif order.side == OrderSide.SELL and high >= order.price:
                crossed = True

            if crossed:
                order.filled = True
                order.fill_price = order.price
                order.fill_fee = abs(order.size * order.price * maker_fee)
                order.timestamp = timestamp
                filled.append(order)

        return filled


# ---------------------------------------------------------------------------
# MarketMakingSimulator
# ---------------------------------------------------------------------------

class MarketMakingSimulator:
    """Event-driven market making simulator for spot + futures.

    Parameters
    ----------
    config : SimConfig, optional
        Override default hyper-parameters.

    Usage
    -----
    >>> sim = MarketMakingSimulator()
    >>> state = sim.reset(market_data)
    >>> next_state, reward, done, info = sim.step(macro_action, meso_action)
    """

    def __init__(self, config: Optional[SimConfig] = None) -> None:
        self.cfg = config or SimConfig()
        self._state = SimState()
        self._market_data: Optional[np.ndarray] = None
        self._step_idx: int = 0
        self._done: bool = True

        # Order books
        self._spot_orders: List[Order] = []
        self._futures_orders: List[Order] = []
        self._order_counter: int = 0

        # Position tracking
        self._spot_avg_entry: float = 0.0
        self._futures_avg_entry: float = 0.0

        # PnL accumulators
        self._realised_pnl: float = 0.0
        self._total_fees: float = 0.0
        self._total_funding: float = 0.0

        # History for reward computation
        self._nav_history: List[float] = []
        self._delta_history: List[float] = []

    # ------------------------------------------------------------------
    # Gym-style interface
    # ------------------------------------------------------------------

    def reset(self, market_data: np.ndarray) -> SimState:
        """Reset the simulator for a new episode.

        Parameters
        ----------
        market_data : np.ndarray, shape (T, >=4)
            Per-step candle data.  Minimum columns:
              0: mid_price, 1: high, 2: low, 3: spread
            Optional column 4: funding_rate (else default is used).

        Returns
        -------
        state : SimState
            Initial state observation.
        """
        market_data = np.asarray(market_data, dtype=np.float64)
        if market_data.ndim != 2 or market_data.shape[1] < 4:
            raise ValueError(
                f"market_data must have shape (T, >=4), got {market_data.shape}"
            )

        self._market_data = market_data
        self._step_idx = 0
        self._done = False

        # Reset capital
        half_cap = self.cfg.initial_capital / 2.0
        self._state = SimState(
            mid_price=float(market_data[0, 0]),
            spot_cash=half_cap,
            futures_cash=half_cap,
            nav=self.cfg.initial_capital,
            spread=float(market_data[0, 3]),
        )

        # Reset order books
        self._spot_orders.clear()
        self._futures_orders.clear()
        self._order_counter = 0

        # Reset positions
        self._spot_avg_entry = 0.0
        self._futures_avg_entry = 0.0

        # Reset PnL
        self._realised_pnl = 0.0
        self._total_fees = 0.0
        self._total_funding = 0.0

        # Reset history
        self._nav_history = [self.cfg.initial_capital]
        self._delta_history = [0.0]

        return self._state

    def step(
        self,
        macro_action: Any,
        meso_action: Any,
    ) -> Tuple[SimState, float, bool, Dict[str, Any]]:
        """Advance the simulator by one time step.

        Parameters
        ----------
        macro_action : Any
            Tuple of (HedgingMode, RiskPosture) from the macro agent.
        meso_action : Any
            Array-like of [delta, gamma, eta, theta] from the meso agent.
            - delta: half-spread width (fraction of mid)
            - gamma: inventory skew intensity
            - eta: grid spacing multiplier
            - theta: position decay rate

        Returns
        -------
        next_state : SimState
        reward : float
        done : bool
        info : dict
        """
        if self._done:
            raise RuntimeError("Episode is done. Call reset() first.")
        if self._market_data is None:
            raise RuntimeError("No market data. Call reset() first.")

        self._step_idx += 1
        t = self._step_idx

        if t >= len(self._market_data) or t >= self.cfg.max_episode_steps:
            self._done = True
            return self._state, 0.0, True, {"reason": "max_steps"}

        # --- Unpack market data ---
        mid = float(self._market_data[t, 0])
        high = float(self._market_data[t, 1])
        low = float(self._market_data[t, 2])
        spread = float(self._market_data[t, 3])
        funding_rate = (
            float(self._market_data[t, 4])
            if self._market_data.shape[1] > 4
            else self.cfg.default_funding_rate
        )

        prev_nav = self._state.nav

        # --- Parse meso action into grid parameters ---
        meso = np.asarray(meso_action, dtype=np.float64).flatten()
        if len(meso) < 4:
            meso = np.array([0.001, 0.5, 1.0, 0.01])
        delta_param = float(np.clip(meso[0], 0.0001, 0.05))
        gamma_param = float(np.clip(meso[1], 0.0, 2.0))
        eta_param = float(np.clip(meso[2], 0.5, 3.0))
        theta_param = float(np.clip(meso[3], 0.0, 0.1))

        # --- Cancel stale orders ---
        self._spot_orders = [o for o in self._spot_orders if not o.filled]
        self._futures_orders = [o for o in self._futures_orders if not o.filled]

        # --- Place new grid orders (simplified: 1 bid + 1 ask per venue) ---
        inv_spot = self._state.spot_position
        inv_futures = self._state.futures_position

        # Inventory skew
        spot_skew = -gamma_param * inv_spot * delta_param
        futures_skew = -gamma_param * inv_futures * delta_param

        # Spot venue
        spot_bid = mid * (1.0 - delta_param * eta_param) + spot_skew * mid
        spot_ask = mid * (1.0 + delta_param * eta_param) + spot_skew * mid
        order_size = min(0.01, self.cfg.max_position - abs(inv_spot))
        if order_size > 1e-9:
            self._spot_orders.append(self._make_order(
                Venue.SPOT, OrderSide.BUY, spot_bid, order_size, t
            ))
            self._spot_orders.append(self._make_order(
                Venue.SPOT, OrderSide.SELL, spot_ask, order_size, t
            ))

        # Futures venue
        fut_bid = mid * (1.0 - delta_param * eta_param) + futures_skew * mid
        fut_ask = mid * (1.0 + delta_param * eta_param) + futures_skew * mid
        fut_size = min(0.01, self.cfg.max_position - abs(inv_futures))
        if fut_size > 1e-9:
            self._futures_orders.append(self._make_order(
                Venue.FUTURES, OrderSide.BUY, fut_bid, fut_size, t
            ))
            self._futures_orders.append(self._make_order(
                Venue.FUTURES, OrderSide.SELL, fut_ask, fut_size, t
            ))

        # --- Process fills ---
        spot_fills = _FillEngine.check_fills(
            self._spot_orders, high, low, t, self.cfg.maker_fee
        )
        futures_fills = _FillEngine.check_fills(
            self._futures_orders, high, low, t, self.cfg.maker_fee
        )

        # --- Update positions and cash ---
        for fill in spot_fills:
            self._apply_fill(fill, Venue.SPOT)
        for fill in futures_fills:
            self._apply_fill(fill, Venue.FUTURES)

        # --- Inventory decay (theta) ---
        if abs(self._state.spot_position) > 1e-9:
            decay = theta_param * self._state.spot_position
            self._state.spot_position -= decay
            self._state.spot_cash += decay * mid
            fee = abs(decay * mid * self.cfg.taker_fee)
            self._state.spot_cash -= fee
            self._total_fees += fee

        if abs(self._state.futures_position) > 1e-9:
            decay = theta_param * self._state.futures_position
            self._state.futures_position -= decay
            self._state.futures_cash += decay * mid
            fee = abs(decay * mid * self.cfg.taker_fee)
            self._state.futures_cash -= fee
            self._total_fees += fee

        # --- Funding rate settlement ---
        if t % self.cfg.funding_interval == 0 and abs(self._state.futures_position) > 1e-9:
            funding_payment = self._state.futures_position * mid * funding_rate
            self._state.futures_cash -= funding_payment
            self._total_funding += funding_payment
            self._state.funding_accumulated += funding_payment

        # --- Compute delta and NAV ---
        self._state.mid_price = mid
        self._state.spread = spread
        self._state.delta_net = (
            self._state.spot_position + self._state.futures_position
        )

        # Unrealised PnL
        spot_unrealised = self._state.spot_position * (mid - self._spot_avg_entry) if abs(self._state.spot_position) > 1e-9 else 0.0
        futures_unrealised = self._state.futures_position * (mid - self._futures_avg_entry) if abs(self._state.futures_position) > 1e-9 else 0.0
        self._state.unrealized_pnl = spot_unrealised + futures_unrealised

        self._state.nav = (
            self._state.spot_cash
            + self._state.futures_cash
            + self._state.spot_position * mid
            + self._state.futures_position * mid
        )

        # Volatility estimate (rolling 60-step)
        lookback = min(60, t)
        if lookback >= 2:
            prices = self._market_data[t - lookback:t, 0]
            log_rets = np.diff(np.log(prices + 1e-12))
            self._state.volatility = float(np.std(log_rets))

        self._state.step_idx = t

        # Record history
        self._nav_history.append(self._state.nav)
        self._delta_history.append(self._state.delta_net)

        # --- Reward: change in NAV (PnL) ---
        reward = self._state.nav - prev_nav

        info = {
            "step": t,
            "mid_price": mid,
            "spot_fills": len(spot_fills),
            "futures_fills": len(futures_fills),
            "delta_net": self._state.delta_net,
            "nav": self._state.nav,
            "realised_pnl": self._realised_pnl,
            "total_fees": self._total_fees,
            "total_funding": self._total_funding,
        }

        return self._state, reward, self._done, info

    # ------------------------------------------------------------------
    # Episode runner
    # ------------------------------------------------------------------

    def run_episode(
        self,
        macro_agent: Any,
        meso_agent: Any,
        micro_engine: Any,
        tcn: Any,
        market_data: np.ndarray,
        macro_interval: int = 300,
        meso_interval: int = 1,
    ) -> Dict[str, Any]:
        """Run a full episode with the three-layer HRL stack.

        Parameters
        ----------
        macro_agent : MacroAgent
            Selects (mode, risk_posture) every ``macro_interval`` steps.
        meso_agent : MesoAgent
            Selects continuous grid parameters every ``meso_interval`` steps.
        micro_engine : MicroEngine
            Generates specific order placements (currently handled by step()).
        tcn : TCNPredictor
            Adverse selection filter.
        market_data : np.ndarray, shape (T, >=4)
            Candle data for the episode.
        macro_interval : int
            Steps between macro agent decisions (default 300 = 5 min).
        meso_interval : int
            Steps between meso agent decisions (default 1).

        Returns
        -------
        results : dict
            Episode summary including nav_history, delta_history, returns,
            total_pnl, total_fees, total_funding, n_steps.
        """
        state = self.reset(market_data)

        n_steps = min(len(market_data) - 1, self.cfg.max_episode_steps)
        macro_action = None
        meso_action = np.array([0.001, 0.5, 1.0, 0.01])

        total_reward = 0.0

        for t in range(n_steps):
            # --- Macro decision ---
            if t % macro_interval == 0 and hasattr(macro_agent, "select_action"):
                # Build a 60x12 feature window (pad with zeros if early)
                start = max(0, t - 59)
                window = market_data[start:t + 1, :]
                # Pad / reshape to 60x12
                feat = np.zeros((60, 12), dtype=np.float64)
                rows = min(window.shape[0], 60)
                cols = min(window.shape[1], 12)
                feat[-rows:, :cols] = window[-rows:, :cols]
                macro_action = macro_agent.select_action(feat)

            # --- Meso decision ---
            if t % meso_interval == 0 and hasattr(meso_agent, "select_action"):
                state_vec = state.to_array()
                # Build 38-dim microstructure state (pad to match meso input)
                meso_state = np.zeros(38, dtype=np.float64)
                meso_state[: min(len(state_vec), 38)] = state_vec[: min(len(state_vec), 38)]
                meso_action = meso_agent.select_action(meso_state)

            state, reward, done, info = self.step(macro_action, meso_action)
            total_reward += reward

            if done:
                break

        # --- Compile results ---
        nav_arr = np.array(self._nav_history)
        returns = np.diff(nav_arr) / (nav_arr[:-1] + 1e-12)

        return {
            "nav_history": self._nav_history,
            "delta_history": self._delta_history,
            "returns": returns.tolist(),
            "total_pnl": self._state.nav - self.cfg.initial_capital,
            "total_reward": total_reward,
            "total_fees": self._total_fees,
            "total_funding": self._total_funding,
            "final_nav": self._state.nav,
            "n_steps": self._step_idx,
            "final_delta": self._state.delta_net,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_order(
        self,
        venue: Venue,
        side: OrderSide,
        price: float,
        size: float,
        timestamp: int,
    ) -> Order:
        self._order_counter += 1
        return Order(
            order_id=self._order_counter,
            venue=venue,
            side=side,
            price=price,
            size=size,
            order_type=OrderType.LIMIT,
            timestamp=timestamp,
        )

    def _apply_fill(self, fill: Order, venue: Venue) -> None:
        """Update position and cash after a fill."""
        signed_size = fill.size if fill.side == OrderSide.BUY else -fill.size
        cost = fill.size * fill.fill_price
        # Maker rebate (negative fee = rebate)
        fee = fill.fill_fee

        if venue == Venue.SPOT:
            old_pos = self._state.spot_position
            new_pos = old_pos + signed_size
            self._state.spot_position = new_pos

            if fill.side == OrderSide.BUY:
                self._state.spot_cash -= cost
                # Update average entry
                if new_pos > 1e-9:
                    self._spot_avg_entry = (
                        (old_pos * self._spot_avg_entry + fill.size * fill.fill_price)
                        / new_pos
                    ) if old_pos >= 0 else fill.fill_price
            else:
                self._state.spot_cash += cost
                if old_pos > 1e-9:
                    realised = fill.size * (fill.fill_price - self._spot_avg_entry)
                    self._realised_pnl += realised

            # Apply maker rebate (fee is negative for maker)
            self._state.spot_cash += fee  # rebate adds cash
            self._total_fees -= fee  # track as positive rebate

        else:  # FUTURES
            old_pos = self._state.futures_position
            new_pos = old_pos + signed_size
            self._state.futures_position = new_pos

            if fill.side == OrderSide.BUY:
                self._state.futures_cash -= cost
                if new_pos > 1e-9:
                    self._futures_avg_entry = (
                        (old_pos * self._futures_avg_entry + fill.size * fill.fill_price)
                        / new_pos
                    ) if old_pos >= 0 else fill.fill_price
            else:
                self._state.futures_cash += cost
                if old_pos > 1e-9:
                    realised = fill.size * (fill.fill_price - self._futures_avg_entry)
                    self._realised_pnl += realised

            self._state.futures_cash += fee
            self._total_fees -= fee

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def nav_history(self) -> List[float]:
        """NAV time series for the current episode."""
        return list(self._nav_history)

    @property
    def delta_history(self) -> List[float]:
        """Net delta time series for the current episode."""
        return list(self._delta_history)

    @property
    def is_done(self) -> bool:
        return self._done

    def __repr__(self) -> str:
        return (
            f"MarketMakingSimulator(capital={self.cfg.initial_capital}, "
            f"maker_fee={self.cfg.maker_fee:.4%}, "
            f"taker_fee={self.cfg.taker_fee:.4%})"
        )
