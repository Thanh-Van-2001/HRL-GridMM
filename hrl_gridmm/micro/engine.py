"""MicroEngine -- Rule-based grid execution engine (Section 4.4).

Deploys symmetric buy/sell quote grids around a decayed mid-price, with
V-shape sizing, trend-skewed spreads, dual hedging modes, and circuit-
breaker logic.

Grid structure
--------------
  N = 5 buy levels at  M_tilde * (1 - delta_b(i))  for i = 1..N
  N = 5 sell levels at M_tilde * (1 + delta_a(i))  for i = 1..N

Trend-skewed quoting (Eq. 3)
-----------------------------
  delta_b(i) = delta * (1 - gamma * tau * i / N)
  delta_a(i) = delta * (1 + gamma * tau * i / N)

  where tau is the trend score in [-1, 1].  Positive tau (uptrend) tightens
  bids and widens asks, encouraging inventory accumulation on the trend side.

Inventory decay (Eq. 4)
------------------------
  M_tilde = M - eta * (delta_net / delta_max)

V-shape sizing
--------------
  q(i) = q_base * (1 + 0.4 * i)

  Outer levels are thicker to provide deeper liquidity and accelerate
  inventory mean-reversion.

Hedging modes
-------------
  Mode1 : Static spot + futures sell-only  (trending markets)
  Mode2 : Dual active grid on spot & futures  (sideways / high-vol)

Circuit breakers
----------------
  - Max drawdown hard stop
  - Max inventory breach -> cancel all, flatten
  - Spread sanity (reject if delta < min_spread or delta > max_spread)
  - Stale-order timeout
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

class Side(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(Enum):
    PENDING = "PENDING"
    ACTIVE = "ACTIVE"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"


class Venue(Enum):
    SPOT = "SPOT"
    FUTURES = "FUTURES"


@dataclass
class Order:
    """Represents a single limit order on the grid."""
    order_id: str
    side: Side
    price: float
    quantity: float
    level: int              # grid level (1-based)
    venue: Venue = Venue.SPOT
    status: OrderStatus = OrderStatus.ACTIVE
    timestamp: float = field(default_factory=time.time)
    fill_price: Optional[float] = None
    fill_timestamp: Optional[float] = None

    @property
    def is_live(self) -> bool:
        return self.status in (OrderStatus.PENDING, OrderStatus.ACTIVE)


@dataclass
class Fill:
    """Record of a completed fill."""
    order_id: str
    side: Side
    price: float
    quantity: float
    venue: Venue
    timestamp: float


@dataclass
class GridParams:
    """Parameters from the meso agent controlling the grid."""
    delta: float    # half-spread (e.g. 5e-4 = 0.05%)
    gamma: float    # trend-skew intensity [0, 1]
    eta: float      # inventory-decay coefficient
    theta: float    # order-size multiplier [0.5, 2.0]


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class MicroConfig:
    """Static micro-engine configuration."""
    # Grid structure
    n_levels: int = 5
    q_base: float = 1.0            # base order size (in contracts / coins)
    v_shape_slope: float = 0.4     # V-shape sizing: q(i) = q_base * (1 + slope * i)

    # Hedging
    futures_hedge_ratio: float = 1.0  # target hedge ratio (delta-neutral = 1.0)

    # Circuit breakers
    max_drawdown: float = 0.05     # 5% hard stop
    max_inventory_ratio: float = 0.95  # cancel-all if |delta_net/delta_max| > this
    min_spread: float = 1e-4       # 0.01% minimum half-spread
    max_spread: float = 5e-3       # 0.50% maximum half-spread
    stale_order_seconds: float = 30.0  # cancel orders older than this

    # Rebalancing
    rebalance_threshold: float = 0.10  # rebalance when hedge ratio deviates > 10%

    # ID generation
    id_prefix: str = "GRID"


# ---------------------------------------------------------------------------
# MicroEngine
# ---------------------------------------------------------------------------

class MicroEngine:
    """Rule-based grid execution engine (Section 4.4).

    Parameters
    ----------
    config : MicroConfig, optional
        Override default engine settings.

    Usage
    -----
    >>> engine = MicroEngine()
    >>> params = GridParams(delta=5e-4, gamma=0.5, eta=1e-4, theta=1.0)
    >>> orders = engine.deploy_grid(
    ...     mid_price=50000.0, params=params, mode="Mode1",
    ...     trend_score=0.3, inventory={"delta_net": 10, "delta_max": 200}
    ... )
    >>> fills = engine.check_stops(orders, {"SPOT": 49950.0, "FUTURES": 49960.0})
    """

    def __init__(self, config: Optional[MicroConfig] = None) -> None:
        self.cfg = config or MicroConfig()
        self._order_counter = 0
        self._active_orders: List[Order] = []
        self._fill_history: List[Fill] = []
        self._circuit_breaker_triggered = False
        self._peak_equity: float = 0.0
        self._current_equity: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def deploy_grid(
        self,
        mid_price: float,
        params: GridParams,
        mode: str,
        trend_score: float,
        inventory: Dict[str, float],
    ) -> List[Order]:
        """Build and deploy a full buy + sell quote grid.

        Parameters
        ----------
        mid_price : float
            Current mid-price of the instrument.
        params : GridParams
            Meso-agent output (delta, gamma, eta, theta).
        mode : str
            ``"Mode1"`` or ``"Mode2"`` (from macro agent).
        trend_score : float
            Directional signal in [-1, 1].  Positive = uptrend.
        inventory : dict
            Must contain ``"delta_net"`` (signed) and ``"delta_max"`` (abs limit).

        Returns
        -------
        orders : list[Order]
            Newly created grid orders (status = ACTIVE).

        Raises
        ------
        CircuitBreakerError
            If a circuit-breaker condition is met.
        """
        # --- Circuit-breaker checks ---
        self._check_circuit_breakers(params, inventory)

        delta_net = float(inventory.get("delta_net", 0.0))
        delta_max = float(inventory.get("delta_max", 1.0))

        # --- Inventory-decayed mid (Eq. 4) ---
        mid_tilde = self._inventory_decay(
            mid_price, params.eta, delta_net, delta_max
        )

        # --- Cancel stale orders ---
        self._cancel_stale_orders()

        # --- Build grid ---
        orders: List[Order] = []

        if mode == "Mode1":
            # Mode1: spot grid + futures sell-only hedge
            spot_orders = self._build_grid_orders(
                mid_tilde, params, trend_score, Venue.SPOT
            )
            orders.extend(spot_orders)

            # Futures: sell-only hedge orders (only ask side)
            fut_asks = self._build_one_sided_orders(
                mid_tilde, params, trend_score, Side.SELL, Venue.FUTURES
            )
            orders.extend(fut_asks)

        elif mode == "Mode2":
            # Mode2: dual active grid on both venues
            spot_orders = self._build_grid_orders(
                mid_tilde, params, trend_score, Venue.SPOT
            )
            fut_orders = self._build_grid_orders(
                mid_tilde, params, trend_score, Venue.FUTURES
            )
            orders.extend(spot_orders)
            orders.extend(fut_orders)

        else:
            raise ValueError(f"Unknown mode: {mode!r}. Expected 'Mode1' or 'Mode2'.")

        self._active_orders.extend(orders)
        return orders

    def check_stops(
        self,
        orders: List[Order],
        current_prices: Dict[str, float],
    ) -> List[Fill]:
        """Check which orders would be filled at current market prices.

        A buy order fills when ``current_price <= order.price``.
        A sell order fills when ``current_price >= order.price``.

        Parameters
        ----------
        orders : list[Order]
            Orders to check (typically from ``deploy_grid``).
        current_prices : dict
            Mapping of venue name to current price, e.g.
            ``{"SPOT": 50000.0, "FUTURES": 50010.0}``.

        Returns
        -------
        fills : list[Fill]
            List of fills that occurred.
        """
        fills: List[Fill] = []
        now = time.time()

        for order in orders:
            if not order.is_live:
                continue

            venue_key = order.venue.value
            price = current_prices.get(venue_key)
            if price is None:
                continue

            filled = False
            if order.side == Side.BUY and price <= order.price:
                filled = True
            elif order.side == Side.SELL and price >= order.price:
                filled = True

            if filled:
                order.status = OrderStatus.FILLED
                order.fill_price = price
                order.fill_timestamp = now

                fill = Fill(
                    order_id=order.order_id,
                    side=order.side,
                    price=price,
                    quantity=order.quantity,
                    venue=order.venue,
                    timestamp=now,
                )
                fills.append(fill)
                self._fill_history.append(fill)

        # Remove filled orders from active list
        self._active_orders = [o for o in self._active_orders if o.is_live]

        return fills

    def delta_rebalance(
        self,
        spot_pos: float,
        fut_pos: float,
        delta_max: float,
    ) -> List[Order]:
        """Generate rebalancing orders to restore delta neutrality.

        Parameters
        ----------
        spot_pos : float
            Current spot position (signed, positive = long).
        fut_pos : float
            Current futures position (signed, positive = long).
        delta_max : float
            Maximum allowed absolute delta.

        Returns
        -------
        rebalance_orders : list[Order]
            Orders to bring the portfolio closer to delta-neutral.
        """
        net_delta = spot_pos + fut_pos
        target_fut = -spot_pos * self.cfg.futures_hedge_ratio
        fut_deviation = fut_pos - target_fut

        orders: List[Order] = []

        # Check if deviation exceeds threshold
        if delta_max <= 0:
            return orders

        deviation_ratio = abs(fut_deviation) / delta_max
        if deviation_ratio < self.cfg.rebalance_threshold:
            return orders

        # Generate a single rebalancing order on futures
        rebal_qty = abs(fut_deviation)
        rebal_side = Side.SELL if fut_deviation > 0 else Side.BUY

        order = Order(
            order_id=self._next_id("REBAL"),
            side=rebal_side,
            price=0.0,  # market order (price=0 signals IOC/market)
            quantity=rebal_qty,
            level=0,
            venue=Venue.FUTURES,
            status=OrderStatus.PENDING,
        )
        orders.append(order)
        self._active_orders.append(order)

        return orders

    def cancel_all(self) -> int:
        """Cancel all active orders.  Returns count of cancelled orders."""
        count = 0
        for order in self._active_orders:
            if order.is_live:
                order.status = OrderStatus.CANCELLED
                count += 1
        self._active_orders.clear()
        return count

    def update_equity(self, equity: float) -> None:
        """Update equity tracking for drawdown circuit breaker.

        Call this every tick with the current portfolio equity.
        """
        self._current_equity = equity
        if equity > self._peak_equity:
            self._peak_equity = equity

    @property
    def current_drawdown(self) -> float:
        """Current drawdown as a fraction of peak equity."""
        if self._peak_equity <= 0:
            return 0.0
        return max(0.0, (self._peak_equity - self._current_equity) / self._peak_equity)

    @property
    def circuit_breaker_triggered(self) -> bool:
        return self._circuit_breaker_triggered

    # ------------------------------------------------------------------
    # Grid construction
    # ------------------------------------------------------------------

    def _build_grid_orders(
        self,
        mid_tilde: float,
        params: GridParams,
        trend_score: float,
        venue: Venue,
    ) -> List[Order]:
        """Build N buy + N sell orders with trend-skewed spreads and V-sizing."""
        orders: List[Order] = []
        N = self.cfg.n_levels

        for i in range(1, N + 1):
            # --- Trend-skewed half-spreads (Eq. 3) ---
            delta_b = params.delta * (1.0 - params.gamma * trend_score * i / N)
            delta_a = params.delta * (1.0 + params.gamma * trend_score * i / N)

            # Clamp to ensure non-negative spreads
            delta_b = max(delta_b, self.cfg.min_spread)
            delta_a = max(delta_a, self.cfg.min_spread)

            # --- V-shape sizing ---
            qty = self._v_shape_quantity(i, params.theta)

            # --- Buy order ---
            buy_price = mid_tilde * (1.0 - delta_b)
            orders.append(Order(
                order_id=self._next_id(f"B{i}"),
                side=Side.BUY,
                price=buy_price,
                quantity=qty,
                level=i,
                venue=venue,
            ))

            # --- Sell order ---
            sell_price = mid_tilde * (1.0 + delta_a)
            orders.append(Order(
                order_id=self._next_id(f"S{i}"),
                side=Side.SELL,
                price=sell_price,
                quantity=qty,
                level=i,
                venue=venue,
            ))

        return orders

    def _build_one_sided_orders(
        self,
        mid_tilde: float,
        params: GridParams,
        trend_score: float,
        side: Side,
        venue: Venue,
    ) -> List[Order]:
        """Build N orders on one side only (used for Mode1 futures hedge)."""
        orders: List[Order] = []
        N = self.cfg.n_levels

        for i in range(1, N + 1):
            if side == Side.SELL:
                delta_i = params.delta * (1.0 + params.gamma * trend_score * i / N)
                delta_i = max(delta_i, self.cfg.min_spread)
                price = mid_tilde * (1.0 + delta_i)
            else:
                delta_i = params.delta * (1.0 - params.gamma * trend_score * i / N)
                delta_i = max(delta_i, self.cfg.min_spread)
                price = mid_tilde * (1.0 - delta_i)

            qty = self._v_shape_quantity(i, params.theta)

            orders.append(Order(
                order_id=self._next_id(f"H{side.value[0]}{i}"),
                side=side,
                price=price,
                quantity=qty,
                level=i,
                venue=venue,
            ))

        return orders

    # ------------------------------------------------------------------
    # Inventory decay (Eq. 4)
    # ------------------------------------------------------------------

    @staticmethod
    def _inventory_decay(
        mid_price: float,
        eta: float,
        delta_net: float,
        delta_max: float,
    ) -> float:
        """Compute inventory-decayed mid-price.

        M_tilde = M - eta * (delta_net / delta_max)

        When long (delta_net > 0), M_tilde < M, pushing bids/asks lower to
        encourage selling.  Vice versa for short.
        """
        if abs(delta_max) < 1e-12:
            return mid_price
        return mid_price - eta * (delta_net / delta_max)

    # ------------------------------------------------------------------
    # V-shape sizing
    # ------------------------------------------------------------------

    def _v_shape_quantity(self, level: int, theta: float) -> float:
        """q(i) = q_base * theta * (1 + 0.4 * i)

        Parameters
        ----------
        level : int
            Grid level (1-based).
        theta : float
            Order-size multiplier from meso agent.
        """
        return self.cfg.q_base * theta * (1.0 + self.cfg.v_shape_slope * level)

    # ------------------------------------------------------------------
    # Circuit breakers
    # ------------------------------------------------------------------

    def _check_circuit_breakers(
        self,
        params: GridParams,
        inventory: Dict[str, float],
    ) -> None:
        """Raise CircuitBreakerError if any hard limit is breached."""
        # Spread sanity
        if params.delta < self.cfg.min_spread:
            raise CircuitBreakerError(
                f"Half-spread {params.delta:.6f} below minimum {self.cfg.min_spread:.6f}"
            )
        if params.delta > self.cfg.max_spread:
            raise CircuitBreakerError(
                f"Half-spread {params.delta:.6f} above maximum {self.cfg.max_spread:.6f}"
            )

        # Inventory breach
        delta_net = abs(float(inventory.get("delta_net", 0.0)))
        delta_max = float(inventory.get("delta_max", 1.0))
        if delta_max > 0 and (delta_net / delta_max) > self.cfg.max_inventory_ratio:
            self._circuit_breaker_triggered = True
            cancelled = self.cancel_all()
            raise CircuitBreakerError(
                f"Inventory ratio {delta_net/delta_max:.2%} exceeds "
                f"limit {self.cfg.max_inventory_ratio:.2%}. "
                f"Cancelled {cancelled} orders. Flatten required."
            )

        # Drawdown hard stop
        if self.current_drawdown > self.cfg.max_drawdown:
            self._circuit_breaker_triggered = True
            cancelled = self.cancel_all()
            raise CircuitBreakerError(
                f"Drawdown {self.current_drawdown:.2%} exceeds "
                f"hard limit {self.cfg.max_drawdown:.2%}. "
                f"Cancelled {cancelled} orders. Session halted."
            )

    def _cancel_stale_orders(self) -> int:
        """Cancel orders that have been live beyond the stale timeout."""
        now = time.time()
        count = 0
        for order in self._active_orders:
            if order.is_live:
                age = now - order.timestamp
                if age > self.cfg.stale_order_seconds:
                    order.status = OrderStatus.CANCELLED
                    count += 1

        self._active_orders = [o for o in self._active_orders if o.is_live]
        return count

    # ------------------------------------------------------------------
    # ID generation
    # ------------------------------------------------------------------

    def _next_id(self, tag: str = "") -> str:
        self._order_counter += 1
        return f"{self.cfg.id_prefix}-{tag}-{self._order_counter:08d}"

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    @property
    def active_order_count(self) -> int:
        return sum(1 for o in self._active_orders if o.is_live)

    @property
    def fill_count(self) -> int:
        return len(self._fill_history)

    def reset(self) -> None:
        """Clear all state between episodes."""
        self.cancel_all()
        self._fill_history.clear()
        self._order_counter = 0
        self._circuit_breaker_triggered = False
        self._peak_equity = 0.0
        self._current_equity = 0.0

    def __repr__(self) -> str:
        return (
            f"MicroEngine(levels={self.cfg.n_levels}, "
            f"q_base={self.cfg.q_base}, "
            f"active={self.active_order_count}, "
            f"fills={self.fill_count})"
        )


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class CircuitBreakerError(Exception):
    """Raised when a circuit-breaker condition is triggered.

    Callers should catch this, log the event, and either halt the session
    or wait for manual intervention before resuming.
    """
    pass
