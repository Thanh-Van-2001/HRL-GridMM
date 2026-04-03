"""MesoAgent -- SAC with cross-venue encoder (Section 4.2).

Soft Actor-Critic agent that maps a 38-dimensional microstructure state to
four continuous grid parameters via a learned policy.

State space (38 dims)
---------------------
  [0:27]  Microstructure features
          - 0-4   : bid/ask prices & sizes (levels 1-5 aggregated)
          - 5-9   : trade flow features (buy/sell intensity, VWAP delta, ...)
          - 10-14 : volatility features (realised, implied, spread vol, ...)
          - 15-19 : order-book shape (depth imbalance, queue position, ...)
          - 20-24 : cross-venue features (basis, funding, correlation, ...)
          - 25-26 : latency & fill-rate estimates

  [27:34] Strategy state
          - 27 : current inventory (delta_net / delta_max)
          - 28 : unrealised PnL
          - 29 : realised PnL (session)
          - 30 : current drawdown
          - 31 : time since last fill (normalised)
          - 32 : open order count (normalised)
          - 33 : hedge ratio deviation

  [34:38] Auxiliary
          - 34 : regime label (from macro, one-hot encoded index / 3)
          - 35 : risk posture signal (0=Conservative, 0.5=Normal, 1=Aggressive)
          - 36 : session elapsed fraction
          - 37 : funding countdown fraction

Action space (4 dims, bounded via sigmoid)
------------------------------------------
  delta  : half-spread            [0.03%, 0.20%]   = [3e-4, 2e-3]
  gamma  : trend-skew intensity   [0, 1]
  eta    : inventory-decay coeff  [0, 3*delta]
  theta  : order-size multiplier  [0.5, 2.0]

Reward (Eq. 2)
--------------
  r = PnL
      - lambda1 * (delta_net / delta_max)^2
      - lambda2 * max(0, DD - tau_dd)^2
      - lambda3 * max(0, delta - sigma_10s)

Default penalty coefficients:
  lambda1 = 0.3   (inventory penalty)
  lambda2 = 1.0   (drawdown penalty)
  lambda3 = 0.1   (spread-vs-vol penalty)
  tau_dd  = 0.03  (drawdown threshold = 3%)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class MesoConfig:
    """SAC and reward hyper-parameters."""
    # State / action dims
    state_dim: int = 38
    action_dim: int = 4

    # Network architecture
    hidden_layers: Tuple[int, ...] = (256, 128, 64)
    activation: str = "relu"
    use_layer_norm: bool = True

    # SAC
    gamma: float = 0.99           # discount factor
    tau: float = 0.005            # soft target update
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    lr_alpha: float = 3e-4
    init_alpha: float = 0.2       # initial entropy coefficient
    auto_alpha: bool = True       # automatic entropy tuning
    target_entropy: Optional[float] = None  # defaults to -action_dim
    batch_size: int = 256
    replay_capacity: int = 1_000_000

    # Action bounds
    delta_min: float = 3e-4       # 0.03%
    delta_max: float = 2e-3       # 0.20%
    gamma_min: float = 0.0
    gamma_max: float = 1.0
    eta_multiplier: float = 3.0   # eta_max = eta_multiplier * delta
    theta_min: float = 0.5
    theta_max: float = 2.0

    # Reward penalties (Eq. 2)
    lambda1: float = 0.3          # inventory
    lambda2: float = 1.0          # drawdown
    lambda3: float = 0.1          # spread-vs-vol
    tau_dd: float = 0.03          # drawdown threshold (3%)

    # Exploration
    noise_scale: float = 0.1      # Gaussian exploration noise (inference only)
    deterministic_eval: bool = True


# ---------------------------------------------------------------------------
# Simple replay buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """Fixed-capacity ring-buffer for SAC transitions."""

    def __init__(self, capacity: int, state_dim: int, action_dim: int) -> None:
        self.capacity = capacity
        self._ptr = 0
        self._size = 0
        self._states = np.zeros((capacity, state_dim), dtype=np.float32)
        self._actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self._rewards = np.zeros(capacity, dtype=np.float32)
        self._next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self._dones = np.zeros(capacity, dtype=np.float32)

    def push(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self._states[self._ptr] = state
        self._actions[self._ptr] = action
        self._rewards[self._ptr] = reward
        self._next_states[self._ptr] = next_state
        self._dones[self._ptr] = float(done)
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> Dict[str, np.ndarray]:
        idxs = np.random.randint(0, self._size, size=batch_size)
        return {
            "states": self._states[idxs],
            "actions": self._actions[idxs],
            "rewards": self._rewards[idxs],
            "next_states": self._next_states[idxs],
            "dones": self._dones[idxs],
        }

    def __len__(self) -> int:
        return self._size


# ---------------------------------------------------------------------------
# Lightweight numpy-only MLP (no PyTorch dependency)
# ---------------------------------------------------------------------------

def _he_init(fan_in: int, fan_out: int, rng: np.random.Generator) -> np.ndarray:
    """He (Kaiming) normal initialisation."""
    std = math.sqrt(2.0 / fan_in)
    return rng.normal(0.0, std, size=(fan_in, fan_out)).astype(np.float32)


def _layer_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Per-sample layer normalisation."""
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


class _NumpyMLP:
    """Minimal feed-forward network implemented in pure numpy.

    Used for action selection during inference / simulation when no training
    framework is available.  Training loops should replace this with a proper
    PyTorch module.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Tuple[int, ...],
        output_dim: int,
        use_layer_norm: bool = True,
        seed: int = 42,
    ) -> None:
        self.use_layer_norm = use_layer_norm
        rng = np.random.default_rng(seed)

        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []

        dims = [input_dim] + list(hidden_dims)
        for i in range(len(dims) - 1):
            self.weights.append(_he_init(dims[i], dims[i + 1], rng))
            self.biases.append(np.zeros(dims[i + 1], dtype=np.float32))

        # Output layer (no activation)
        self.weights.append(_he_init(dims[-1], output_dim, rng))
        self.biases.append(np.zeros(output_dim, dtype=np.float32))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass with ReLU activations and optional LayerNorm."""
        h = np.asarray(x, dtype=np.float32)
        if h.ndim == 1:
            h = h[np.newaxis, :]

        # Hidden layers: LayerNorm -> ReLU
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            h = h @ w + b
            if self.use_layer_norm:
                h = _layer_norm(h)
            h = np.maximum(h, 0.0)  # ReLU

        # Output (linear)
        h = h @ self.weights[-1] + self.biases[-1]
        return h


# ---------------------------------------------------------------------------
# MesoAgent
# ---------------------------------------------------------------------------

class MesoAgent:
    """SAC agent for continuous grid-parameter selection (Section 4.2).

    Parameters
    ----------
    config : MesoConfig, optional
        Override default hyper-parameters.
    seed : int
        Random seed for weight initialisation and exploration noise.

    Usage
    -----
    >>> agent = MesoAgent()
    >>> state = np.random.randn(38)
    >>> action = agent.select_action(state)  # [delta, gamma, eta, theta]
    >>> reward = agent.compute_reward(pnl=0.001, delta_net=50, delta_max=200,
    ...                               drawdown=0.01, spread=5e-4, sigma_10s=8e-4)
    """

    def __init__(
        self,
        config: Optional[MesoConfig] = None,
        seed: int = 42,
    ) -> None:
        self.cfg = config or MesoConfig()
        self._rng = np.random.default_rng(seed)

        # Target entropy for auto-alpha
        if self.cfg.target_entropy is None:
            self.cfg.target_entropy = -float(self.cfg.action_dim)

        # Log-alpha (entropy coefficient)
        self._log_alpha = math.log(self.cfg.init_alpha)

        # Policy network (actor) -- outputs *pre-sigmoid* means
        self._actor = _NumpyMLP(
            input_dim=self.cfg.state_dim,
            hidden_dims=self.cfg.hidden_layers,
            output_dim=self.cfg.action_dim,
            use_layer_norm=self.cfg.use_layer_norm,
            seed=seed,
        )

        # Twin Q-networks (critics)
        critic_input = self.cfg.state_dim + self.cfg.action_dim
        self._critic1 = _NumpyMLP(
            input_dim=critic_input,
            hidden_dims=self.cfg.hidden_layers,
            output_dim=1,
            use_layer_norm=self.cfg.use_layer_norm,
            seed=seed + 1,
        )
        self._critic2 = _NumpyMLP(
            input_dim=critic_input,
            hidden_dims=self.cfg.hidden_layers,
            output_dim=1,
            use_layer_norm=self.cfg.use_layer_norm,
            seed=seed + 2,
        )

        # Replay buffer
        self._buffer = ReplayBuffer(
            capacity=self.cfg.replay_capacity,
            state_dim=self.cfg.state_dim,
            action_dim=self.cfg.action_dim,
        )

        # Training step counter
        self._step = 0
        self._training = False

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def alpha(self) -> float:
        """Current entropy coefficient."""
        return math.exp(self._log_alpha)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def select_action(
        self,
        state_38: np.ndarray,
        deterministic: bool = False,
    ) -> np.ndarray:
        """Select bounded continuous action from policy.

        Parameters
        ----------
        state_38 : np.ndarray, shape (38,)
            Current microstructure + strategy + auxiliary state.
        deterministic : bool
            If True, return the mean action (no exploration noise).

        Returns
        -------
        action : np.ndarray, shape (4,)
            [delta, gamma, eta, theta] with per-dimension bounds applied.
        """
        state = np.asarray(state_38, dtype=np.float32).ravel()
        if state.shape[0] != self.cfg.state_dim:
            raise ValueError(
                f"Expected state dim {self.cfg.state_dim}, got {state.shape[0]}"
            )

        # Forward pass through actor -> pre-sigmoid logits
        logits = self._actor.forward(state).ravel()  # shape (4,)

        if not deterministic and not (
            self.cfg.deterministic_eval and not self._training
        ):
            noise = self._rng.normal(0.0, self.cfg.noise_scale, size=logits.shape)
            logits = logits + noise.astype(np.float32)

        # Sigmoid squash to [0, 1]
        unit = _sigmoid(logits)

        # Rescale to bounded action space
        action = self._rescale_action(unit)
        return action

    def compute_reward(
        self,
        pnl: float,
        delta_net: float,
        delta_max: float,
        drawdown: float,
        spread: float,
        sigma_10s: float,
    ) -> float:
        """Compute shaped reward per Eq. 2.

        Parameters
        ----------
        pnl : float
            Realised + unrealised PnL increment for this step.
        delta_net : float
            Current net delta exposure (absolute).
        delta_max : float
            Maximum allowed delta (position limit).
        drawdown : float
            Current drawdown as a fraction (e.g. 0.05 = 5%).
        spread : float
            Current half-spread (delta parameter from last action).
        sigma_10s : float
            10-second realised volatility of the mid-price.

        Returns
        -------
        reward : float
        """
        cfg = self.cfg

        # Inventory penalty
        inv_ratio = delta_net / max(delta_max, 1e-12)
        inv_penalty = cfg.lambda1 * (inv_ratio ** 2)

        # Drawdown penalty (only kicks in beyond tau_dd)
        dd_excess = max(0.0, drawdown - cfg.tau_dd)
        dd_penalty = cfg.lambda2 * (dd_excess ** 2)

        # Spread-vs-volatility penalty
        spread_excess = max(0.0, spread - sigma_10s)
        spread_penalty = cfg.lambda3 * spread_excess

        reward = pnl - inv_penalty - dd_penalty - spread_penalty
        return float(reward)

    def store_transition(
        self,
        state: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store a SARS' transition in the replay buffer."""
        self._buffer.push(state, action, reward, next_state, done)

    def train_step(self) -> Optional[Dict[str, float]]:
        """Execute one SAC training step (placeholder for PyTorch impl).

        Returns None when buffer has insufficient samples.  When a proper
        training loop is wired up, returns a dict of loss metrics.

        In this numpy-only implementation the method is a no-op that
        increments the step counter, allowing downstream code to call it
        without modification.
        """
        if len(self._buffer) < self.cfg.batch_size:
            return None

        # Placeholder: in a PyTorch implementation this would:
        # 1. Sample a mini-batch from self._buffer
        # 2. Compute target Q using twin critics + target networks
        # 3. Update critics via MSE loss
        # 4. Update actor via reparameterised policy gradient
        # 5. Update alpha via dual-gradient descent (auto_alpha)
        # 6. Soft-update target networks
        self._step += 1

        return {
            "step": float(self._step),
            "alpha": self.alpha,
            "buffer_size": float(len(self._buffer)),
        }

    def set_training(self, mode: bool = True) -> None:
        """Toggle training / eval mode (affects exploration noise)."""
        self._training = mode

    def reset(self) -> None:
        """Clear replay buffer and reset step counter."""
        self._buffer = ReplayBuffer(
            capacity=self.cfg.replay_capacity,
            state_dim=self.cfg.state_dim,
            action_dim=self.cfg.action_dim,
        )
        self._step = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _rescale_action(self, unit: np.ndarray) -> np.ndarray:
        """Map [0,1]^4 to bounded action space.

        unit[0] -> delta in [delta_min, delta_max]
        unit[1] -> gamma in [gamma_min, gamma_max]
        unit[2] -> eta   in [0, eta_multiplier * delta]
        unit[3] -> theta in [theta_min, theta_max]
        """
        cfg = self.cfg
        delta = cfg.delta_min + unit[0] * (cfg.delta_max - cfg.delta_min)
        gamma = cfg.gamma_min + unit[1] * (cfg.gamma_max - cfg.gamma_min)
        eta = unit[2] * cfg.eta_multiplier * delta
        theta = cfg.theta_min + unit[3] * (cfg.theta_max - cfg.theta_min)
        return np.array([delta, gamma, eta, theta], dtype=np.float32)

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"MesoAgent(state={self.cfg.state_dim}, action={self.cfg.action_dim}, "
            f"hidden={self.cfg.hidden_layers}, auto_alpha={self.cfg.auto_alpha})"
        )


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    x = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-x))
