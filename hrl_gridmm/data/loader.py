"""DataLoader -- Synthetic crypto market data generator (Section 6.1).

Generates realistic OHLCV + LOB data for four crypto pairs:

    BTC/USDT, ETH/USDT, SOL/USDT, DOGE/USDT

The synthetic process uses geometric Brownian motion with stochastic
volatility (Heston-like) and microstructure noise to produce data that
exhibits typical crypto properties: fat tails, volatility clustering,
mean-reverting spreads, and correlated order-book imbalances.

Time-period splits follow the paper:
    Train : Nov 1 -- Dec 15  (45 days)
    Val   : Dec 16 -- Dec 31 (16 days)
    Test  : Jan 1 -- Jan 31  (31 days)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Pair configs
# ---------------------------------------------------------------------------

_PAIR_PARAMS: Dict[str, Dict[str, float]] = {
    "BTC/USDT": {
        "initial_price": 42_000.0,
        "annual_vol": 0.65,
        "mean_spread_bps": 1.0,
        "tick_size": 0.01,
        "lot_size": 0.001,
        "depth_base": 5.0,
    },
    "ETH/USDT": {
        "initial_price": 2_200.0,
        "annual_vol": 0.75,
        "mean_spread_bps": 1.5,
        "tick_size": 0.01,
        "lot_size": 0.01,
        "depth_base": 20.0,
    },
    "SOL/USDT": {
        "initial_price": 95.0,
        "annual_vol": 1.10,
        "mean_spread_bps": 3.0,
        "tick_size": 0.001,
        "lot_size": 0.1,
        "depth_base": 200.0,
    },
    "DOGE/USDT": {
        "initial_price": 0.085,
        "annual_vol": 1.20,
        "mean_spread_bps": 5.0,
        "tick_size": 0.00001,
        "lot_size": 100.0,
        "depth_base": 500_000.0,
    },
}

# Seconds per day
_SECS_PER_DAY = 86_400

# Split boundaries (day offsets from start of generation window)
# Generation starts Nov 1; train=Nov1-Dec15 (45d), val=Dec16-Dec31 (16d), test=Jan1-Jan31 (31d)
_TRAIN_DAYS = 45
_VAL_DAYS = 16
_TEST_DAYS = 31
_TOTAL_DAYS = _TRAIN_DAYS + _VAL_DAYS + _TEST_DAYS  # 92


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class DataConfig:
    """DataLoader configuration."""
    pairs: Tuple[str, ...] = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT")
    resolution_sec: int = 1       # 1-second candles
    n_days: int = 30              # days to generate per call (overridden by split)
    seed: int = 42
    vol_of_vol: float = 0.3      # stochastic vol parameter
    vol_mean_revert: float = 5.0  # mean-reversion speed for vol
    spread_mean_revert: float = 10.0
    microstructure_noise: float = 0.3
    funding_rate_mean: float = 0.0001  # 0.01 % per 8 hours


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------

class DataLoader:
    """Synthetic crypto market data generator.

    Parameters
    ----------
    config : DataConfig, optional
        Override default generation parameters.

    Usage
    -----
    >>> loader = DataLoader()
    >>> df = loader.generate_synthetic("BTC/USDT", n_days=7)
    >>> df.shape[1]  # columns
    16
    >>> train, val, test = loader.get_splits("BTC/USDT")
    """

    def __init__(self, config: Optional[DataConfig] = None) -> None:
        self.cfg = config or DataConfig()
        self._cache: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate_synthetic(
        self,
        pair: str,
        n_days: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> "pd.DataFrame":
        """Generate synthetic OHLCV + LOB data for a single pair.

        Parameters
        ----------
        pair : str
            Trading pair, e.g. ``"BTC/USDT"``.
        n_days : int, optional
            Number of days (default from config).
        seed : int, optional
            RNG seed (default from config).

        Returns
        -------
        df : pd.DataFrame
            Columns:
              timestamp, open, high, low, close, volume,
              mid_price, spread, bid_vol_l1, ask_vol_l1,
              bid_vol_l2l3, ask_vol_l2l3, lob_imbalance,
              trade_intensity, funding_rate, volatility
        """
        if pd is None:
            raise ImportError("pandas is required for DataLoader")

        if pair not in _PAIR_PARAMS:
            raise ValueError(
                f"Unknown pair '{pair}'. Available: {list(_PAIR_PARAMS.keys())}"
            )

        n_days = n_days or self.cfg.n_days
        seed = seed if seed is not None else self.cfg.seed
        params = _PAIR_PARAMS[pair]

        # Deterministic seed from pair + seed
        pair_hash = int(hashlib.md5(pair.encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed + pair_hash)

        n_steps = n_days * _SECS_PER_DAY
        dt = 1.0 / _SECS_PER_DAY  # fraction of a day

        # --- Stochastic volatility (CIR-like process) ---
        annual_vol = params["annual_vol"]
        daily_vol = annual_vol / np.sqrt(365.0)
        vol = np.empty(n_steps, dtype=np.float64)
        vol[0] = daily_vol

        for i in range(1, n_steps):
            dv = (
                self.cfg.vol_mean_revert * (daily_vol - vol[i - 1]) * dt
                + self.cfg.vol_of_vol * np.sqrt(max(vol[i - 1], 1e-10)) * np.sqrt(dt) * rng.standard_normal()
            )
            vol[i] = max(vol[i - 1] + dv, 1e-10)

        # --- Price process (GBM with stochastic vol) ---
        price = np.empty(n_steps, dtype=np.float64)
        price[0] = params["initial_price"]

        noise = rng.standard_normal(n_steps)
        for i in range(1, n_steps):
            ret = vol[i] * np.sqrt(dt) * noise[i]
            price[i] = price[i - 1] * np.exp(ret)

        # --- OHLCV from 1-sec ticks ---
        # Intra-second noise for high/low
        hl_noise = rng.uniform(0.0001, 0.001, size=n_steps)
        high = price * (1.0 + hl_noise)
        low = price * (1.0 - hl_noise)
        open_price = np.roll(price, 1)
        open_price[0] = price[0]
        close_price = price.copy()

        # Volume: base volume modulated by volatility
        base_volume = params["lot_size"] * 100.0
        volume = base_volume * (1.0 + 2.0 * vol / daily_vol) * rng.exponential(1.0, n_steps)

        # --- Spread (mean-reverting) ---
        mean_spread = params["mean_spread_bps"] * 1e-4 * price
        spread = np.empty(n_steps, dtype=np.float64)
        spread[0] = float(mean_spread[0])

        for i in range(1, n_steps):
            ds = (
                self.cfg.spread_mean_revert * (mean_spread[i] - spread[i - 1]) * dt
                + 0.1 * mean_spread[i] * np.sqrt(dt) * rng.standard_normal()
            )
            spread[i] = max(spread[i - 1] + ds, params["tick_size"])

        mid_price = price.copy()

        # --- LOB features ---
        depth_base = params["depth_base"]

        # L1 bid/ask volume
        bid_vol_l1 = depth_base * (1.0 + self.cfg.microstructure_noise * rng.standard_normal(n_steps))
        ask_vol_l1 = depth_base * (1.0 + self.cfg.microstructure_noise * rng.standard_normal(n_steps))
        bid_vol_l1 = np.clip(bid_vol_l1, depth_base * 0.1, None)
        ask_vol_l1 = np.clip(ask_vol_l1, depth_base * 0.1, None)

        # L2-L3 aggregated bid/ask volume (roughly 2-3x L1)
        bid_vol_l2l3 = 2.5 * depth_base * (1.0 + self.cfg.microstructure_noise * rng.standard_normal(n_steps))
        ask_vol_l2l3 = 2.5 * depth_base * (1.0 + self.cfg.microstructure_noise * rng.standard_normal(n_steps))
        bid_vol_l2l3 = np.clip(bid_vol_l2l3, depth_base * 0.2, None)
        ask_vol_l2l3 = np.clip(ask_vol_l2l3, depth_base * 0.2, None)

        # LOB imbalance
        total_depth = bid_vol_l1 + ask_vol_l1 + 1e-12
        lob_imbalance = (bid_vol_l1 - ask_vol_l1) / total_depth

        # Trade intensity (Poisson-like, correlated with vol)
        trade_intensity = 5.0 * vol / daily_vol * rng.exponential(1.0, n_steps)

        # Funding rate (every 8 hours, small random walk around mean)
        funding_rate = np.full(n_steps, self.cfg.funding_rate_mean)
        funding_interval = 8 * 3600
        for start in range(0, n_steps, funding_interval):
            end = min(start + funding_interval, n_steps)
            rate = self.cfg.funding_rate_mean + 0.0001 * rng.standard_normal()
            funding_rate[start:end] = rate

        # Realised volatility (rolling 60-sec)
        log_returns = np.diff(np.log(price + 1e-12), prepend=np.log(price[0] + 1e-12))
        volatility = np.empty(n_steps, dtype=np.float64)
        for i in range(n_steps):
            start_idx = max(0, i - 59)
            window = log_returns[start_idx:i + 1]
            volatility[i] = float(np.std(window)) if len(window) > 1 else 0.0

        # --- Assemble DataFrame ---
        timestamps = np.arange(n_steps, dtype=np.int64)

        df = pd.DataFrame({
            "timestamp": timestamps,
            "open": open_price,
            "high": high,
            "low": low,
            "close": close_price,
            "volume": volume,
            "mid_price": mid_price,
            "spread": spread,
            "bid_vol_l1": bid_vol_l1,
            "ask_vol_l1": ask_vol_l1,
            "bid_vol_l2l3": bid_vol_l2l3,
            "ask_vol_l2l3": ask_vol_l2l3,
            "lob_imbalance": lob_imbalance,
            "trade_intensity": trade_intensity,
            "funding_rate": funding_rate,
            "volatility": volatility,
        })

        return df

    def get_splits(
        self,
        pair: str,
        seed: Optional[int] = None,
    ) -> Tuple["pd.DataFrame", "pd.DataFrame", "pd.DataFrame"]:
        """Generate the full 92-day dataset and split into train/val/test.

        Splits follow Section 6.1:
            Train : Nov 1 -- Dec 15   (45 days)
            Val   : Dec 16 -- Dec 31  (16 days)
            Test  : Jan 1 -- Jan 31   (31 days)

        Parameters
        ----------
        pair : str
            Trading pair.
        seed : int, optional
            RNG seed.

        Returns
        -------
        train, val, test : pd.DataFrame
            Each with the same column schema as ``generate_synthetic()``.
        """
        cache_key = f"{pair}_{seed or self.cfg.seed}"
        if cache_key in self._cache:
            full_df = self._cache[cache_key]
        else:
            full_df = self.generate_synthetic(
                pair, n_days=_TOTAL_DAYS, seed=seed
            )
            self._cache[cache_key] = full_df

        train_end = _TRAIN_DAYS * _SECS_PER_DAY
        val_end = (_TRAIN_DAYS + _VAL_DAYS) * _SECS_PER_DAY

        train = full_df.iloc[:train_end].reset_index(drop=True)
        val = full_df.iloc[train_end:val_end].reset_index(drop=True)
        test = full_df.iloc[val_end:].reset_index(drop=True)

        return train, val, test

    def get_all_pairs(
        self,
        split: str = "train",
        seed: Optional[int] = None,
    ) -> Dict[str, "pd.DataFrame"]:
        """Generate data for all configured pairs and return the named split.

        Parameters
        ----------
        split : str
            One of ``"train"``, ``"val"``, ``"test"``.
        seed : int, optional

        Returns
        -------
        data : dict[str, pd.DataFrame]
            Mapping from pair name to DataFrame.
        """
        split_map = {"train": 0, "val": 1, "test": 2}
        if split not in split_map:
            raise ValueError(f"split must be one of {list(split_map.keys())}")

        idx = split_map[split]
        result: Dict[str, "pd.DataFrame"] = {}
        for pair in self.cfg.pairs:
            splits = self.get_splits(pair, seed)
            result[pair] = splits[idx]
        return result

    def to_sim_array(
        self,
        df: "pd.DataFrame",
    ) -> np.ndarray:
        """Convert a DataFrame to the (T, 5) array expected by MarketMakingSimulator.

        Columns: mid_price, high, low, spread, funding_rate.

        Parameters
        ----------
        df : pd.DataFrame
            Output of ``generate_synthetic()`` or a split.

        Returns
        -------
        arr : np.ndarray, shape (T, 5)
        """
        return np.column_stack([
            df["mid_price"].values,
            df["high"].values,
            df["low"].values,
            df["spread"].values,
            df["funding_rate"].values,
        ]).astype(np.float64)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def available_pairs() -> List[str]:
        """Return the list of supported trading pairs."""
        return list(_PAIR_PARAMS.keys())

    def clear_cache(self) -> None:
        """Release cached datasets."""
        self._cache.clear()

    def __repr__(self) -> str:
        return (
            f"DataLoader(pairs={list(self.cfg.pairs)}, "
            f"resolution={self.cfg.resolution_sec}s, "
            f"seed={self.cfg.seed})"
        )
