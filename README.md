# HRL-GridMM

**Hierarchical Reinforcement Learning for Adaptive Delta-Neutral Grid Market Making in Cryptocurrency Spot-Futures Markets**

## Overview

HRL-GridMM decomposes market making across three timescales:
- **Macro Agent** (1-min): Transformer regime classifier, 6 actions = {Mode1,Mode2} x {Cons,Norm,Aggr}
- **Meso Agent** (10-sec): SAC continuous grid parameter optimization [delta, gamma, eta, theta]
- **Micro Engine** (tick): Rule-based grid with V-shape sizing, trend-skew, inventory decay

Plus a **TCN Adverse Selection Predictor** (82.3% AUC) feeding p_toxic into the meso state.

## Key Results

| Method | ASR (avg 4 pairs) | MDD | DVR |
|--------|-------------------|-----|-----|
| Fixed-Grid | 2.89 | 8.4% | 3.8% |
| SAC-Flat | 2.96 | 8.2% | 5.8% |
| Grid-Oracle | 3.22 | 5.3% | 2.9% |
| **HRL-GridMM** | **3.38** | **5.4%** | **1.8%** |

+17% Sharpe over Fixed-Grid, 14-32% over RL baselines, 3.6x faster training.

## Installation

```bash
pip install -e ".[dev]"
```

## Experiments

```bash
python experiments/run_main.py        # Table 3
python experiments/run_ablation.py    # Table 4
```

## Tests

```bash
pytest tests/ -v
```

## License

MIT
