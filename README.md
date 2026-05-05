# Endogenous Bubble-Crash Simulation

A discrete-time synthetic asset model that endogenously generates recurrent
bubble-like price run-ups and crash-like collapses without exogenous shocks.

## Model Overview

The model generates price dynamics through the interaction of three mechanisms:

1. **Exponentially-weighted momentum** `M_t`:
   ```
   M_t = Σ exp(-r*(t-s)) * ret_s   [s=1..t-1]
   ```
   Implemented via efficient O(T) recursion: `M_t = exp(-r)*M_{t-1} + exp(-r)*ret_{t-1}`

2. **Momentum-driven trading intensity** `λ_t`:
   ```
   λ_t = Λ + k*M_t
   p_trade_t = Φ(λ_t)
   ΔN_t ~ Bernoulli(p_trade_t)
   ```

3. **Cubic directional-pressure rule** governing `x_t`:
   ```
   x_t = x_{t-1} + h*(M_t - a)*(M_t - b)*(M_t - c)
   p_up_t = Φ(x_t)
   Z_t ~ Bernoulli(p_up_t)
   ```

4. **Log-price update** (only when a trade occurs):
   ```
   logP_t = logP_{t-1} + d*(2*Z_t - 1)*ΔN_t
   ```

### Baseline Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| T | 5000 | Simulation horizon |
| d | 0.01 | Tick size |
| r | 0.001 | Momentum memory-decay rate |
| Λ | -2.0 | Baseline latent trading activity |
| k | 10.0 | Momentum sensitivity of trading intensity |
| h | 0.2 | Cubic directional-pressure scaling |
| a | -1.0 | First root of cubic polynomial |
| b | 0.02 | Crash-threshold root |
| c | 1.0 | Third root of cubic polynomial |

## Repository Structure

```
repo/
├── data/
│   ├── io.py              # Save/load simulation results
│   └── output/            # Generated CSV and JSON files
├── src/
│   ├── params.py          # SimParams dataclass
│   ├── simulator.py       # Core simulation engine
│   └── plotting.py        # Visualization utilities
├── exp/
│   ├── exp_1.py           # Baseline single-path simulation
│   ├── exp_2.py           # Sensitivity: crash threshold b
│   ├── exp_3.py           # Sensitivity: memory decay r
│   ├── exp_4.py           # Sensitivity: baseline trading Λ
│   └── run_all.py         # Master runner
├── tests/
│   └── test_simulator.py  # Pytest test suite
├── results/
│   ├── RESULTS.md         # Experiment findings
│   └── *.png              # Generated figures
└── README.md
```

## Experiments

| ID | Title | Key Finding |
|----|-------|-------------|
| exp_1 | Baseline simulation | Endogenous bubble-crash cycles confirmed |
| exp_2 | Sensitivity to b | Higher b → larger bubbles before collapse |
| exp_3 | Sensitivity to r | Goldilocks effect: intermediate r yields strongest bubbles |
| exp_4 | Sensitivity to Λ | Higher Λ → more frequent bubble-crash episodes |

## Usage

### Run all experiments
```bash
python exp/run_all.py
```

### Run individual experiments
```bash
python exp/exp_1.py
python exp/exp_2.py
python exp/exp_3.py
python exp/exp_4.py
```

### Run tests
```bash
pytest tests/ -v
```

## Requirements

- Python 3.9+
- numpy >= 1.26
- scipy >= 1.14
- matplotlib
- pandas

## Environment Variable

No external data is required. This is a pure simulation experiment.

## Implementation Notes

- **Momentum recursion**: O(T) recursive form, algebraically equivalent to full-sum
- **Bernoulli draws**: `rng.random() < p` using NumPy Generator API
- **Phi**: `scipy.stats.norm.cdf` (standard normal CDF)
- **Z_t drawn every period** even when ΔN_t=0 (per paper convention)
- **CRN design** used in sensitivity experiments (documented explicitly)
- **float64 precision** throughout
