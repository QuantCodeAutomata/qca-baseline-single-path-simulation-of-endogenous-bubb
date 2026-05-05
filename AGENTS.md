# AGENTS.md — Repository Knowledge Base

## Project Overview
Discrete-time synthetic asset model for endogenous bubble-crash simulation.
No empirical data required — pure simulation experiment.

## Repository Structure
- `src/params.py`: `SimParams` dataclass with all model parameters
- `src/simulator.py`: Core `simulate_path()` function (custom, no library equivalent)
- `src/plotting.py`: `plot_figure1()` and `plot_figure2_*()` visualization utilities
- `data/io.py`: `save_simulation()` / `load_simulation()` for CSV + JSON output
- `exp/exp_1.py` through `exp/exp_4.py`: Individual experiment scripts
- `exp/run_all.py`: Master runner that executes all experiments and writes RESULTS.md
- `tests/test_simulator.py`: 47 pytest tests covering all model constraints

## Key Implementation Details
- **Momentum recursion**: O(T) recursive form `M_t = exp(-r)*M_{t-1} + exp(-r)*ret_{t-1}`
  (algebraically equivalent to full-sum; documented in simulator.py)
- **Bernoulli draws**: `rng.random() < p` using `np.random.default_rng(seed)`
- **Phi**: `scipy.stats.norm.cdf` (standard normal CDF)
- **Z_t drawn every period** even when DeltaN_t=0 (paper convention)
- **Stochastic updates start at t=2**; t=0,1 are deterministic initial conditions
- **CRN design** used in sensitivity experiments (same seed reset per scenario)
- **float64 precision** throughout

## Baseline Parameters
T=5000, d=0.01, r=0.001, Lambda=-2.0, k=10.0, h=0.2, a=-1.0, b=0.02, c=1.0, seed=42

## Libraries Used
- NumPy: array operations, `default_rng` for seeded random generation
- SciPy: `scipy.stats.norm.cdf` for standard normal CDF
- Matplotlib: multi-panel and overlay plots (Agg backend for headless)
- Pandas: DataFrame output and CSV I/O

## Running
```bash
python exp/run_all.py          # all experiments
pytest tests/ -v               # all tests (47 tests, ~10s)
```

## Experiment Results Summary (seed=42)
- Exp 1: 230 trades, 23 bubble episodes, max logP=0.30
- Exp 2: b=0.0001→max_logP=0.08; b=0.01→0.13; b=0.02→0.30 (higher b = larger bubbles)
- Exp 3: r=0.0005→max_logP=0.41; r=0.001→0.30; r=0.005→0.55 (non-monotone Goldilocks)
- Exp 4: Λ=-1.5→27 episodes; Λ=-2.0→23; Λ=-2.5→5 (higher Λ = more frequent cycles)
