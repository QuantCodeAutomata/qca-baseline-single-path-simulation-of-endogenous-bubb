"""
Experiment 1: Baseline single-path simulation of endogenous bubbles and crashes.

Reproduces the paper's baseline discrete-time simulation for a single synthetic
asset over T=5000 periods. Tests whether the model endogenously generates
recurrent bubble-like price run-ups and sudden crash-like collapses without
exogenous shocks.

Baseline parameters:
  T=5000, d=0.01, r=0.001, Lambda=-2, k=10, h=0.2, a=-1, b=0.02, c=1
  logP_0=0, logP_1=0, x_0=0, x_1=0, N_0=0, N_1=0, seed=42
"""

from __future__ import annotations

import os
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.params import SimParams
from src.simulator import simulate_path, validate_results, results_to_dataframe
from src.plotting import plot_figure1
from data.io import save_simulation


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "output"


def run_exp1(seed: int = 42) -> dict:
    """
    Run the baseline single-path simulation (Experiment 1).

    Parameters
    ----------
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        Dictionary with keys 'params', 'results', 'summary_stats'.
    """
    # --- Baseline parameters (paper Table 1 / Section 3) ---
    params = SimParams(
        T=5000,
        d=0.01,
        r=0.001,
        Lambda=-2.0,
        k=10.0,
        h=0.2,
        a=-1.0,
        b=0.02,
        c=1.0,
        logP_0=0.0,
        logP_1=0.0,
        x_0=0.0,
        x_1=0.0,
        N_0=0,
        N_1=0,
        seed=seed,
    )

    print(f"[Exp 1] Running baseline simulation: T={params.T}, seed={seed}")
    results = simulate_path(params)

    # --- Validation ---
    validate_results(results, params)
    print("[Exp 1] Validation passed: all state-variable constraints satisfied.")

    # --- Summary statistics ---
    logP = results["logP"]
    M = results["M"]
    DeltaN = results["DeltaN"]
    x = results["x"]

    total_trades = int(np.sum(DeltaN))
    trade_rate = total_trades / params.T
    max_logP = float(np.max(logP))
    min_logP = float(np.min(logP))
    final_logP = float(logP[-1])
    max_momentum = float(np.max(M))
    min_momentum = float(np.min(M))

    # Count bubble episodes: periods where M_t > b (crash threshold)
    above_threshold = (M[2:] > params.b).astype(int)
    # Count transitions from below to above threshold
    n_bubble_episodes = int(np.sum(np.diff(above_threshold) == 1))

    summary_stats = {
        "total_trades": total_trades,
        "trade_rate": round(trade_rate, 4),
        "max_logP": round(max_logP, 4),
        "min_logP": round(min_logP, 4),
        "final_logP": round(final_logP, 4),
        "max_momentum": round(max_momentum, 6),
        "min_momentum": round(min_momentum, 6),
        "n_bubble_episodes_above_b": n_bubble_episodes,
    }

    print("[Exp 1] Summary statistics:")
    for k_stat, v_stat in summary_stats.items():
        print(f"  {k_stat}: {v_stat}")

    # --- Save data ---
    save_simulation(results, params, str(DATA_DIR), scenario_name="exp1_baseline")
    print(f"[Exp 1] Time series saved to {DATA_DIR}/exp1_baseline_timeseries.csv")

    # --- Figure 1: Four-panel diagnostic ---
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = str(RESULTS_DIR / "exp1_figure1_baseline.png")
    fig = plot_figure1(
        results,
        b=params.b,
        title=(
            f"Exp 1 — Baseline Simulation (T={params.T}, d={params.d}, "
            f"r={params.r}, Λ={params.Lambda}, k={params.k}, "
            f"h={params.h}, a={params.a}, b={params.b}, c={params.c})"
        ),
        save_path=fig_path,
    )
    print(f"[Exp 1] Figure 1 saved to {fig_path}")

    # Save summary stats as JSON
    stats_path = str(RESULTS_DIR / "exp1_summary_stats.json")
    with open(stats_path, "w") as f:
        json.dump({"params": params.to_dict(), "summary": summary_stats}, f, indent=2)

    return {"params": params, "results": results, "summary_stats": summary_stats}


if __name__ == "__main__":
    run_exp1(seed=42)
