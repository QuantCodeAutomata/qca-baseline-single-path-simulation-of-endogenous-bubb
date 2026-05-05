"""
Experiment 4: One-parameter sensitivity analysis for baseline trading activity Lambda.

Varies the baseline latent trading-activity parameter Lambda in {-1.5, -2.0, -2.5}
while holding all other parameters fixed at baseline values. Tests the paper's
claim that higher Lambda (less negative) increases the frequency of bubble-crash
episodes, while lower Lambda (more negative) creates a colder market with sparser
trading and longer intervals between episodes.

Fixed parameters: T=5000, d=0.01, r=0.001, k=10, h=0.2, a=-1, b=0.02, c=1
Varied parameter: Lambda in {-1.5, -2.0, -2.5}

Common random numbers (CRN) are used across scenarios for ceteris paribus
visual comparison. The same seed is reset before each run. This design choice
is not specified in the paper but is documented here explicitly.
"""

from __future__ import annotations

import os
import sys
import json
from pathlib import Path
from typing import Dict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.params import SimParams
from src.simulator import simulate_path, validate_results
from src.plotting import plot_figure2_overlay, plot_figure2_subpanels
from data.io import save_simulation


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "output"

# Varied parameter values
LAMBDA_VALUES = [-1.5, -2.0, -2.5]

# Common seed for all scenarios (CRN design)
COMMON_SEED = 42


def run_exp4(seed: int = COMMON_SEED) -> Dict[str, dict]:
    """
    Run sensitivity analysis for baseline trading activity Lambda (Experiment 4).

    Uses common random numbers (same seed reset before each scenario) for
    ceteris paribus comparison. This is not specified in the paper but is
    documented here explicitly as a design choice.

    Parameters
    ----------
    seed : int
        Random seed reset before each scenario run (CRN design).

    Returns
    -------
    dict
        Mapping from scenario label to dict with 'params', 'results', 'summary'.
    """
    print(f"[Exp 4] Sensitivity analysis for Lambda in {LAMBDA_VALUES}")
    print(f"[Exp 4] Using common random numbers (CRN) with seed={seed}")

    scenario_results: Dict[str, Dict] = {}
    all_results: Dict[str, Dict[str, np.ndarray]] = {}

    for lam_val in LAMBDA_VALUES:
        label = f"Λ={lam_val}"
        params = SimParams(
            T=5000,
            d=0.01,
            r=0.001,
            Lambda=lam_val,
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
            seed=seed,  # same seed for CRN
        )

        print(f"[Exp 4] Running scenario: {label}")
        results = simulate_path(params)
        validate_results(results, params)

        # Summary statistics
        logP = results["logP"]
        M = results["M"]
        DeltaN = results["DeltaN"]
        b_baseline = 0.02

        total_trades = int(np.sum(DeltaN))
        trade_rate = total_trades / params.T

        above_threshold = (M[2:] > b_baseline).astype(int)
        n_bubble_episodes = int(np.sum(np.diff(above_threshold) == 1))

        # Baseline trade probability at M=0: Phi(Lambda + k*0) = Phi(Lambda)
        from scipy.stats import norm
        baseline_p_trade = float(norm.cdf(lam_val))

        summary = {
            "Lambda": lam_val,
            "baseline_p_trade_at_M0": round(baseline_p_trade, 6),
            "total_trades": total_trades,
            "trade_rate": round(trade_rate, 4),
            "max_logP": round(float(np.max(logP)), 4),
            "min_logP": round(float(np.min(logP)), 4),
            "final_logP": round(float(logP[-1]), 4),
            "n_bubble_episodes_above_b": n_bubble_episodes,
        }
        print(f"  {label}: baseline_p_trade={summary['baseline_p_trade_at_M0']}, "
              f"trade_rate={summary['trade_rate']}, "
              f"n_bubbles={summary['n_bubble_episodes_above_b']}")

        scenario_results[label] = {
            "params": params,
            "results": results,
            "summary": summary,
        }
        all_results[label] = results

        # Save per-scenario data
        save_simulation(
            results, params, str(DATA_DIR),
            scenario_name=f"exp4_Lambda{str(lam_val).replace('-', 'neg').replace('.', 'p')}",
        )

    # --- Figure 2a: Overlay plot ---
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig_overlay_path = str(RESULTS_DIR / "exp4_figure2a_Lambda_overlay.png")
    plot_figure2_overlay(
        all_results,
        param_name="Λ (baseline trading activity)",
        title="Exp 4 — Sensitivity to Baseline Trading Activity Λ: Log-Price Paths",
        save_path=fig_overlay_path,
    )
    print(f"[Exp 4] Overlay figure saved to {fig_overlay_path}")

    # --- Figure 2b: Subpanel plot ---
    fig_sub_path = str(RESULTS_DIR / "exp4_figure2b_Lambda_subpanels.png")
    plot_figure2_subpanels(
        all_results,
        param_name="Λ",
        b_ref=0.02,
        title="Exp 4 — Sensitivity to Baseline Trading Activity Λ: State Variables",
        save_path=fig_sub_path,
    )
    print(f"[Exp 4] Subpanel figure saved to {fig_sub_path}")

    # Save summary stats
    summary_all = {label: v["summary"] for label, v in scenario_results.items()}
    stats_path = str(RESULTS_DIR / "exp4_summary_stats.json")
    with open(stats_path, "w") as f:
        json.dump({"crn_seed": seed, "scenarios": summary_all}, f, indent=2)

    return scenario_results


if __name__ == "__main__":
    run_exp4(seed=COMMON_SEED)
