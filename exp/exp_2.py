"""
Experiment 2: One-parameter sensitivity analysis for crash threshold b.

Varies the cubic crash-threshold parameter b in {0.0001, 0.01, 0.02} while
holding all other parameters fixed at baseline values. Tests the paper's claim
that higher b allows greater momentum before reversal (larger bubbles), while
very small b produces early reversals and micro-bubbles.

Fixed parameters: T=5000, d=0.01, r=0.001, Lambda=-2, k=10, h=0.2, a=-1, c=1
Varied parameter: b in {0.0001, 0.01, 0.02}

Common random numbers (CRN) are used across scenarios for ceteris paribus
visual comparison. The same seed is reset before each run. This design choice
is not specified in the paper but is standard practice for sensitivity analysis.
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
B_VALUES = [0.0001, 0.01, 0.02]

# Common seed for all scenarios (CRN design)
COMMON_SEED = 42


def run_exp2(seed: int = COMMON_SEED) -> Dict[str, dict]:
    """
    Run sensitivity analysis for crash threshold b (Experiment 2).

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
    print(f"[Exp 2] Sensitivity analysis for b in {B_VALUES}")
    print(f"[Exp 2] Using common random numbers (CRN) with seed={seed}")

    scenario_results: Dict[str, Dict] = {}
    all_results: Dict[str, Dict[str, np.ndarray]] = {}

    for b_val in B_VALUES:
        label = f"b={b_val}"
        params = SimParams(
            T=5000,
            d=0.01,
            r=0.001,
            Lambda=-2.0,
            k=10.0,
            h=0.2,
            a=-1.0,
            b=b_val,
            c=1.0,
            logP_0=0.0,
            logP_1=0.0,
            x_0=0.0,
            x_1=0.0,
            N_0=0,
            N_1=0,
            seed=seed,  # same seed for CRN
        )

        print(f"[Exp 2] Running scenario: {label}")
        results = simulate_path(params)
        validate_results(results, params)

        # Summary statistics
        logP = results["logP"]
        M = results["M"]
        above_threshold = (M[2:] > b_val).astype(int)
        n_bubble_episodes = int(np.sum(np.diff(above_threshold) == 1))

        summary = {
            "b": b_val,
            "max_logP": round(float(np.max(logP)), 4),
            "min_logP": round(float(np.min(logP)), 4),
            "final_logP": round(float(logP[-1]), 4),
            "total_trades": int(np.sum(results["DeltaN"])),
            "n_bubble_episodes_above_b": n_bubble_episodes,
            "max_momentum": round(float(np.max(M)), 6),
        }
        print(f"  {label}: max_logP={summary['max_logP']}, "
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
            scenario_name=f"exp2_b{str(b_val).replace('.', 'p')}",
        )

    # --- Figure 2a: Overlay plot ---
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig_overlay_path = str(RESULTS_DIR / "exp2_figure2a_b_overlay.png")
    plot_figure2_overlay(
        all_results,
        param_name="b (crash threshold)",
        title="Exp 2 — Sensitivity to Crash Threshold b: Log-Price Paths",
        save_path=fig_overlay_path,
    )
    print(f"[Exp 2] Overlay figure saved to {fig_overlay_path}")

    # --- Figure 2b: Subpanel plot ---
    fig_sub_path = str(RESULTS_DIR / "exp2_figure2b_b_subpanels.png")
    plot_figure2_subpanels(
        all_results,
        param_name="b",
        b_ref=None,  # b varies per scenario, no single reference line
        title="Exp 2 — Sensitivity to Crash Threshold b: State Variables",
        save_path=fig_sub_path,
    )
    print(f"[Exp 2] Subpanel figure saved to {fig_sub_path}")

    # Save summary stats
    summary_all = {label: v["summary"] for label, v in scenario_results.items()}
    stats_path = str(RESULTS_DIR / "exp2_summary_stats.json")
    with open(stats_path, "w") as f:
        json.dump({"crn_seed": seed, "scenarios": summary_all}, f, indent=2)

    return scenario_results


if __name__ == "__main__":
    run_exp2(seed=COMMON_SEED)
