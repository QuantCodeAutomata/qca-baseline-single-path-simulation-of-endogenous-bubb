"""
Experiment 3: One-parameter sensitivity analysis for memory decay r.

Varies the momentum memory-decay parameter r in {0.0005, 0.001, 0.005} while
holding all other parameters fixed at baseline values. Tests the paper's
non-monotone Goldilocks hypothesis: intermediate memory decay (r=0.001) yields
the most explosive bubbles; too-fast decay (r=0.005) weakens bubbles; too-slow
decay (r=0.0005) causes persistent momentum to breach the crash threshold too
readily.

Fixed parameters: T=5000, d=0.01, Lambda=-2, k=10, h=0.2, a=-1, b=0.02, c=1
Varied parameter: r in {0.0005, 0.001, 0.005}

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
R_VALUES = [0.0005, 0.001, 0.005]

# Common seed for all scenarios (CRN design)
COMMON_SEED = 42


def run_exp3(seed: int = COMMON_SEED) -> Dict[str, dict]:
    """
    Run sensitivity analysis for memory decay r (Experiment 3).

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
    print(f"[Exp 3] Sensitivity analysis for r in {R_VALUES}")
    print(f"[Exp 3] Using common random numbers (CRN) with seed={seed}")

    scenario_results: Dict[str, Dict] = {}
    all_results: Dict[str, Dict[str, np.ndarray]] = {}

    for r_val in R_VALUES:
        label = f"r={r_val}"
        params = SimParams(
            T=5000,
            d=0.01,
            r=r_val,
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
            seed=seed,  # same seed for CRN
        )

        print(f"[Exp 3] Running scenario: {label}")
        results = simulate_path(params)
        validate_results(results, params)

        # Summary statistics
        logP = results["logP"]
        M = results["M"]
        b_baseline = 0.02
        above_threshold = (M[2:] > b_baseline).astype(int)
        n_bubble_episodes = int(np.sum(np.diff(above_threshold) == 1))

        # Effective momentum memory: half-life = ln(2)/r
        half_life = np.log(2) / r_val

        summary = {
            "r": r_val,
            "momentum_half_life": round(half_life, 2),
            "max_logP": round(float(np.max(logP)), 4),
            "min_logP": round(float(np.min(logP)), 4),
            "final_logP": round(float(logP[-1]), 4),
            "total_trades": int(np.sum(results["DeltaN"])),
            "n_bubble_episodes_above_b": n_bubble_episodes,
            "max_momentum": round(float(np.max(M)), 6),
            "mean_abs_momentum": round(float(np.mean(np.abs(M[2:]))), 6),
        }
        print(f"  {label}: half_life={summary['momentum_half_life']}, "
              f"max_logP={summary['max_logP']}, "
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
            scenario_name=f"exp3_r{str(r_val).replace('.', 'p')}",
        )

    # --- Figure 2a: Overlay plot ---
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig_overlay_path = str(RESULTS_DIR / "exp3_figure2a_r_overlay.png")
    plot_figure2_overlay(
        all_results,
        param_name="r (memory decay)",
        title="Exp 3 — Sensitivity to Memory Decay r: Log-Price Paths",
        save_path=fig_overlay_path,
    )
    print(f"[Exp 3] Overlay figure saved to {fig_overlay_path}")

    # --- Figure 2b: Subpanel plot ---
    fig_sub_path = str(RESULTS_DIR / "exp3_figure2b_r_subpanels.png")
    plot_figure2_subpanels(
        all_results,
        param_name="r",
        b_ref=0.02,  # baseline crash threshold reference
        title="Exp 3 — Sensitivity to Memory Decay r: State Variables",
        save_path=fig_sub_path,
    )
    print(f"[Exp 3] Subpanel figure saved to {fig_sub_path}")

    # Save summary stats
    summary_all = {label: v["summary"] for label, v in scenario_results.items()}
    stats_path = str(RESULTS_DIR / "exp3_summary_stats.json")
    with open(stats_path, "w") as f:
        json.dump({"crn_seed": seed, "scenarios": summary_all}, f, indent=2)

    return scenario_results


if __name__ == "__main__":
    run_exp3(seed=COMMON_SEED)
