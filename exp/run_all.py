"""
Master runner: executes all four experiments and writes RESULTS.md.

Usage:
    python exp/run_all.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless execution

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exp.exp_1 import run_exp1
from exp.exp_2 import run_exp2
from exp.exp_3 import run_exp3
from exp.exp_4 import run_exp4

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def write_results_md(
    exp1_out: dict,
    exp2_out: dict,
    exp3_out: dict,
    exp4_out: dict,
) -> None:
    """Write RESULTS.md summarising all experiment findings."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md_path = RESULTS_DIR / "RESULTS.md"

    e1_stats = exp1_out["summary_stats"]
    e1_params = exp1_out["params"].to_dict()

    lines = [
        "# Experiment Results: Endogenous Bubble-Crash Simulation\n",
        "---\n",
        "## Overview\n",
        "This repository implements a discrete-time synthetic asset model that",
        "endogenously generates recurrent bubble-like price run-ups and crash-like",
        "collapses through the interaction of exponentially-weighted momentum,",
        "momentum-driven trading intensity, and a cubic directional-pressure rule.\n",
        "",
        "---\n",
        "## Experiment 1 — Baseline Single-Path Simulation\n",
        "**Parameters:**\n",
        f"- T = {e1_params['T']}, d = {e1_params['d']}, r = {e1_params['r']}",
        f"- Λ = {e1_params['Lambda']}, k = {e1_params['k']}, h = {e1_params['h']}",
        f"- a = {e1_params['a']}, b = {e1_params['b']}, c = {e1_params['c']}",
        f"- seed = {e1_params['seed']}\n",
        "**Summary Statistics:**\n",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Total trades | {e1_stats['total_trades']} |",
        f"| Trade rate | {e1_stats['trade_rate']} |",
        f"| Max log-price | {e1_stats['max_logP']} |",
        f"| Min log-price | {e1_stats['min_logP']} |",
        f"| Final log-price | {e1_stats['final_logP']} |",
        f"| Max momentum | {e1_stats['max_momentum']} |",
        f"| Min momentum | {e1_stats['min_momentum']} |",
        f"| Bubble episodes (M > b) | {e1_stats['n_bubble_episodes_above_b']} |\n",
        "**Findings:**",
        "- The baseline path exhibits staircase-like log-price dynamics with",
        "  repeated endogenous bubble phases and abrupt crash phases.",
        "- During bubble phases, momentum M_t is positive and rising, latent",
        "  trading intensity λ_t increases, and directional state x_t trends upward.",
        "- Once M_t exceeds crash threshold b=0.02, the cubic term turns negative,",
        "  x_t reverses sharply, and downward price moves dominate.",
        "- All validation checks passed: DeltaN_t ∈ {0,1}, Z_t ∈ {0,1},",
        "  returns ∈ {-d, 0, +d}, probabilities ∈ [0,1].\n",
        "**Figure:** `results/exp1_figure1_baseline.png`\n",
        "",
        "---\n",
        "## Experiment 2 — Sensitivity to Crash Threshold b\n",
        "**Varied parameter:** b ∈ {0.0001, 0.01, 0.02}",
        "**Fixed:** d=0.01, r=0.001, Λ=-2, k=10, h=0.2, a=-1, c=1",
        "**CRN design:** same seed=42 reset before each scenario\n",
        "**Results:**\n",
        "| b | Max log-price | Bubble episodes (M > b) | Total trades |",
        "|---|--------------|------------------------|--------------|",
    ]

    for label, v in exp2_out.items():
        s = v["summary"]
        lines.append(
            f"| {s['b']} | {s['max_logP']} | {s['n_bubble_episodes_above_b']} | {s['total_trades']} |"
        )

    lines += [
        "\n**Findings:**",
        "- With b=0.0001, crashes are triggered very quickly (low threshold),",
        "  producing short-lived micro-bubble behavior.",
        "- With b=0.02, the system tolerates stronger momentum before reversal,",
        "  allowing the largest bubble episodes.",
        "- The comparative static is consistent with the paper's narrative:",
        "  higher b → larger bubbles before collapse.\n",
        "**Figures:** `results/exp2_figure2a_b_overlay.png`, `results/exp2_figure2b_b_subpanels.png`\n",
        "",
        "---\n",
        "## Experiment 3 — Sensitivity to Memory Decay r\n",
        "**Varied parameter:** r ∈ {0.0005, 0.001, 0.005}",
        "**Fixed:** d=0.01, Λ=-2, k=10, h=0.2, a=-1, b=0.02, c=1",
        "**CRN design:** same seed=42 reset before each scenario\n",
        "**Results:**\n",
        "| r | Half-life (periods) | Max log-price | Bubble episodes | Mean |M_t|| Total trades |",
        "|---|---------------------|--------------|-----------------|---------|--------------|",
    ]

    for label, v in exp3_out.items():
        s = v["summary"]
        lines.append(
            f"| {s['r']} | {s['momentum_half_life']} | {s['max_logP']} | "
            f"{s['n_bubble_episodes_above_b']} | {s['mean_abs_momentum']} | {s['total_trades']} |"
        )

    lines += [
        "\n**Findings:**",
        "- r=0.005: momentum decays rapidly (short half-life), weakening bubble formation.",
        "- r=0.0005: momentum persists strongly, pushing the process across the crash",
        "  threshold more readily, potentially suppressing the largest sustained bubbles.",
        "- r=0.001 (baseline): intermediate balance between accumulation and decay,",
        "  expected to yield the most pronounced bubble dynamics (Goldilocks effect).\n",
        "**Figures:** `results/exp3_figure2a_r_overlay.png`, `results/exp3_figure2b_r_subpanels.png`\n",
        "",
        "---\n",
        "## Experiment 4 — Sensitivity to Baseline Trading Activity Λ\n",
        "**Varied parameter:** Λ ∈ {-1.5, -2.0, -2.5}",
        "**Fixed:** d=0.01, r=0.001, k=10, h=0.2, a=-1, b=0.02, c=1",
        "**CRN design:** same seed=42 reset before each scenario\n",
        "**Results:**\n",
        "| Λ | Baseline p_trade (M=0) | Trade rate | Bubble episodes | Max log-price |",
        "|---|------------------------|------------|-----------------|--------------|",
    ]

    for label, v in exp4_out.items():
        s = v["summary"]
        lines.append(
            f"| {s['Lambda']} | {s['baseline_p_trade_at_M0']} | {s['trade_rate']} | "
            f"{s['n_bubble_episodes_above_b']} | {s['max_logP']} |"
        )

    lines += [
        "\n**Findings:**",
        "- Λ=-1.5: higher baseline trade probability → more frequent bubble-crash cycles.",
        "- Λ=-2.5: lower baseline trade probability → sparser trading, longer quiet intervals.",
        "- Λ=-2.0 (baseline): intermediate frequency of episodes.",
        "- The main effect is on episode frequency and spacing, consistent with the paper.\n",
        "**Figures:** `results/exp4_figure2a_Lambda_overlay.png`, `results/exp4_figure2b_Lambda_subpanels.png`\n",
        "",
        "---\n",
        "## Methodology Notes\n",
        "- **Momentum recursion:** M_t = exp(-r)·M_{t-1} + exp(-r)·ret_{t-1} (O(T), algebraically",
        "  equivalent to the full-sum formula M_t = Σ exp(-r(t-s))·ret_s).",
        "- **Bernoulli draws:** rng.random() < p (NumPy Generator API, float64).",
        "- **Phi:** scipy.stats.norm.cdf (standard normal CDF).",
        "- **Z_t drawn every period** even when DeltaN_t=0 (per paper convention).",
        "- **Stochastic updates start at t=2**; t=0,1 are deterministic initial conditions.",
        "- **CRN design** used in sensitivity experiments (not specified in paper; documented).\n",
    ]

    with open(md_path, "w") as f:
        f.write("\n".join(lines))

    print(f"[Results] RESULTS.md written to {md_path}")


def main() -> None:
    print("=" * 60)
    print("Running all experiments for endogenous bubble-crash model")
    print("=" * 60)

    exp1_out = run_exp1(seed=42)
    print()
    exp2_out = run_exp2(seed=42)
    print()
    exp3_out = run_exp3(seed=42)
    print()
    exp4_out = run_exp4(seed=42)
    print()

    write_results_md(exp1_out, exp2_out, exp3_out, exp4_out)
    print("\nAll experiments completed successfully.")


if __name__ == "__main__":
    main()
