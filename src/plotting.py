"""
Visualization utilities for the endogenous bubble-crash simulation.

Provides Figure-1-style four-panel diagnostics and Figure-2-style
multi-scenario overlay plots for sensitivity analyses.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Dict, List, Optional, Tuple


def plot_figure1(
    results: Dict[str, np.ndarray],
    b: float = 0.02,
    title: str = "Baseline Simulation: Endogenous Bubble-Crash Dynamics",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Produce a Figure-1-style four-panel diagnostic plot.

    Panels (top to bottom):
      1. Log-price logP_t
      2. Momentum M_t with horizontal dashed line at crash threshold b
      3. Latent trading intensity lambda_t
      4. Directional state x_t

    Parameters
    ----------
    results : dict
        Output from simulate_path().
    b : float
        Crash-threshold parameter; drawn as a dashed reference line on M_t panel.
    title : str
        Overall figure title.
    save_path : str, optional
        If provided, save the figure to this file path.

    Returns
    -------
    matplotlib.figure.Figure
    """
    T = len(results["logP"]) - 1
    t_axis = np.arange(T + 1)

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    # Panel 1: Log-price
    axes[0].plot(t_axis, results["logP"], color="steelblue", linewidth=0.8)
    axes[0].set_ylabel("log-price $\\log P_t$", fontsize=10)
    axes[0].set_title("Log-Price Path", fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # Panel 2: Momentum with crash-threshold reference
    axes[1].plot(t_axis, results["M"], color="darkorange", linewidth=0.8)
    axes[1].axhline(y=b, color="red", linestyle="--", linewidth=1.2,
                    label=f"crash threshold b={b}")
    axes[1].set_ylabel("momentum $M_t$", fontsize=10)
    axes[1].set_title("Momentum", fontsize=10)
    axes[1].legend(fontsize=9, loc="upper right")
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Latent trading intensity
    axes[2].plot(t_axis, results["lambda_"], color="forestgreen", linewidth=0.8)
    axes[2].set_ylabel("$\\lambda_t$", fontsize=10)
    axes[2].set_title("Latent Trading Intensity", fontsize=10)
    axes[2].grid(True, alpha=0.3)

    # Panel 4: Directional state
    axes[3].plot(t_axis, results["x"], color="purple", linewidth=0.8)
    axes[3].axhline(y=0, color="black", linestyle=":", linewidth=0.8)
    axes[3].set_ylabel("directional state $x_t$", fontsize=10)
    axes[3].set_title("Latent Directional State", fontsize=10)
    axes[3].set_xlabel("Period $t$", fontsize=10)
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_figure2_overlay(
    scenario_results: Dict[str, Dict[str, np.ndarray]],
    param_name: str,
    title: str = "Sensitivity Analysis: Log-Price Paths",
    save_path: Optional[str] = None,
    colors: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Produce a Figure-2-style overlay plot of log-price paths across scenarios.

    Parameters
    ----------
    scenario_results : dict
        Mapping from scenario label (e.g. "b=0.01") to results dict from simulate_path().
    param_name : str
        Name of the varied parameter (used in legend and title).
    title : str
        Overall figure title.
    save_path : str, optional
        If provided, save the figure to this file path.
    colors : list of str, optional
        Line colors for each scenario. Defaults to a standard palette.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if colors is None:
        colors = ["steelblue", "darkorange", "forestgreen", "purple", "crimson"]

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    for idx, (label, res) in enumerate(scenario_results.items()):
        T = len(res["logP"]) - 1
        t_axis = np.arange(T + 1)
        color = colors[idx % len(colors)]
        ax.plot(t_axis, res["logP"], label=label, color=color,
                linewidth=0.9, alpha=0.85)

    ax.set_xlabel("Period $t$", fontsize=10)
    ax.set_ylabel("log-price $\\log P_t$", fontsize=10)
    ax.legend(title=param_name, fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_figure2_subpanels(
    scenario_results: Dict[str, Dict[str, np.ndarray]],
    param_name: str,
    b_ref: Optional[float] = None,
    title: str = "Sensitivity Analysis",
    save_path: Optional[str] = None,
    colors: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Produce a Figure-2-style three-subpanel plot with log-price, momentum,
    and directional state for each scenario side by side.

    Parameters
    ----------
    scenario_results : dict
        Mapping from scenario label to results dict.
    param_name : str
        Name of the varied parameter.
    b_ref : float, optional
        If provided, draw a dashed reference line on momentum panels.
    title : str
        Overall figure title.
    save_path : str, optional
        If provided, save the figure to this file path.
    colors : list of str, optional
        Line colors per scenario.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if colors is None:
        colors = ["steelblue", "darkorange", "forestgreen"]

    n_scenarios = len(scenario_results)
    fig, axes = plt.subplots(3, n_scenarios, figsize=(6 * n_scenarios, 9), sharex=True)
    fig.suptitle(title, fontsize=13, fontweight="bold")

    row_labels = ["log-price $\\log P_t$", "momentum $M_t$", "directional state $x_t$"]
    row_keys = ["logP", "M", "x"]
    row_colors_base = colors

    for col_idx, (label, res) in enumerate(scenario_results.items()):
        T = len(res["logP"]) - 1
        t_axis = np.arange(T + 1)
        color = row_colors_base[col_idx % len(row_colors_base)]

        for row_idx, (key, ylabel) in enumerate(zip(row_keys, row_labels)):
            ax = axes[row_idx, col_idx] if n_scenarios > 1 else axes[row_idx]
            ax.plot(t_axis, res[key], color=color, linewidth=0.7)
            if row_idx == 0:
                ax.set_title(f"{param_name} = {label}", fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(ylabel, fontsize=9)
            if row_idx == 1 and b_ref is not None:
                ax.axhline(y=b_ref, color="red", linestyle="--",
                           linewidth=1.0, label=f"b={b_ref}")
                ax.legend(fontsize=8)
            if row_idx == 2:
                ax.set_xlabel("Period $t$", fontsize=9)
            ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
