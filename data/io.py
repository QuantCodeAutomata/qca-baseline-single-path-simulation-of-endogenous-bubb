"""
Data I/O utilities for saving and loading simulation results.

Supports CSV output for time-series data and JSON for parameter metadata.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.params import SimParams
from src.simulator import results_to_dataframe


def save_simulation(
    results: Dict[str, np.ndarray],
    params: SimParams,
    output_dir: str,
    scenario_name: str = "baseline",
) -> None:
    """
    Save simulation results and parameters to disk.

    Writes:
      - <output_dir>/<scenario_name>_timeseries.csv  : full state-variable time series
      - <output_dir>/<scenario_name>_params.json     : parameter metadata and seed

    Parameters
    ----------
    results : dict
        Output from simulate_path().
    params : SimParams
        Simulation parameters used to generate results.
    output_dir : str
        Directory path where files will be written (created if absent).
    scenario_name : str
        Prefix for output file names.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Save time series
    df = results_to_dataframe(results, params.T)
    csv_path = os.path.join(output_dir, f"{scenario_name}_timeseries.csv")
    df.to_csv(csv_path)

    # Save parameters
    json_path = os.path.join(output_dir, f"{scenario_name}_params.json")
    with open(json_path, "w") as f:
        json.dump(params.to_dict(), f, indent=2)


def load_simulation(
    output_dir: str,
    scenario_name: str = "baseline",
) -> pd.DataFrame:
    """
    Load a previously saved simulation time series from CSV.

    Parameters
    ----------
    output_dir : str
        Directory where files were saved.
    scenario_name : str
        Prefix used when saving.

    Returns
    -------
    pd.DataFrame
        Time series DataFrame indexed by period t.
    """
    csv_path = os.path.join(output_dir, f"{scenario_name}_timeseries.csv")
    return pd.read_csv(csv_path, index_col="t")
