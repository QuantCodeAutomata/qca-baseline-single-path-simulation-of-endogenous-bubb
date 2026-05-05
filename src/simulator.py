"""
Core discrete-time simulator for the endogenous bubble-crash model.

The model generates recurrent bubble-like price run-ups and crash-like collapses
without exogenous shocks, through the interaction of:
  - Exponentially-weighted momentum M_t
  - Momentum-driven latent trading intensity lambda_t
  - A cubic directional-pressure rule governing x_t

All simulation logic is custom-coded because the model is state-dependent and
path-dependent; no standard backtesting library covers this endogenous mechanism.
# Custom — Context7 found no library equivalent (paper Eq. model dynamics)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm
from typing import Dict

from src.params import SimParams


def simulate_path(params: SimParams) -> Dict[str, np.ndarray]:
    """
    Simulate a single path of the endogenous bubble-crash model.

    State variables updated each period t from 2 to T:

    1. Momentum (recursive form, algebraically identical to full-sum formula):
       M_2 = 0  (since logP_1 - logP_0 = 0 under seeded start)
       M_t = exp(-r) * M_{t-1} + exp(-r) * ret_{t-1},  for t >= 3
       where ret_{t-1} = logP_{t-1} - logP_{t-2}

       This is algebraically equivalent to the full-sum definition:
         M_t = sum_{s=1}^{t-1} exp(-r*(t-s)) * (logP_s - logP_{s-1})

    2. Latent trading intensity:
       lambda_t = Lambda + k * M_t

    3. Trade probability and indicator:
       p_trade_t = Phi(lambda_t)
       DeltaN_t ~ Bernoulli(p_trade_t)
       N_t = N_{t-1} + DeltaN_t

    4. Directional pressure (cubic rule):
       x_t = x_{t-1} + h * (M_t - a) * (M_t - b) * (M_t - c)

    5. Direction probability and indicator:
       p_up_t = Phi(x_t)
       Z_t ~ Bernoulli(p_up_t)   [drawn every period, even if DeltaN_t=0]

    6. Log-price update (only when a trade occurs):
       logP_t = logP_{t-1} + d * (2*Z_t - 1) * DeltaN_t

    Parameters
    ----------
    params : SimParams
        Full parameter configuration including T, d, r, Lambda, k, h, a, b, c,
        initial conditions, and random seed.

    Returns
    -------
    dict of str -> np.ndarray
        Keys: 'logP', 'ret', 'M', 'lambda_', 'p_trade', 'DeltaN', 'N',
              'x', 'p_up', 'Z'
        Each array has length T+1 (indices 0 through T).
    """
    T = params.T
    d = params.d
    r = params.r
    Lambda = params.Lambda
    k = params.k
    h = params.h
    a = params.a
    b = params.b
    c = params.c

    # --- Preallocate arrays (float64) ---
    logP = np.zeros(T + 1, dtype=np.float64)
    ret = np.zeros(T + 1, dtype=np.float64)       # ret[t] = logP[t] - logP[t-1]
    M = np.zeros(T + 1, dtype=np.float64)          # momentum
    lambda_ = np.zeros(T + 1, dtype=np.float64)   # latent trading intensity
    p_trade = np.zeros(T + 1, dtype=np.float64)   # trade probability
    DeltaN = np.zeros(T + 1, dtype=np.int8)        # trade indicator {0,1}
    N = np.zeros(T + 1, dtype=np.int64)            # cumulative trade count
    x = np.zeros(T + 1, dtype=np.float64)          # directional state
    p_up = np.zeros(T + 1, dtype=np.float64)       # up-move probability
    Z = np.zeros(T + 1, dtype=np.int8)             # direction indicator {0,1}

    # --- Seeded initial conditions ---
    logP[0] = params.logP_0
    logP[1] = params.logP_1
    x[0] = params.x_0
    x[1] = params.x_1
    N[0] = params.N_0
    N[1] = params.N_1
    ret[1] = logP[1] - logP[0]  # = 0 under seeded start

    # M[2] = 0 because ret[1] = 0 (seeded start); set explicitly below
    # lambda_[0], lambda_[1], p_trade[0], p_trade[1] remain 0 (pre-stochastic)

    # --- Random number generator ---
    rng = np.random.default_rng(params.seed)

    # Precompute decay factor
    exp_neg_r = np.exp(-r)

    # --- Main simulation loop ---
    for t in range(2, T + 1):
        # --- Momentum (recursive, O(T) total) ---
        # M_2 = exp(-r) * M_1 + exp(-r) * ret_1 = 0 (M_1=0, ret_1=0)
        # M_t = exp(-r) * M_{t-1} + exp(-r) * ret_{t-1}  for t >= 3
        M[t] = exp_neg_r * M[t - 1] + exp_neg_r * ret[t - 1]

        # --- Latent trading intensity ---
        lambda_[t] = Lambda + k * M[t]

        # --- Trade probability and indicator ---
        p_trade[t] = norm.cdf(lambda_[t])
        DeltaN[t] = int(rng.random() < p_trade[t])

        # --- Cumulative trade count ---
        N[t] = N[t - 1] + DeltaN[t]

        # --- Directional pressure (cubic rule) ---
        # Increment sign: positive for 0 < M_t < b, negative for b < M_t < c
        # (under baseline a=-1, b=0.02, c=1)
        x[t] = x[t - 1] + h * (M[t] - a) * (M[t] - b) * (M[t] - c)

        # --- Up-move probability and direction indicator ---
        p_up[t] = norm.cdf(x[t])
        Z[t] = int(rng.random() < p_up[t])  # drawn every period

        # --- Log-price update (only when trade occurs) ---
        logP[t] = logP[t - 1] + d * (2 * Z[t] - 1) * DeltaN[t]

        # --- Realized return ---
        ret[t] = logP[t] - logP[t - 1]

    return {
        "logP": logP,
        "ret": ret,
        "M": M,
        "lambda_": lambda_,
        "p_trade": p_trade,
        "DeltaN": DeltaN,
        "N": N,
        "x": x,
        "p_up": p_up,
        "Z": Z,
    }


def results_to_dataframe(results: Dict[str, np.ndarray], T: int) -> pd.DataFrame:
    """
    Convert simulation results dictionary to a pandas DataFrame.

    Parameters
    ----------
    results : dict
        Output from simulate_path().
    T : int
        Simulation horizon (number of periods).

    Returns
    -------
    pd.DataFrame
        DataFrame indexed 0..T with columns for all state variables.
    """
    return pd.DataFrame(
        {
            "t": np.arange(T + 1),
            "logP": results["logP"],
            "ret": results["ret"],
            "M": results["M"],
            "lambda_": results["lambda_"],
            "p_trade": results["p_trade"],
            "DeltaN": results["DeltaN"].astype(int),
            "N": results["N"],
            "x": results["x"],
            "p_up": results["p_up"],
            "Z": results["Z"].astype(int),
        }
    ).set_index("t")


def validate_results(results: Dict[str, np.ndarray], params: SimParams) -> None:
    """
    Run validation checks on simulation output to confirm model constraints.

    Checks:
    - DeltaN_t in {0, 1}
    - Z_t in {0, 1}
    - N_t - N_{t-1} == DeltaN_t
    - Log-returns lie in {-d, 0, +d}
    - p_trade and p_up lie in [0, 1]

    Parameters
    ----------
    results : dict
        Output from simulate_path().
    params : SimParams
        Simulation parameters used to generate results.

    Raises
    ------
    AssertionError
        If any validation check fails.
    """
    T = params.T
    d = params.d

    DeltaN = results["DeltaN"]
    Z = results["Z"]
    N = results["N"]
    ret = results["ret"]
    p_trade = results["p_trade"]
    p_up = results["p_up"]

    assert np.all(np.isin(DeltaN, [0, 1])), "DeltaN must be in {0, 1}"
    assert np.all(np.isin(Z, [0, 1])), "Z must be in {0, 1}"

    # N_t - N_{t-1} == DeltaN_t for t >= 1
    assert np.all(np.diff(N[1:]) == DeltaN[2:]), "N increments must equal DeltaN"

    # Returns must lie in {-d, 0, +d} (allow small float tolerance)
    valid_returns = {0.0, d, -d}
    for t in range(2, T + 1):
        assert abs(ret[t]) in {0.0, d} or abs(abs(ret[t]) - d) < 1e-12, (
            f"Return at t={t} is {ret[t]}, not in {{-d, 0, +d}}"
        )

    # Probabilities in [0, 1]
    assert np.all((p_trade[2:] >= 0) & (p_trade[2:] <= 1)), "p_trade out of [0,1]"
    assert np.all((p_up[2:] >= 0) & (p_up[2:] <= 1)), "p_up out of [0,1]"
