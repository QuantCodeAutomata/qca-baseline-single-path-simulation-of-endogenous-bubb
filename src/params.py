"""
Parameter dataclass for the endogenous bubble-crash simulation model.

The model is a discrete-time synthetic asset price process where bubbles and
crashes emerge endogenously through the interaction of exponentially-weighted
momentum, momentum-driven trading intensity, and a cubic directional-pressure rule.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class SimParams:
    """
    Container for all simulation parameters.

    Attributes
    ----------
    T : int
        Number of simulation periods (default 5000).
    d : float
        Tick size; one-period log-return magnitude when a trade occurs.
    r : float
        Momentum memory-decay rate (exponential kernel parameter).
    Lambda : float
        Baseline latent trading-activity intercept.
    k : float
        Momentum sensitivity of latent trading intensity.
    h : float
        Scaling coefficient for the cubic directional-pressure increment.
    a : float
        First root of the cubic directional-pressure polynomial.
    b : float
        Second root (crash-threshold root) of the cubic polynomial.
    c : float
        Third root of the cubic polynomial.
    logP_0 : float
        Initial log-price at t=0.
    logP_1 : float
        Initial log-price at t=1.
    x_0 : float
        Initial directional state at t=0.
    x_1 : float
        Initial directional state at t=1.
    N_0 : int
        Initial cumulative trade count at t=0.
    N_1 : int
        Initial cumulative trade count at t=1.
    seed : Optional[int]
        Random seed for reproducibility.
    """

    T: int = 5000
    d: float = 0.01
    r: float = 0.001
    Lambda: float = -2.0
    k: float = 10.0
    h: float = 0.2
    a: float = -1.0
    b: float = 0.02
    c: float = 1.0
    logP_0: float = 0.0
    logP_1: float = 0.0
    x_0: float = 0.0
    x_1: float = 0.0
    N_0: int = 0
    N_1: int = 0
    seed: Optional[int] = 42

    def to_dict(self) -> dict:
        """Return parameters as a plain dictionary."""
        return {
            "T": self.T,
            "d": self.d,
            "r": self.r,
            "Lambda": self.Lambda,
            "k": self.k,
            "h": self.h,
            "a": self.a,
            "b": self.b,
            "c": self.c,
            "logP_0": self.logP_0,
            "logP_1": self.logP_1,
            "x_0": self.x_0,
            "x_1": self.x_1,
            "N_0": self.N_0,
            "N_1": self.N_1,
            "seed": self.seed,
        }
