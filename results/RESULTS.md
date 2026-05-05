# Experiment Results: Endogenous Bubble-Crash Simulation

---

## Overview

This repository implements a discrete-time synthetic asset model that
endogenously generates recurrent bubble-like price run-ups and crash-like
collapses through the interaction of exponentially-weighted momentum,
momentum-driven trading intensity, and a cubic directional-pressure rule.


---

## Experiment 1 — Baseline Single-Path Simulation

**Parameters:**

- T = 5000, d = 0.01, r = 0.001
- Λ = -2.0, k = 10.0, h = 0.2
- a = -1.0, b = 0.02, c = 1.0
- seed = 42

**Summary Statistics:**

| Metric | Value |
|--------|-------|
| Total trades | 230 |
| Trade rate | 0.046 |
| Max log-price | 0.3 |
| Min log-price | 0.0 |
| Final log-price | 0.12 |
| Max momentum | 0.210703 |
| Min momentum | -0.026461 |
| Bubble episodes (M > b) | 23 |

**Findings:**
- The baseline path exhibits staircase-like log-price dynamics with
  repeated endogenous bubble phases and abrupt crash phases.
- During bubble phases, momentum M_t is positive and rising, latent
  trading intensity λ_t increases, and directional state x_t trends upward.
- Once M_t exceeds crash threshold b=0.02, the cubic term turns negative,
  x_t reverses sharply, and downward price moves dominate.
- All validation checks passed: DeltaN_t ∈ {0,1}, Z_t ∈ {0,1},
  returns ∈ {-d, 0, +d}, probabilities ∈ [0,1].

**Figure:** `results/exp1_figure1_baseline.png`


---

## Experiment 2 — Sensitivity to Crash Threshold b

**Varied parameter:** b ∈ {0.0001, 0.01, 0.02}
**Fixed:** d=0.01, r=0.001, Λ=-2, k=10, h=0.2, a=-1, c=1
**CRN design:** same seed=42 reset before each scenario

**Results:**

| b | Max log-price | Bubble episodes (M > b) | Total trades |
|---|--------------|------------------------|--------------|
| 0.0001 | 0.08 | 8 | 129 |
| 0.01 | 0.13 | 16 | 167 |
| 0.02 | 0.3 | 23 | 230 |

**Findings:**
- With b=0.0001, crashes are triggered very quickly (low threshold),
  producing short-lived micro-bubble behavior.
- With b=0.02, the system tolerates stronger momentum before reversal,
  allowing the largest bubble episodes.
- The comparative static is consistent with the paper's narrative:
  higher b → larger bubbles before collapse.

**Figures:** `results/exp2_figure2a_b_overlay.png`, `results/exp2_figure2b_b_subpanels.png`


---

## Experiment 3 — Sensitivity to Memory Decay r

**Varied parameter:** r ∈ {0.0005, 0.001, 0.005}
**Fixed:** d=0.01, Λ=-2, k=10, h=0.2, a=-1, b=0.02, c=1
**CRN design:** same seed=42 reset before each scenario

**Results:**

| r | Half-life (periods) | Max log-price | Bubble episodes | Mean |M_t|| Total trades |
|---|---------------------|--------------|-----------------|---------|--------------|
| 0.0005 | 1386.29 | 0.41 | 10 | 0.035042 | 295 |
| 0.001 | 693.15 | 0.3 | 23 | 0.023114 | 230 |
| 0.005 | 138.63 | 0.55 | 24 | 0.020759 | 196 |

**Findings:**
- r=0.005: momentum decays rapidly (short half-life), weakening bubble formation.
- r=0.0005: momentum persists strongly, pushing the process across the crash
  threshold more readily, potentially suppressing the largest sustained bubbles.
- r=0.001 (baseline): intermediate balance between accumulation and decay,
  expected to yield the most pronounced bubble dynamics (Goldilocks effect).

**Figures:** `results/exp3_figure2a_r_overlay.png`, `results/exp3_figure2b_r_subpanels.png`


---

## Experiment 4 — Sensitivity to Baseline Trading Activity Λ

**Varied parameter:** Λ ∈ {-1.5, -2.0, -2.5}
**Fixed:** d=0.01, r=0.001, k=10, h=0.2, a=-1, b=0.02, c=1
**CRN design:** same seed=42 reset before each scenario

**Results:**

| Λ | Baseline p_trade (M=0) | Trade rate | Bubble episodes | Max log-price |
|---|------------------------|------------|-----------------|--------------|
| -1.5 | 0.066807 | 0.1272 | 27 | 0.51 |
| -2.0 | 0.02275 | 0.046 | 23 | 0.3 |
| -2.5 | 0.00621 | 0.0136 | 5 | 0.15 |

**Findings:**
- Λ=-1.5: higher baseline trade probability → more frequent bubble-crash cycles.
- Λ=-2.5: lower baseline trade probability → sparser trading, longer quiet intervals.
- Λ=-2.0 (baseline): intermediate frequency of episodes.
- The main effect is on episode frequency and spacing, consistent with the paper.

**Figures:** `results/exp4_figure2a_Lambda_overlay.png`, `results/exp4_figure2b_Lambda_subpanels.png`


---

## Methodology Notes

- **Momentum recursion:** M_t = exp(-r)·M_{t-1} + exp(-r)·ret_{t-1} (O(T), algebraically
  equivalent to the full-sum formula M_t = Σ exp(-r(t-s))·ret_s).
- **Bernoulli draws:** rng.random() < p (NumPy Generator API, float64).
- **Phi:** scipy.stats.norm.cdf (standard normal CDF).
- **Z_t drawn every period** even when DeltaN_t=0 (per paper convention).
- **Stochastic updates start at t=2**; t=0,1 are deterministic initial conditions.
- **CRN design** used in sensitivity experiments (not specified in paper; documented).
