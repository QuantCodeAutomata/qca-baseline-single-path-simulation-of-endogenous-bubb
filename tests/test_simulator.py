"""
Pytest tests for the endogenous bubble-crash simulation.

Tests cover:
  - State-variable constraints (DeltaN, Z, returns, probabilities)
  - Momentum recursion correctness (recursive == full-sum)
  - Cubic directional-pressure sign properties
  - Edge cases (T=1, T=2, extreme parameters)
  - Regression tests with known expected outcomes
  - Sensitivity experiment qualitative properties
  - Parameter dataclass
  - Data I/O round-trip
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.params import SimParams
from src.simulator import simulate_path, validate_results, results_to_dataframe


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def baseline_params() -> SimParams:
    """Baseline parameters from the paper."""
    return SimParams(
        T=5000, d=0.01, r=0.001, Lambda=-2.0, k=10.0,
        h=0.2, a=-1.0, b=0.02, c=1.0,
        logP_0=0.0, logP_1=0.0, x_0=0.0, x_1=0.0,
        N_0=0, N_1=0, seed=42,
    )


@pytest.fixture
def short_params() -> SimParams:
    """Short simulation for fast tests."""
    return SimParams(
        T=200, d=0.01, r=0.001, Lambda=-2.0, k=10.0,
        h=0.2, a=-1.0, b=0.02, c=1.0,
        logP_0=0.0, logP_1=0.0, x_0=0.0, x_1=0.0,
        N_0=0, N_1=0, seed=0,
    )


@pytest.fixture
def baseline_results(baseline_params) -> dict:
    return simulate_path(baseline_params)


@pytest.fixture
def short_results(short_params) -> dict:
    return simulate_path(short_params)


# ---------------------------------------------------------------------------
# Test: SimParams dataclass
# ---------------------------------------------------------------------------

class TestSimParams:
    def test_default_values(self):
        """Default parameters match paper baseline."""
        p = SimParams()
        assert p.T == 5000
        assert p.d == 0.01
        assert p.r == 0.001
        assert p.Lambda == -2.0
        assert p.k == 10.0
        assert p.h == 0.2
        assert p.a == -1.0
        assert p.b == 0.02
        assert p.c == 1.0
        assert p.logP_0 == 0.0
        assert p.logP_1 == 0.0
        assert p.x_0 == 0.0
        assert p.x_1 == 0.0
        assert p.N_0 == 0
        assert p.N_1 == 0

    def test_to_dict_keys(self):
        """to_dict() returns all expected keys."""
        p = SimParams()
        d = p.to_dict()
        expected_keys = {"T", "d", "r", "Lambda", "k", "h", "a", "b", "c",
                         "logP_0", "logP_1", "x_0", "x_1", "N_0", "N_1", "seed"}
        assert set(d.keys()) == expected_keys

    def test_custom_params(self):
        """Custom parameter values are stored correctly."""
        p = SimParams(T=100, b=0.05, Lambda=-1.5, seed=99)
        assert p.T == 100
        assert p.b == 0.05
        assert p.Lambda == -1.5
        assert p.seed == 99


# ---------------------------------------------------------------------------
# Test: Array shapes and initial conditions
# ---------------------------------------------------------------------------

class TestArrayShapes:
    def test_output_keys(self, baseline_results):
        """All expected output arrays are present."""
        expected = {"logP", "ret", "M", "lambda_", "p_trade", "DeltaN", "N", "x", "p_up", "Z"}
        assert set(baseline_results.keys()) == expected

    def test_array_lengths(self, baseline_params, baseline_results):
        """All arrays have length T+1."""
        T = baseline_params.T
        for key, arr in baseline_results.items():
            assert len(arr) == T + 1, f"Array '{key}' has wrong length"

    def test_initial_logP(self, baseline_results):
        """logP[0] and logP[1] are set to initial conditions."""
        assert baseline_results["logP"][0] == 0.0
        assert baseline_results["logP"][1] == 0.0

    def test_initial_x(self, baseline_results):
        """x[0] and x[1] are set to initial conditions."""
        assert baseline_results["x"][0] == 0.0
        assert baseline_results["x"][1] == 0.0

    def test_initial_N(self, baseline_results):
        """N[0] and N[1] are set to initial conditions."""
        assert baseline_results["N"][0] == 0
        assert baseline_results["N"][1] == 0

    def test_M2_is_zero(self, baseline_results):
        """M[2] = 0 because ret[1] = logP[1] - logP[0] = 0 under seeded start."""
        assert baseline_results["M"][2] == pytest.approx(0.0, abs=1e-15)

    def test_ret1_is_zero(self, baseline_results):
        """ret[1] = logP[1] - logP[0] = 0 under seeded start."""
        assert baseline_results["ret"][1] == pytest.approx(0.0, abs=1e-15)


# ---------------------------------------------------------------------------
# Test: State-variable constraints (paper methodology requirements)
# ---------------------------------------------------------------------------

class TestStateConstraints:
    def test_deltaN_binary(self, baseline_results):
        """DeltaN_t must be in {0, 1} for all t."""
        DeltaN = baseline_results["DeltaN"]
        assert np.all(np.isin(DeltaN, [0, 1])), "DeltaN contains values outside {0,1}"

    def test_Z_binary(self, baseline_results):
        """Z_t must be in {0, 1} for all t."""
        Z = baseline_results["Z"]
        assert np.all(np.isin(Z, [0, 1])), "Z contains values outside {0,1}"

    def test_N_increments_equal_deltaN(self, baseline_params, baseline_results):
        """N_t - N_{t-1} must equal DeltaN_t for all t >= 2."""
        T = baseline_params.T
        N = baseline_results["N"]
        DeltaN = baseline_results["DeltaN"]
        for t in range(2, T + 1):
            assert N[t] - N[t - 1] == DeltaN[t], f"N increment mismatch at t={t}"

    def test_returns_on_grid(self, baseline_params, baseline_results):
        """Log-returns must lie in {-d, 0, +d}."""
        d = baseline_params.d
        T = baseline_params.T
        ret = baseline_results["ret"]
        for t in range(2, T + 1):
            assert abs(ret[t]) in {0.0, d} or abs(abs(ret[t]) - d) < 1e-12, (
                f"Return at t={t} is {ret[t]}, not in {{-d, 0, +d}}"
            )

    def test_p_trade_in_unit_interval(self, baseline_params, baseline_results):
        """p_trade_t must lie in [0, 1] for all t >= 2."""
        T = baseline_params.T
        p_trade = baseline_results["p_trade"]
        assert np.all((p_trade[2:] >= 0) & (p_trade[2:] <= 1))

    def test_p_up_in_unit_interval(self, baseline_params, baseline_results):
        """p_up_t must lie in [0, 1] for all t >= 2."""
        T = baseline_params.T
        p_up = baseline_results["p_up"]
        assert np.all((p_up[2:] >= 0) & (p_up[2:] <= 1))

    def test_N_nondecreasing(self, baseline_params, baseline_results):
        """Cumulative trade count N_t must be non-decreasing."""
        N = baseline_results["N"]
        assert np.all(np.diff(N) >= 0), "N_t is not non-decreasing"

    def test_logP_update_rule(self, baseline_params, baseline_results):
        """logP_t = logP_{t-1} + d*(2*Z_t-1)*DeltaN_t for all t >= 2."""
        d = baseline_params.d
        T = baseline_params.T
        logP = baseline_results["logP"]
        DeltaN = baseline_results["DeltaN"]
        Z = baseline_results["Z"]
        for t in range(2, T + 1):
            expected = logP[t - 1] + d * (2 * Z[t] - 1) * DeltaN[t]
            assert logP[t] == pytest.approx(expected, abs=1e-14), (
                f"logP update rule violated at t={t}"
            )

    def test_no_lookahead_in_momentum(self, baseline_params, baseline_results):
        """
        M_t must only depend on returns through t-1 (no look-ahead).
        Verify by checking that M[t] is consistent with the recursive formula
        using only ret[t-1] and M[t-1].
        """
        r = baseline_params.r
        T = baseline_params.T
        M = baseline_results["M"]
        ret = baseline_results["ret"]
        exp_neg_r = np.exp(-r)
        for t in range(3, min(T + 1, 50)):  # check first 50 periods
            expected_M = exp_neg_r * M[t - 1] + exp_neg_r * ret[t - 1]
            assert M[t] == pytest.approx(expected_M, rel=1e-12), (
                f"Momentum look-ahead violation at t={t}"
            )


# ---------------------------------------------------------------------------
# Test: Momentum recursion correctness
# ---------------------------------------------------------------------------

class TestMomentumRecursion:
    def test_recursive_equals_fullsum(self):
        """
        Verify that the recursive momentum formula is algebraically equivalent
        to the full-sum formula for a small deterministic example.

        Full-sum: M_t = sum_{s=1}^{t-1} exp(-r*(t-s)) * ret_s
        Recursive: M_t = exp(-r)*M_{t-1} + exp(-r)*ret_{t-1}
        """
        r = 0.001
        exp_neg_r = np.exp(-r)
        # Construct a deterministic return sequence
        T_test = 20
        ret = np.array([0.0, 0.0, 0.01, -0.01, 0.01, 0.01, -0.01,
                        0.0, 0.01, 0.0, -0.01, 0.01, 0.0, 0.0, 0.01,
                        -0.01, 0.01, 0.0, 0.01, -0.01, 0.0])

        # Full-sum computation
        M_fullsum = np.zeros(T_test + 1)
        for t in range(2, T_test + 1):
            M_fullsum[t] = sum(
                np.exp(-r * (t - s)) * ret[s] for s in range(1, t)
            )

        # Recursive computation
        M_recursive = np.zeros(T_test + 1)
        M_recursive[2] = 0.0  # ret[1]=0 under seeded start
        for t in range(3, T_test + 1):
            M_recursive[t] = exp_neg_r * M_recursive[t - 1] + exp_neg_r * ret[t - 1]

        for t in range(2, T_test + 1):
            assert M_recursive[t] == pytest.approx(M_fullsum[t], rel=1e-10, abs=1e-15), (
                f"Recursive != full-sum at t={t}: {M_recursive[t]} vs {M_fullsum[t]}"
            )

    def test_momentum_decay_with_r(self):
        """Higher r should produce faster momentum decay (shorter effective memory)."""
        # Run two simulations with different r, same seed, same returns
        # Use a short T to keep it fast
        params_low_r = SimParams(T=500, r=0.0005, seed=7)
        params_high_r = SimParams(T=500, r=0.005, seed=7)

        res_low = simulate_path(params_low_r)
        res_high = simulate_path(params_high_r)

        # Mean absolute momentum should be higher for lower r (slower decay)
        mean_abs_low = np.mean(np.abs(res_low["M"][2:]))
        mean_abs_high = np.mean(np.abs(res_high["M"][2:]))
        assert mean_abs_low >= mean_abs_high, (
            f"Expected lower r to produce higher mean |M|: "
            f"low_r={mean_abs_low:.6f}, high_r={mean_abs_high:.6f}"
        )


# ---------------------------------------------------------------------------
# Test: Cubic directional-pressure sign properties
# ---------------------------------------------------------------------------

class TestCubicDirectionalPressure:
    def test_cubic_sign_positive_between_a_and_b(self):
        """
        Under baseline parameters (a=-1, b=0.02, c=1), the cubic increment
        h*(M-a)*(M-b)*(M-c) should be positive for a < M < b (i.e., -1 < M < 0.02).
        """
        h, a, b, c = 0.2, -1.0, 0.02, 1.0
        # Test M values strictly between a and b
        for M_val in [-0.5, -0.1, 0.0, 0.01]:
            increment = h * (M_val - a) * (M_val - b) * (M_val - c)
            assert increment > 0, (
                f"Cubic increment should be positive for M={M_val} in (a,b), "
                f"got {increment}"
            )

    def test_cubic_sign_negative_between_b_and_c(self):
        """
        Under baseline parameters, the cubic increment should be negative
        for b < M < c (i.e., 0.02 < M < 1.0).
        """
        h, a, b, c = 0.2, -1.0, 0.02, 1.0
        for M_val in [0.03, 0.1, 0.5, 0.9]:
            increment = h * (M_val - a) * (M_val - b) * (M_val - c)
            assert increment < 0, (
                f"Cubic increment should be negative for M={M_val} in (b,c), "
                f"got {increment}"
            )

    def test_cubic_zero_at_roots(self):
        """Cubic increment is zero at M = a, b, c."""
        h, a, b, c = 0.2, -1.0, 0.02, 1.0
        for M_val in [a, b, c]:
            increment = h * (M_val - a) * (M_val - b) * (M_val - c)
            assert abs(increment) < 1e-15, (
                f"Cubic increment should be zero at root M={M_val}, got {increment}"
            )


# ---------------------------------------------------------------------------
# Test: Phi (standard normal CDF) properties
# ---------------------------------------------------------------------------

class TestPhiProperties:
    def test_phi_at_zero(self):
        """Phi(0) = 0.5."""
        assert norm.cdf(0.0) == pytest.approx(0.5, abs=1e-10)

    def test_phi_range(self):
        """Phi maps R to [0, 1]; strictly (0,1) for moderate inputs."""
        # For moderate inputs, Phi is strictly between 0 and 1
        for x in [-5, -3, -1, 0, 1, 3, 5]:
            p = norm.cdf(x)
            assert 0 < p < 1, f"Phi({x}) = {p} not in (0,1)"
        # For extreme inputs, floating-point may saturate to 0 or 1
        assert norm.cdf(-40) >= 0.0
        assert norm.cdf(40) <= 1.0

    def test_phi_monotone(self):
        """Phi is strictly increasing."""
        xs = np.linspace(-5, 5, 100)
        ps = norm.cdf(xs)
        assert np.all(np.diff(ps) > 0)

    def test_lambda_t_formula(self):
        """lambda_t = Lambda + k*M_t; p_trade = Phi(lambda_t)."""
        Lambda, k = -2.0, 10.0
        M_t = 0.1
        lambda_t = Lambda + k * M_t
        assert lambda_t == pytest.approx(-1.0, abs=1e-14)
        p_trade = norm.cdf(lambda_t)
        assert 0 < p_trade < 1


# ---------------------------------------------------------------------------
# Test: Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_T_equals_2(self):
        """Simulation with T=2 should run without error."""
        params = SimParams(T=2, seed=1)
        results = simulate_path(params)
        assert len(results["logP"]) == 3  # T+1

    def test_T_equals_1(self):
        """Simulation with T=1 should produce arrays of length 2 with no stochastic updates."""
        params = SimParams(T=1, seed=1)
        results = simulate_path(params)
        assert len(results["logP"]) == 2
        # No stochastic updates (loop range(2, 2) is empty)
        assert results["logP"][0] == 0.0
        assert results["logP"][1] == 0.0

    def test_very_negative_Lambda(self):
        """Very negative Lambda should produce near-zero trade probability."""
        params = SimParams(T=100, Lambda=-10.0, seed=5)
        results = simulate_path(params)
        # With Lambda=-10, p_trade ≈ Phi(-10) ≈ 7.6e-24, so almost no trades
        total_trades = int(np.sum(results["DeltaN"]))
        assert total_trades == 0 or total_trades <= 2  # extremely unlikely to trade

    def test_very_positive_Lambda(self):
        """Very positive Lambda should produce near-one trade probability."""
        params = SimParams(T=100, Lambda=10.0, seed=5)
        results = simulate_path(params)
        # With Lambda=10, p_trade ≈ 1, so almost every period has a trade
        total_trades = int(np.sum(results["DeltaN"][2:]))
        assert total_trades >= 95  # expect ~99 trades out of 99 periods

    def test_different_seeds_give_different_paths(self):
        """Different seeds should produce different simulation paths."""
        params1 = SimParams(T=100, seed=1)
        params2 = SimParams(T=100, seed=2)
        res1 = simulate_path(params1)
        res2 = simulate_path(params2)
        assert not np.allclose(res1["logP"], res2["logP"]), (
            "Different seeds should produce different paths"
        )

    def test_same_seed_gives_same_path(self):
        """Same seed should produce identical simulation paths (reproducibility)."""
        params = SimParams(T=200, seed=42)
        res1 = simulate_path(params)
        res2 = simulate_path(params)
        assert np.allclose(res1["logP"], res2["logP"]), (
            "Same seed should produce identical paths"
        )

    def test_extreme_b_small(self):
        """Very small b (b=0.0001) should still satisfy all constraints."""
        params = SimParams(T=200, b=0.0001, seed=10)
        results = simulate_path(params)
        validate_results(results, params)

    def test_extreme_b_large(self):
        """Large b (b=0.5) should still satisfy all constraints."""
        params = SimParams(T=200, b=0.5, seed=10)
        results = simulate_path(params)
        validate_results(results, params)


# ---------------------------------------------------------------------------
# Test: Regression tests with known expected outcomes
# ---------------------------------------------------------------------------

class TestRegressionKnownOutcomes:
    def test_baseline_total_trades_range(self, baseline_results, baseline_params):
        """
        With baseline parameters and seed=42, total trades should be in a
        reasonable range. With Lambda=-2, Phi(-2) ≈ 0.023, so expected trades
        ≈ 5000 * 0.023 ≈ 115. Allow wide range for stochasticity.
        """
        total_trades = int(np.sum(baseline_results["DeltaN"][2:]))
        # Phi(-2) ≈ 0.0228, but momentum can lift lambda_t, so allow 50-500
        assert 50 <= total_trades <= 1000, (
            f"Total trades {total_trades} outside expected range [50, 1000]"
        )

    def test_baseline_logP_range(self, baseline_results):
        """Log-price should stay within a reasonable range for baseline params."""
        logP = baseline_results["logP"]
        # With d=0.01 and T=5000, max possible |logP| = 50 (all trades in one direction)
        assert np.max(np.abs(logP)) <= 50.0, "Log-price exceeds theoretical maximum"

    def test_baseline_momentum_bounded(self, baseline_results, baseline_params):
        """
        Momentum M_t is bounded by the maximum possible cumulative return.
        With d=0.01 and r=0.001, the maximum M_t ≈ d/r = 10 (geometric series bound).
        """
        M = baseline_results["M"]
        d, r = baseline_params.d, baseline_params.r
        theoretical_max = d / r  # = 10 for baseline
        assert np.max(np.abs(M)) <= theoretical_max * 1.1, (
            f"Momentum {np.max(np.abs(M)):.4f} exceeds theoretical bound {theoretical_max}"
        )

    def test_validate_results_passes(self, baseline_params, baseline_results):
        """validate_results() should not raise for valid baseline output."""
        validate_results(baseline_results, baseline_params)  # should not raise

    def test_results_to_dataframe_shape(self, baseline_params, baseline_results):
        """results_to_dataframe() should return correct shape."""
        df = results_to_dataframe(baseline_results, baseline_params.T)
        assert df.shape[0] == baseline_params.T + 1
        assert "logP" in df.columns
        assert "M" in df.columns
        assert "DeltaN" in df.columns


# ---------------------------------------------------------------------------
# Test: Sensitivity experiment qualitative properties
# ---------------------------------------------------------------------------

class TestSensitivityQualitative:
    def test_higher_Lambda_more_trades(self):
        """
        Higher Lambda (less negative) should produce more trades on average.
        Exp 4 qualitative check.
        """
        params_high = SimParams(T=2000, Lambda=-1.5, seed=42)
        params_low = SimParams(T=2000, Lambda=-2.5, seed=42)
        res_high = simulate_path(params_high)
        res_low = simulate_path(params_low)
        trades_high = int(np.sum(res_high["DeltaN"][2:]))
        trades_low = int(np.sum(res_low["DeltaN"][2:]))
        assert trades_high > trades_low, (
            f"Higher Lambda should produce more trades: "
            f"Lambda=-1.5 → {trades_high}, Lambda=-2.5 → {trades_low}"
        )

    def test_higher_Lambda_baseline_p_trade(self):
        """
        At M=0, p_trade = Phi(Lambda). Higher Lambda → higher baseline p_trade.
        """
        for lam in [-2.5, -2.0, -1.5]:
            p = norm.cdf(lam)
            assert 0 < p < 1
        assert norm.cdf(-1.5) > norm.cdf(-2.0) > norm.cdf(-2.5)

    def test_b_sensitivity_cubic_sign_switch(self):
        """
        For different b values, the cubic sign switch occurs at different M thresholds.
        Lower b → sign switch at lower M → earlier crash trigger.
        """
        h, a, c = 0.2, -1.0, 1.0
        for b_val in [0.0001, 0.01, 0.02]:
            # Just above b: increment should be negative
            M_above = b_val + 0.001
            increment = h * (M_above - a) * (M_above - b_val) * (M_above - c)
            assert increment < 0, (
                f"Cubic increment should be negative just above b={b_val}, "
                f"got {increment}"
            )
            # Just below b: increment should be positive
            M_below = b_val - 0.001
            if M_below > a:  # only valid if M_below > a
                increment_below = h * (M_below - a) * (M_below - b_val) * (M_below - c)
                assert increment_below > 0, (
                    f"Cubic increment should be positive just below b={b_val}, "
                    f"got {increment_below}"
                )

    def test_r_sensitivity_momentum_halflife(self):
        """
        Higher r → shorter momentum half-life = ln(2)/r.
        """
        r_values = [0.0005, 0.001, 0.005]
        half_lives = [np.log(2) / r for r in r_values]
        # Half-lives should be decreasing as r increases
        assert half_lives[0] > half_lives[1] > half_lives[2], (
            f"Half-lives not decreasing: {half_lives}"
        )


# ---------------------------------------------------------------------------
# Test: Data I/O round-trip
# ---------------------------------------------------------------------------

class TestDataIO:
    def test_save_and_load_roundtrip(self, short_params, short_results):
        """Save simulation to CSV and reload; check key columns match."""
        from data.io import save_simulation, load_simulation

        with tempfile.TemporaryDirectory() as tmpdir:
            save_simulation(short_results, short_params, tmpdir, "test_scenario")
            df = load_simulation(tmpdir, "test_scenario")

            assert "logP" in df.columns
            assert "M" in df.columns
            assert "DeltaN" in df.columns
            assert len(df) == short_params.T + 1

            # Check logP values match
            np.testing.assert_allclose(
                df["logP"].values, short_results["logP"], rtol=1e-10
            )

    def test_params_json_saved(self, short_params, short_results):
        """Parameter JSON file is created and contains correct values."""
        from data.io import save_simulation

        with tempfile.TemporaryDirectory() as tmpdir:
            save_simulation(short_results, short_params, tmpdir, "test_params")
            json_path = os.path.join(tmpdir, "test_params_params.json")
            assert os.path.exists(json_path)
            with open(json_path) as f:
                saved = json.load(f)
            assert saved["T"] == short_params.T
            assert saved["d"] == short_params.d
            assert saved["seed"] == short_params.seed
