"""Unit and verification tests for cost-reducing chirped cosine Hill determinants."""

from __future__ import annotations

import numpy as np
import pytest

from chirped_hill.benchmarks import (
    make_1d_avoided_crossing_kink,
    make_1d_c0_curvature_corner,
    make_1d_lame_double_well,
    make_4d_full_periodic_chiral_kink,
    make_6d_smooth_coupled_bounce,
    run_refusal_benchmark_suite,
)
from chirped_hill.oracle import (
    EnergyGradientOracle,
    FiniteDifferenceHVP,
    NodalCurvatureEvaluator,
    RefusalError,
    RefusalReason,
)
from chirped_hill.reconstruction import AdaptiveLocalReconstructor
from chirped_hill.solver import (
    AdaptiveCertifiedHillSolver,
    CoarseGlobalSpectralSolver,
    FullGridHillSolver,
    HillConfig,
    gelfand_yaglom_reference,
)
from chirped_hill.time_mapping import TimeMapping


def test_hvp_and_dyadic_node_reuse_exact_force_accounting() -> None:
    prob = make_6d_smooth_coupled_bounce()
    oracle = EnergyGradientOracle(prob.energy_grad_fn, dim=prob.dim)
    fd_hvp = FiniteDifferenceHVP(oracle, step_size=5.0e-4)

    q0 = prob.path_fn(0.25 * prob.beta)
    v = np.array([1.0, -0.5, 0.25, 0.0, 0.5, -0.2], dtype=np.float64)
    hv = fd_hvp.hvp(q0, v)
    assert oracle.force_calls == 4
    assert fd_hvp.hvp_calls == 1
    np.testing.assert_allclose(hv, prob.exact_hess_at_tau(0.25 * prob.beta) @ v, rtol=1e-9, atol=1e-9)

    oracle.reset_counter()
    fd_hvp.hvp_calls = 0
    evaluator = NodalCurvatureEvaluator(prob.path_fn, prob.uniform_mapping.tau, fd_hvp)
    reconstructor = AdaptiveLocalReconstructor(evaluator, prob.uniform_mapping.u_max, "half_period", initial_panels=2)

    # 2 initial panels share midpoint -> 9 unique nodes -> 9 * 4 * 6 = 216 force calls
    assert evaluator.num_unique_nodes == 9
    assert oracle.force_calls == 9 * 4 * prob.dim

    # Each dyadic bisection reuses 100% of parent nodes and adds strictly 4 new nodes
    reconstructor.bisect_panel(0)
    assert evaluator.num_unique_nodes == 13
    assert oracle.force_calls == 13 * 4 * prob.dim


def test_analytic_harmonic_oscillator_and_time_mapping_invariance() -> None:
    beta = 6.5
    om1 = 2.7
    om0 = 1.4
    h_ref = np.array([[om0 * om0]], dtype=np.float64)

    def eg_fn(q: np.ndarray) -> tuple[float, np.ndarray]:
        x = float(q[0])
        return 0.5 * (om1**2) * x * x, np.array([(om1**2) * x], dtype=np.float64)

    # Exact analytical periodic ratio: ln(sinh^2(beta*om1/2) / sinh^2(beta*om0/2))
    exact_per = 2.0 * (np.log(np.sinh(0.5 * beta * om1)) - np.log(np.sinh(0.5 * beta * om0)))

    cfg = HillConfig(
        mode="full_bounce",
        n_modes=64,
        ln_det_tol=1.0e-5,
        max_nodal_evals=25,
        cosine_zero_modes=0,
        sine_zero_modes=0,
        expected_negative_modes=0,
    )
    u_map = TimeMapping.uniform(beta=beta, domain="half_period")
    c_map = TimeMapping.chirped_focus(beta=beta, focus_tau=(1.3,), concentration=6.0, sharpness=5.0)

    ora_u = EnergyGradientOracle(eg_fn, dim=1)
    ora_c = EnergyGradientOracle(eg_fn, dim=1)
    res_u = AdaptiveCertifiedHillSolver(cfg).solve(ora_u, lambda t: np.array([0.0]), u_map, h_ref)
    res_c = AdaptiveCertifiedHillSolver(cfg).solve(ora_c, lambda t: np.array([0.0]), c_map, h_ref)

    assert res_u.certified and res_c.certified
    # Constant curvature needs only initial 9 nodes (36 forces) regardless of chirp!
    assert res_u.force_evaluations == 36
    assert res_c.force_evaluations == 36
    assert abs(res_u.ln_abs_det_ratio - exact_per) < 5.0e-6
    assert abs(res_c.ln_abs_det_ratio - exact_per) < 5.0e-6
    assert abs(res_u.ln_abs_det_ratio - exact_per) <= res_u.error_bound
    assert abs(res_c.ln_abs_det_ratio - exact_per) <= res_c.error_bound
    # Raw truncated determinant without Green's-function trace tail has much larger O(1/N) error
    assert abs(res_u.ln_abs_det_raw - exact_per) > 1.0e-2


def test_deep_separation_mode_and_negative_mode_index_certification() -> None:
    prob = make_1d_lame_double_well(
        name="test_sep",
        m_ellip=0.985,
        mode="full_bounce",
        ln_det_tol=2.5e-2,
        n_modes=128,
        max_nodal_evals=95,
        chirp_concentration=4.5,
        chirp_sharpness=3.5,
    )
    ode = gelfand_yaglom_reference(
        prob.exact_hess_at_tau,
        beta=prob.beta,
        h_ref=prob.h_ref,
        mode="full_bounce",
        cosine_zero_modes=0,
        sine_zero_modes=1,
    )
    ln_true = float(ode["ln_abs_det_ratio"])

    for mapping in (prob.uniform_mapping, prob.chirped_mapping):
        ora = EnergyGradientOracle(prob.energy_grad_fn, dim=1)
        res = AdaptiveCertifiedHillSolver(prob.config).solve(ora, prob.path_fn, mapping, prob.h_ref)
        assert res.certified
        assert res.index_certified
        assert res.negative_mode_index == 1
        # Near-zero negative separation mode is accurately resolved (~ -1.71e-4)
        assert -2.0e-4 < res.separation_mode_eig < -1.4e-4
        err = abs(res.ln_abs_det_ratio - ln_true)
        assert err <= res.error_bound <= prob.config.ln_det_tol
        assert res.force_evaluations < 4 * (prob.config.n_modes + 1)


def test_sharp_kinks_beat_equal_budget_global_cosine_interpolation() -> None:
    for prob in (make_1d_avoided_crossing_kink(), make_1d_c0_curvature_corner()):
        ode = gelfand_yaglom_reference(
            prob.exact_hess_at_tau,
            beta=prob.beta,
            h_ref=prob.h_ref,
            mode=prob.config.mode,
            cosine_zero_modes=prob.config.cosine_zero_modes,
        )
        ln_true = float(ode["ln_abs_det_ratio"])

        ora_ad = EnergyGradientOracle(prob.energy_grad_fn, dim=1)
        res_ad = AdaptiveCertifiedHillSolver(prob.config).solve(
            ora_ad, prob.path_fn, prob.uniform_mapping, prob.h_ref
        )
        assert res_ad.certified
        assert res_ad.negative_mode_index == 1
        err_ad = abs(res_ad.ln_abs_det_ratio - ln_true)
        assert err_ad <= res_ad.error_bound <= prob.config.ln_det_tol

        ora_gl = EnergyGradientOracle(prob.energy_grad_fn, dim=1)
        res_gl = CoarseGlobalSpectralSolver(
            prob.config, num_nodes=res_ad.nodal_curvatures_evaluated
        ).solve(ora_gl, prob.path_fn, prob.uniform_mapping, prob.h_ref)
        err_gl = abs(res_gl.ln_abs_det_ratio - ln_true)
        assert err_ad < err_gl


def test_full_periodic_multidimensional_chiral_kink() -> None:
    prob = make_4d_full_periodic_chiral_kink()
    ode = gelfand_yaglom_reference(
        prob.exact_hess_at_tau,
        beta=prob.beta,
        h_ref=prob.h_ref,
        mode="full_periodic",
        periodic_zero_modes=0,
    )
    ln_true = float(ode["ln_abs_det_ratio"])

    ora = EnergyGradientOracle(prob.energy_grad_fn, dim=prob.dim)
    res = AdaptiveCertifiedHillSolver(prob.config).solve(
        ora, prob.path_fn, prob.chirped_mapping, prob.h_ref
    )
    assert res.certified
    assert res.negative_mode_index == 1
    assert abs(res.ln_abs_det_ratio - ln_true) <= res.error_bound <= prob.config.ln_det_tol
    assert res.force_evaluations < 4 * prob.dim * (2 * prob.config.n_modes - 1)


def test_all_refusal_conditions_trigger_cleanly() -> None:
    refusals = run_refusal_benchmark_suite()
    assert len(refusals) == 5
    for item in refusals:
        assert item["passed"], f"Refusal test failed: {item}"

    # Verify raise_on_refusal=True raises RefusalError explicitly
    bad_map = TimeMapping(beta=8.0, domain="half_period", cos_coeffs=(1.3,), name="bad")
    prob = make_1d_c0_curvature_corner()
    ora = EnergyGradientOracle(prob.energy_grad_fn, dim=1)
    with pytest.raises(RefusalError) as exc_info:
        AdaptiveCertifiedHillSolver(prob.config).solve(
            ora, prob.path_fn, bad_map, prob.h_ref, raise_on_refusal=True
        )
    assert exc_info.value.reason == RefusalReason.INVALID_TIME_MAPPING
