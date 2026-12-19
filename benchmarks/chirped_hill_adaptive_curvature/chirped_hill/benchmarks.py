"""Synthetic benchmark suite of smooth & adversarial 1D/multidimensional periodic Hessians.

All evaluations supplied to Hill solvers go strictly through `EnergyGradientOracle`
(energy + gradient only; 4 gradient geometries per HVP). Analytical Hessians are
used solely by the independent Gel'fand-Yaglom ODE validator to measure exact errors.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import scipy.special

from .oracle import EnergyGradientOracle, RefusalReason
from .solver import (
    AdaptiveCertifiedHillSolver,
    CoarseGlobalSpectralSolver,
    FullGridHillSolver,
    HillConfig,
    UniformWeightAdaptiveSolver,
    gelfand_yaglom_reference,
)
from .time_mapping import TimeMapping


@dataclass
class SyntheticProblem:
    name: str
    description: str
    dim: int
    beta: float
    h_ref: np.ndarray
    energy_grad_fn: Callable[[np.ndarray], tuple[float, np.ndarray]]
    exact_hess_at_tau: Callable[[float], np.ndarray]
    path_fn: Callable[[float], np.ndarray]
    uniform_mapping: TimeMapping
    chirped_mapping: TimeMapping
    config: HillConfig


def make_1d_lame_double_well(
    name: str,
    m_ellip: float,
    omega_0: float = 2.0,
    mode: str = "full_bounce",
    ln_det_tol: float = 5.0e-4,
    n_modes: int = 96,
    max_nodal_evals: int = 65,
    chirp_concentration: float = 7.0,
    chirp_sharpness: float = 5.0,
) -> SyntheticProblem:
    """Exact Jacobi-elliptic periodic bounce in V(q) = (omega_0^2 / 8) * (q^2 - 1)^2.

    At tau in [0, beta], q_inst(tau) = sqrt(2m/(1+m)) * sn(Omega * tau - K(m) | m)
    with Neumann turning points at tau = 0 and tau = beta/2, exact odd translation
    zero mode q_dot(tau) in L_-, and exact negative separation mode in L_+ whose
    eigenvalue approaches 0^- exponentially as m -> 1^-.
    """
    k_quarter = float(scipy.special.ellipk(m_ellip))
    big_omega = omega_0 / np.sqrt(2.0 * (1.0 + m_ellip))
    kappa = np.sqrt(2.0 * m_ellip / (1.0 + m_ellip))
    beta = 4.0 * k_quarter / big_omega
    h_ref = np.array([[omega_0 * omega_0]], dtype=np.float64)

    def path_fn(tau: float) -> np.ndarray:
        u_arg = big_omega * tau - k_quarter
        sn, _, _, _ = scipy.special.ellipj(u_arg, m_ellip)
        return np.array([kappa * float(sn)], dtype=np.float64)

    def energy_grad_fn(q: np.ndarray) -> tuple[float, np.ndarray]:
        x = float(q[0])
        e = 0.125 * (omega_0**2) * ((x * x - 1.0) ** 2)
        g = np.array([0.5 * (omega_0**2) * x * (x * x - 1.0)], dtype=np.float64)
        return e, g

    def exact_hess_at_tau(tau: float) -> np.ndarray:
        x = float(path_fn(tau)[0])
        return np.array([[0.5 * (omega_0**2) * (3.0 * x * x - 1.0)]], dtype=np.float64)

    u_map = TimeMapping.uniform(beta=beta, domain="half_period")
    c_map = TimeMapping.chirped_focus(
        beta=beta,
        focus_tau=(0.25 * beta,),
        concentration=chirp_concentration,
        sharpness=chirp_sharpness,
        domain="half_period",
    )
    cfg = HillConfig(
        mode=mode,
        n_modes=n_modes,
        ln_det_tol=ln_det_tol,
        max_nodal_evals=max_nodal_evals,
        cosine_zero_modes=0,
        sine_zero_modes=1,
        expected_negative_modes=1,
    )
    return SyntheticProblem(
        name=name,
        description=f"1D quartic double-well bounce (m={m_ellip:.6g}, beta={beta:.2f})",
        dim=1,
        beta=beta,
        h_ref=h_ref,
        energy_grad_fn=energy_grad_fn,
        exact_hess_at_tau=exact_hess_at_tau,
        path_fn=path_fn,
        uniform_mapping=u_map,
        chirped_mapping=c_map,
        config=cfg,
    )


def make_1d_avoided_crossing_kink() -> SyntheticProblem:
    """Adversarial 1D avoided-crossing ground adiabatic surface with narrow negative curvature spike."""
    beta = 10.0
    omega = 2.0
    q0 = 1.15
    delta_cpl = 0.22
    asym = 0.12

    def _v_g_h(x: float) -> tuple[float, float, float]:
        v1 = 0.5 * (omega**2) * ((x + q0) ** 2)
        v2 = 0.5 * (omega**2) * ((x - q0) ** 2) + asym
        dv1 = (omega**2) * (x + q0)
        dv2 = (omega**2) * (x - q0)
        d2v = omega**2

        s = 0.5 * (v1 + v2)
        ds = 0.5 * (dv1 + dv2)
        d2s = d2v

        diff = 0.5 * (v1 - v2)
        ddiff = 0.5 * (dv1 - dv2)
        rad = np.sqrt(diff * diff + delta_cpl * delta_cpl)
        drad = (diff * ddiff) / rad
        d2rad = (ddiff * ddiff * delta_cpl * delta_cpl) / (rad**3)

        return s - rad, ds - drad, d2s - d2rad

    x_cross = asym / (2.0 * (omega**2) * q0)
    h_ref = np.array([[_v_g_h(-q0)[2]]], dtype=np.float64)

    def path_fn(tau: float) -> np.ndarray:
        s1 = np.tanh(1.6 * (tau - 0.32 * beta)) - np.tanh(1.6 * (tau - 0.68 * beta)) - 1.0
        return np.array([x_cross + 0.95 * s1], dtype=np.float64)

    def energy_grad_fn(q: np.ndarray) -> tuple[float, np.ndarray]:
        e, g, _ = _v_g_h(float(q[0]))
        return float(e), np.array([g], dtype=np.float64)

    def exact_hess_at_tau(tau: float) -> np.ndarray:
        _, _, h = _v_g_h(float(path_fn(tau)[0]))
        return np.array([[h]], dtype=np.float64)

    u_map = TimeMapping.uniform(beta=beta, domain="half_period")
    c_map = TimeMapping.chirped_focus(
        beta=beta,
        focus_tau=(0.32 * beta,),
        concentration=3.5,
        sharpness=3.0,
        domain="half_period",
    )
    cfg = HillConfig(
        mode="cosine_sector",
        n_modes=128,
        ln_det_tol=5.0e-3,
        initial_panels=3,
        max_nodal_evals=85,
        cosine_zero_modes=0,
        expected_negative_modes=1,
        fd_step_size=2.0e-4,
        sixth_deriv_bound=5.0e5,
    )
    return SyntheticProblem(
        name="1d_adv_avoided_crossing",
        description="Adversarial 1D avoided-crossing narrow kink spike (off-center transit)",
        dim=1,
        beta=beta,
        h_ref=h_ref,
        energy_grad_fn=energy_grad_fn,
        exact_hess_at_tau=exact_hess_at_tau,
        path_fn=path_fn,
        uniform_mapping=u_map,
        chirped_mapping=c_map,
        config=cfg,
    )


def make_1d_c0_curvature_corner() -> SyntheticProblem:
    """Adversarial 1D exact C^0 non-differentiable curvature tent corner: V''(q) = om^2 - A*exp(-kappa*|q - q*|)."""
    beta = 8.0
    om = 2.0
    amp = 14.0
    kappa = 5.0
    q_star = 0.18
    h_ref = np.array([[om * om]], dtype=np.float64)

    def path_fn(tau: float) -> np.ndarray:
        return np.array([-0.85 * np.cos(2.0 * np.pi * tau / beta)], dtype=np.float64)

    def energy_grad_fn(q: np.ndarray) -> tuple[float, np.ndarray]:
        x = float(q[0])
        s = x - q_star
        abs_s = abs(s)
        exp_term = np.exp(-kappa * abs_s)
        e = 0.5 * (om**2) * x * x - (amp / kappa) * (abs_s + (exp_term - 1.0) / kappa)
        sgn = 1.0 if s >= 0.0 else -1.0
        g = (om**2) * x - sgn * (amp / kappa) * (1.0 - exp_term)
        return float(e), np.array([g], dtype=np.float64)

    def exact_hess_at_tau(tau: float) -> np.ndarray:
        x = float(path_fn(tau)[0])
        return np.array([[om * om - amp * np.exp(-kappa * abs(x - q_star))]], dtype=np.float64)

    # Corner occurs when -0.85 * cos(2*pi*tau/beta) = q_star
    tau_corner = (beta / (2.0 * np.pi)) * float(np.arccos(-q_star / 0.85))
    u_map = TimeMapping.uniform(beta=beta, domain="half_period")
    c_map = TimeMapping.chirped_focus(
        beta=beta,
        focus_tau=(tau_corner,),
        concentration=8.0,
        sharpness=6.0,
        domain="half_period",
    )
    cfg = HillConfig(
        mode="cosine_sector",
        n_modes=128,
        ln_det_tol=2.0e-3,
        max_nodal_evals=85,
        cosine_zero_modes=0,
        expected_negative_modes=1,
        fd_step_size=1.0e-4,
    )
    return SyntheticProblem(
        name="1d_adv_c0_corner",
        description="Adversarial 1D non-differentiable C^0 curvature corner (discontinuous V''')",
        dim=1,
        beta=beta,
        h_ref=h_ref,
        energy_grad_fn=energy_grad_fn,
        exact_hess_at_tau=exact_hess_at_tau,
        path_fn=path_fn,
        uniform_mapping=u_map,
        chirped_mapping=c_map,
        config=cfg,
    )


def make_6d_smooth_coupled_bounce() -> SyntheticProblem:
    """Smooth 6D reactive + stiff bath tunneling bounce (24 force calls per nodal curvature)."""
    d = 6
    m_ellip = 0.992
    omega_rxn = 2.0
    k_quarter = float(scipy.special.ellipk(m_ellip))
    big_omega = omega_rxn / np.sqrt(2.0 * (1.0 + m_ellip))
    kappa = np.sqrt(2.0 * m_ellip / (1.0 + m_ellip))
    beta = 4.0 * k_quarter / big_omega

    bath_omegas = np.array([1.35, 2.10, 3.40, 5.20, 7.80], dtype=np.float64)
    soften = np.array([0.32, 0.25, 0.18, 0.22, 0.15], dtype=np.float64)
    lin_cpl = np.array([0.28, -0.22, 0.18, -0.15, 0.12], dtype=np.float64)

    # Off-diagonal Duschinsky coupling matrix among bath modes active near barrier q_0 ~ 0
    dusch = np.array(
        [
            [0.0, 0.35, -0.18, 0.08, 0.0],
            [0.35, 0.0, 0.28, -0.12, 0.06],
            [-0.18, 0.28, 0.0, 0.24, -0.10],
            [0.08, -0.12, 0.24, 0.0, 0.30],
            [0.0, 0.06, -0.10, 0.30, 0.0],
        ],
        dtype=np.float64,
    )

    def _bath_stiffness(x: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sech2 = 1.0 / (np.cosh(1.8 * x) ** 2)
        tanh_v = np.tanh(1.8 * x)
        d_sech2 = -3.6 * sech2 * tanh_v
        d2_sech2 = -3.6 * (d_sech2 * tanh_v + 1.8 * (sech2**2))

        diag_k = (bath_omegas**2) * (1.0 - soften * sech2)
        d_diag = -(bath_omegas**2) * soften * d_sech2
        d2_diag = -(bath_omegas**2) * soften * d2_sech2

        k_mat = np.diag(diag_k) + sech2 * dusch
        dk_mat = np.diag(d_diag) + d_sech2 * dusch
        d2k_mat = np.diag(d2_diag) + d2_sech2 * dusch
        return k_mat, dk_mat, d2k_mat

    def path_fn(tau: float) -> np.ndarray:
        u_arg = big_omega * tau - k_quarter
        sn, _, _, _ = scipy.special.ellipj(u_arg, m_ellip)
        x = kappa * float(sn)
        # Smooth adiabatic bath displacement following reactive coordinate
        y_bath = -lin_cpl * x / (bath_omegas**2 + 1.0)
        return np.concatenate([[x], y_bath])

    def energy_grad_fn(q: np.ndarray) -> tuple[float, np.ndarray]:
        x = float(q[0])
        y = q[1:]
        k_mat, dk_mat, _ = _bath_stiffness(x)
        v_rxn = 0.125 * (omega_rxn**2) * ((x * x - 1.0) ** 2)
        dv_rxn = 0.5 * (omega_rxn**2) * x * (x * x - 1.0)

        ky = k_mat @ y
        e = v_rxn + 0.5 * float(y @ ky) + x * float(lin_cpl @ y)
        gx = dv_rxn + 0.5 * float(y @ (dk_mat @ y)) + float(lin_cpl @ y)
        gy = ky + x * lin_cpl
        return float(e), np.concatenate([[gx], gy])

    def exact_hess_at_tau(tau: float) -> np.ndarray:
        q = path_fn(tau)
        x = float(q[0])
        y = q[1:]
        k_mat, dk_mat, d2k_mat = _bath_stiffness(x)
        hxx = 0.5 * (omega_rxn**2) * (3.0 * x * x - 1.0) + 0.5 * float(y @ (d2k_mat @ y))
        hxy = dk_mat @ y + lin_cpl
        hess = np.empty((d, d), dtype=np.float64)
        hess[0, 0] = hxx
        hess[0, 1:] = hxy
        hess[1:, 0] = hxy
        hess[1:, 1:] = k_mat
        return hess

    # Positive-definite reactant well reference Hessian at x = -1, y = +lin_cpl / bath_omegas^2
    h_ref = np.diag(np.concatenate([[omega_rxn**2], bath_omegas**2]))

    u_map = TimeMapping.uniform(beta=beta, domain="half_period")
    c_map = TimeMapping.chirped_focus(
        beta=beta,
        focus_tau=(0.25 * beta,),
        concentration=4.0,
        sharpness=3.5,
        domain="half_period",
    )
    cfg = HillConfig(
        mode="cosine_sector",
        n_modes=96,
        ln_det_tol=5.0e-3,
        max_nodal_evals=65,
        cosine_zero_modes=0,
        expected_negative_modes=1,
    )
    return SyntheticProblem(
        name="6d_smooth_coupled",
        description="6D coupled reactive + stiff bath bounce (omega up to 7.8, 24 forces/node)",
        dim=d,
        beta=beta,
        h_ref=h_ref,
        energy_grad_fn=energy_grad_fn,
        exact_hess_at_tau=exact_hess_at_tau,
        path_fn=path_fn,
        uniform_mapping=u_map,
        chirped_mapping=c_map,
        config=cfg,
    )


def make_6d_adversarial_kink_duschinsky_sep() -> SyntheticProblem:
    """Adversarial 6D: near-zero separation mode + off-center sharp transverse kink + rapid Duschinsky twist."""
    d = 6
    m_ellip = 0.980  # Deep tunneling -> near-zero negative separation mode (~ -3e-4)!
    omega_rxn = 2.0
    k_quarter = float(scipy.special.ellipk(m_ellip))
    big_omega = omega_rxn / np.sqrt(2.0 * (1.0 + m_ellip))
    kappa = np.sqrt(2.0 * m_ellip / (1.0 + m_ellip))
    beta = 4.0 * k_quarter / big_omega

    bath_omegas = np.array([1.4, 2.3, 3.6, 5.0, 6.8], dtype=np.float64)
    q_kink = 0.32  # Off-center sharp kink in transverse bath curvature & Duschinsky rotation!

    gen_skew = np.array(
        [
            [0.0, 1.0, -0.4, 0.0, 0.0],
            [-1.0, 0.0, 0.8, -0.3, 0.0],
            [0.4, -0.8, 0.0, 0.6, -0.2],
            [0.0, 0.3, -0.6, 0.0, 0.7],
            [0.0, 0.0, 0.2, -0.7, 0.0],
        ],
        dtype=np.float64,
    )
    eye5 = np.eye(5, dtype=np.float64)

    def _transverse_k_and_derivs(x: float) -> tuple[np.ndarray, np.ndarray]:
        # Rapid smooth avoided-crossing-width kink around x = q_kink
        width = 0.10
        z = (x - q_kink) / width
        sech2 = 1.0 / (np.cosh(z) ** 2)
        tanh_z = np.tanh(z)
        dz = 1.0 / width
        d_sech2 = -2.0 * dz * sech2 * tanh_z

        dip_weights = np.array([0.45, 0.15, 0.38, 0.12, 0.52], dtype=np.float64)
        diag_vals = (bath_omegas**2) * (1.0 - dip_weights * sech2)
        d_diag = -(bath_omegas**2) * dip_weights * d_sech2

        theta = 0.65 * tanh_z
        dtheta = 0.65 * dz * sech2

        # Exact Cayley orthogonal rotation R(theta) = (I - 0.5*theta*S)^{-1} (I + 0.5*theta*S) in SO(5)
        m_minus = eye5 - 0.5 * theta * gen_skew
        m_plus = eye5 + 0.5 * theta * gen_skew
        r_mat = np.linalg.solve(m_minus, m_plus)
        # Exact derivative: dR/dtheta = (I - 0.5*theta*S)^{-1} S (I - 0.5*theta*S)^{-T} = A @ r_mat
        # where A = (I - 0.5*theta*S)^{-1} S (I + 0.5*theta*S)^{-1}? Simpler: M_- R = M_+ => M_- R' - 0.5 S R = 0.5 S => R' = M_-^{-1} * 0.5 * S * (I + R)
        dr_dtheta = np.linalg.solve(m_minus, 0.5 * gen_skew @ (eye5 + r_mat))

        d0 = np.diag(diag_vals)
        dd0 = np.diag(d_diag)
        k_mat = r_mat @ d0 @ r_mat.T
        term_rot = dtheta * dr_dtheta @ d0 @ r_mat.T
        dk_mat = term_rot + term_rot.T + r_mat @ dd0 @ r_mat.T
        return k_mat, dk_mat

    def path_fn(tau: float) -> np.ndarray:
        u_arg = big_omega * tau - k_quarter
        sn, _, _, _ = scipy.special.ellipj(u_arg, m_ellip)
        x = kappa * float(sn)
        return np.array([x, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def energy_grad_fn(q: np.ndarray) -> tuple[float, np.ndarray]:
        x = float(q[0])
        y = q[1:]
        k_mat, dk_mat = _transverse_k_and_derivs(x)
        v_rxn = 0.125 * (omega_rxn**2) * ((x * x - 1.0) ** 2)
        dv_rxn = 0.5 * (omega_rxn**2) * x * (x * x - 1.0)
        ky = k_mat @ y
        e = v_rxn + 0.5 * float(y @ ky)
        gx = dv_rxn + 0.5 * float(y @ (dk_mat @ y))
        return float(e), np.concatenate([[gx], ky])

    def exact_hess_at_tau(tau: float) -> np.ndarray:
        x = float(path_fn(tau)[0])
        k_mat, _ = _transverse_k_and_derivs(x)
        hess = np.zeros((d, d), dtype=np.float64)
        hess[0, 0] = 0.5 * (omega_rxn**2) * (3.0 * x * x - 1.0)
        hess[1:, 1:] = k_mat
        return hess

    h_ref = np.diag(np.concatenate([[omega_rxn**2], bath_omegas**2]))

    tau_center = 0.25 * beta
    from scipy.optimize import brentq

    tau_kink = float(brentq(lambda t: float(path_fn(t)[0]) - q_kink, 0.0, 0.5 * beta))
    u_map = TimeMapping.uniform(beta=beta, domain="half_period")
    c_map = TimeMapping.chirped_focus(
        beta=beta,
        focus_tau=(tau_center, tau_kink),
        concentration=2.8,
        sharpness=2.8,
        domain="half_period",
    )
    cfg = HillConfig(
        mode="cosine_sector",
        n_modes=128,
        ln_det_tol=2.5e-2,
        initial_panels=3,
        max_nodal_evals=105,
        cosine_zero_modes=0,
        expected_negative_modes=1,
        fd_step_size=2.0e-4,
        sixth_deriv_bound=2.0e5,
    )
    return SyntheticProblem(
        name="6d_adv_kink_duschinsky_sep",
        description="Adversarial 6D near-zero separation mode + off-center transverse kink + Duschinsky twist",
        dim=d,
        beta=beta,
        h_ref=h_ref,
        energy_grad_fn=energy_grad_fn,
        exact_hess_at_tau=exact_hess_at_tau,
        path_fn=path_fn,
        uniform_mapping=u_map,
        chirped_mapping=c_map,
        config=cfg,
    )


def make_4d_full_periodic_chiral_kink() -> SyntheticProblem:
    """Non-time-reversal-symmetric 4D periodic Hessian on [0, beta) via tubular loop potential."""
    d = 4
    beta = 7.5
    radius = 2.0
    # Loop in (q_0, q_1) plane: r = R * (cos theta, sin theta), normal n = (cos theta, sin theta),
    # plus 2 transverse coordinates (q_2, q_3) with chiral asymmetric sharp kink at theta_* = 1.95 rad!
    theta_star = 1.95
    om_base = np.array([1.8, 1.8, 2.6, 4.4], dtype=np.float64)
    h_ref = np.diag(om_base**2)

    def _profile(theta: float) -> tuple[float, float]:
        # Periodic localized sharp kink around theta_star plus asymmetric sin(theta) + cos(2*theta)
        diff = np.sin(0.5 * (theta - theta_star))
        spike = 1.0 / (1.0 + (diff / 0.085) ** 2)
        f1 = -24.5 * spike + 0.35 * np.sin(theta) + 0.20 * np.cos(2.0 * theta - 0.4)
        f2 = -1.60 * spike - 0.40 * np.cos(theta + 0.7)
        return float(f1), float(f2)

    def path_fn(tau: float) -> np.ndarray:
        th = 2.0 * np.pi * tau / beta
        return np.array([radius * np.cos(th), radius * np.sin(th), 0.0, 0.0], dtype=np.float64)

    def energy_grad_fn(q: np.ndarray) -> tuple[float, np.ndarray]:
        x0, x1, x2, x3 = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        r = np.hypot(x0, x1)
        th = float(np.arctan2(x1, x0))
        dr = r - radius
        # Numerical-free exact differentiation via complex-step on smooth 1D theta profile
        eps_cs = 1.0e-30
        th_c = th + 1j * eps_cs
        diff_c = np.sin(0.5 * (th_c - theta_star))
        spike_c = 1.0 / (1.0 + (diff_c / 0.085) ** 2)
        f1_c = -24.5 * spike_c + 0.35 * np.sin(th_c) + 0.20 * np.cos(2.0 * th_c - 0.4)
        f2_c = -1.60 * spike_c - 0.40 * np.cos(th_c + 0.7)
        cpl_c = 0.55 * spike_c * np.sin(th_c - 0.3)

        f1, df1 = float(np.real(f1_c)), float(np.imag(f1_c) / eps_cs)
        f2, df2 = float(np.real(f2_c)), float(np.imag(f2_c) / eps_cs)
        cpl, dcpl = float(np.real(cpl_c)), float(np.imag(cpl_c) / eps_cs)

        # Potential purely quadratic in normal displacements (dr, x2, x3) + soft radial confinement
        k_r = om_base[0] ** 2
        k_2 = (om_base[2] ** 2) + f1
        k_3 = (om_base[3] ** 2) + f2
        # Add mild tangential modulation in theta only at quadratic order via x2, dr, x3 so
        # along the circle (dr=0, x2=0, x3=0) V = 0 and grad V = 0 identically!
        k_r2 = 0.45 * np.cos(th + 0.2) + cpl
        dk_r2 = -0.45 * np.sin(th + 0.2) + dcpl

        e = 0.5 * k_r * (dr**2) + 0.5 * k_2 * (x2**2) + 0.5 * k_3 * (x3**2) + k_r2 * dr * x2 + cpl * x2 * x3
        d_dr = k_r * dr + k_r2 * x2
        d_th = 0.5 * df1 * (x2**2) + 0.5 * df2 * (x3**2) + dk_r2 * dr * x2 + dcpl * x2 * x3

        gx0 = d_dr * (x0 / r) - d_th * (x1 / (r * r))
        gx1 = d_dr * (x1 / r) + d_th * (x0 / (r * r))
        gx2 = k_2 * x2 + k_r2 * dr + cpl * x3
        gx3 = k_3 * x3 + cpl * x2
        return float(e), np.array([gx0, gx1, gx2, gx3], dtype=np.float64)

    def exact_hess_at_tau(tau: float) -> np.ndarray:
        # At dr = 0, x2 = 0, x3 = 0, d_dr = 0 and d_th = 0 so Hessian has clean exact form!
        th = 2.0 * np.pi * tau / beta
        f1, f2 = _profile(th)
        diff = np.sin(0.5 * (th - theta_star))
        spike = 1.0 / (1.0 + (diff / 0.085) ** 2)
        cpl = float(0.55 * spike * np.sin(th - 0.3))
        k_r = om_base[0] ** 2
        k_2 = (om_base[2] ** 2) + f1
        k_3 = (om_base[3] ** 2) + f2
        k_r2 = float(0.45 * np.cos(th + 0.2) + cpl)

        n_vec = np.array([np.cos(th), np.sin(th)], dtype=np.float64)
        hess = np.zeros((4, 4), dtype=np.float64)
        hess[:2, :2] = k_r * np.outer(n_vec, n_vec)
        hess[:2, 2] = k_r2 * n_vec
        hess[2, :2] = k_r2 * n_vec
        hess[2, 2] = k_2
        hess[3, 3] = k_3
        hess[2, 3] = cpl
        hess[3, 2] = cpl
        return hess

    tau_star = beta * theta_star / (2.0 * np.pi)
    u_map = TimeMapping.uniform(beta=beta, domain="full_periodic")
    c_map = TimeMapping.chirped_focus(
        beta=beta,
        focus_tau=(tau_star,),
        concentration=4.0,
        sharpness=3.5,
        domain="full_periodic",
    )
    # Rotating normal frame lifts tangential mode to (2*pi/beta)^2 > 0 (0 zero modes, 1 negative mode)
    cfg = HillConfig(
        mode="full_periodic",
        n_modes=96,
        ln_det_tol=5.0e-3,
        initial_panels=4,
        max_nodal_evals=96,
        periodic_zero_modes=0,
        expected_negative_modes=1,
        fd_step_size=2.0e-4,
        sixth_deriv_bound=2.0e5,
    )
    return SyntheticProblem(
        name="4d_periodic_chiral_kink",
        description="4D non-time-reversal-symmetric periodic chiral loop with localized kink (16 forces/node)",
        dim=d,
        beta=beta,
        h_ref=h_ref,
        energy_grad_fn=energy_grad_fn,
        exact_hess_at_tau=exact_hess_at_tau,
        path_fn=path_fn,
        uniform_mapping=u_map,
        chirped_mapping=c_map,
        config=cfg,
    )


def build_benchmark_problems() -> list[SyntheticProblem]:
    return [
        make_1d_lame_double_well(
            name="1d_smooth_bounce",
            m_ellip=0.80,
            mode="full_bounce",
            ln_det_tol=1.0e-3,
            n_modes=96,
            max_nodal_evals=65,
            chirp_concentration=3.0,
            chirp_sharpness=2.5,
        ),
        make_1d_lame_double_well(
            name="1d_deep_separation_mode",
            m_ellip=0.985,
            mode="full_bounce",
            ln_det_tol=2.5e-2,
            n_modes=128,
            max_nodal_evals=95,
            chirp_concentration=4.5,
            chirp_sharpness=3.5,
        ),
        make_1d_avoided_crossing_kink(),
        make_1d_c0_curvature_corner(),
        make_6d_smooth_coupled_bounce(),
        make_6d_adversarial_kink_duschinsky_sep(),
        make_4d_full_periodic_chiral_kink(),
    ]


def run_refusal_benchmark_suite() -> list[dict]:
    """Verify explicit refusal when assumptions are violated."""
    results: list[dict] = []

    # 1. C^-1 jump discontinuity in V''(q)
    base = make_1d_c0_curvature_corner()

    def step_jump_eg(q: np.ndarray) -> tuple[float, np.ndarray]:
        x = float(q[0])
        s = x - 0.12
        # Piecewise quadratic with curvature jump from +4.0 to -2.5 at x = 0.12 -> C^1 potential, C^-1 Hessian!
        if s < 0.0:
            return 2.0 * s * s, np.array([4.0 * s], dtype=np.float64)
        return -1.25 * s * s, np.array([-2.5 * s], dtype=np.float64)

    oracle_jump = EnergyGradientOracle(step_jump_eg, dim=1)
    res_jump = AdaptiveCertifiedHillSolver(base.config).solve(
        oracle_jump, base.path_fn, base.uniform_mapping, base.h_ref
    )
    results.append(
        {
            "case": "c_minus_1_curvature_jump",
            "certified": res_jump.certified,
            "refusal_reason": res_jump.refusal_reason.value if res_jump.refusal_reason else None,
            "expected_reason": RefusalReason.DISCONTINUOUS_CURVATURE_JUMP.value,
            "passed": (not res_jump.certified)
            and res_jump.refusal_reason == RefusalReason.DISCONTINUOUS_CURVATURE_JUMP,
            "force_evaluations": res_jump.force_evaluations,
        }
    )

    # 2. Non-conservative / SCF-branch-corrupted gradient breaking Hessian symmetry in 2D
    def broken_grad_eg(q: np.ndarray) -> tuple[float, np.ndarray]:
        # Intentional non-conservative rotational component curl(g) != 0
        g0 = 4.0 * q[0] + 0.8 * q[1]
        g1 = -0.6 * q[0] + 5.0 * q[1]
        return float(2.0 * q[0] ** 2 + 2.5 * q[1] ** 2), np.array([g0, g1], dtype=np.float64)

    oracle_asym = EnergyGradientOracle(broken_grad_eg, dim=2)
    res_asym = AdaptiveCertifiedHillSolver(base.config).solve(
        oracle_asym,
        lambda tau: np.array([np.cos(tau), np.sin(tau)], dtype=np.float64),
        TimeMapping.uniform(beta=6.0, domain="half_period"),
        np.diag([4.0, 5.0]),
    )
    results.append(
        {
            "case": "nonsymmetric_corrupted_hvp",
            "certified": res_asym.certified,
            "refusal_reason": res_asym.refusal_reason.value if res_asym.refusal_reason else None,
            "expected_reason": RefusalReason.NONSYMMETRIC_OR_BROKEN_HVP.value,
            "passed": (not res_asym.certified)
            and res_asym.refusal_reason == RefusalReason.NONSYMMETRIC_OR_BROKEN_HVP,
            "force_evaluations": res_asym.force_evaluations,
        }
    )

    # 3. Starved force budget on ultra-small separation mode -> rho_2 >= 1 (cannot certify index/sign)
    deep = make_1d_lame_double_well(
        name="deep_starved",
        m_ellip=1.0 - 1.0e-6,
        mode="cosine_sector",
        ln_det_tol=1.0e-3,
        n_modes=128,
        max_nodal_evals=9,  # Only initial 2 panels = 9 nodes allowed, no bisections possible!
    )
    oracle_starved = EnergyGradientOracle(deep.energy_grad_fn, dim=1)
    res_starved = AdaptiveCertifiedHillSolver(deep.config).solve(
        oracle_starved, deep.path_fn, deep.uniform_mapping, deep.h_ref
    )
    results.append(
        {
            "case": "unresolved_separation_mode_and_index",
            "certified": res_starved.certified,
            "refusal_reason": res_starved.refusal_reason.value if res_starved.refusal_reason else None,
            "expected_reason": RefusalReason.UNRESOLVED_MORSE_INDEX_OR_NEAR_ZERO_MODE.value,
            "passed": (not res_starved.certified)
            and res_starved.refusal_reason == RefusalReason.UNRESOLVED_MORSE_INDEX_OR_NEAR_ZERO_MODE,
            "force_evaluations": res_starved.force_evaluations,
            "rho_2": res_starved.rho_2,
        }
    )

    # 4. Invalid non-monotonic time mapping (dtau/du <= 0)
    bad_map = TimeMapping(beta=8.0, domain="half_period", cos_coeffs=(1.25,), name="invalid_folded")
    oracle_badmap = EnergyGradientOracle(base.energy_grad_fn, dim=1)
    res_badmap = AdaptiveCertifiedHillSolver(base.config).solve(
        oracle_badmap, base.path_fn, bad_map, base.h_ref
    )
    results.append(
        {
            "case": "nonmonotonic_time_mapping",
            "certified": res_badmap.certified,
            "refusal_reason": res_badmap.refusal_reason.value if res_badmap.refusal_reason else None,
            "expected_reason": RefusalReason.INVALID_TIME_MAPPING.value,
            "passed": (not res_badmap.certified)
            and res_badmap.refusal_reason == RefusalReason.INVALID_TIME_MAPPING,
            "force_evaluations": res_badmap.force_evaluations,
        }
    )

    # 5. Certified higher-order saddle (negative_mode_index = 2 != expected 1)
    def index2_eg(q: np.ndarray) -> tuple[float, np.ndarray]:
        x = float(q[0])
        # Constant negative curvature -1.2 on beta = 8.0 gives k=0 and k=1 negative in cosine sector!
        return -0.6 * x * x, np.array([-1.2 * x], dtype=np.float64)

    cfg_idx2 = HillConfig(
        mode="cosine_sector",
        n_modes=64,
        ln_det_tol=1.0e-3,
        max_nodal_evals=25,
        expected_negative_modes=1,
    )
    oracle_idx2 = EnergyGradientOracle(index2_eg, dim=1)
    res_idx2 = AdaptiveCertifiedHillSolver(cfg_idx2).solve(
        oracle_idx2,
        lambda tau: np.array([0.0], dtype=np.float64),
        TimeMapping.uniform(beta=8.0, domain="half_period"),
        np.array([[4.0]], dtype=np.float64),
    )
    results.append(
        {
            "case": "wrong_certified_morse_index",
            "certified": res_idx2.certified,
            "refusal_reason": res_idx2.refusal_reason.value if res_idx2.refusal_reason else None,
            "expected_reason": RefusalReason.INVALID_INSTANTON_MORSE_INDEX.value,
            "passed": (not res_idx2.certified)
            and res_idx2.refusal_reason == RefusalReason.INVALID_INSTANTON_MORSE_INDEX,
            "force_evaluations": res_idx2.force_evaluations,
            "negative_mode_index": res_idx2.negative_mode_index,
        }
    )

    return results


def run_full_benchmark_suite(output_json: Path | None = None) -> dict:
    problems = build_benchmark_problems()
    rows: list[dict] = []

    for prob in problems:
        # Independent ODE continuum reference (uses analytical Hessian, 0 FD error)
        ode_ref = gelfand_yaglom_reference(
            prob.exact_hess_at_tau,
            beta=prob.beta,
            h_ref=prob.h_ref,
            mode=prob.config.mode,
            cosine_zero_modes=prob.config.cosine_zero_modes,
            sine_zero_modes=prob.config.sine_zero_modes,
            periodic_zero_modes=prob.config.periodic_zero_modes,
            n_segments=1024,
        )
        ln_ode_true = float(ode_ref["ln_abs_det_ratio"])

        for map_label, mapping in [("uniform", prob.uniform_mapping), ("chirped", prob.chirped_mapping)]:
            # 1. Proposed Adaptive Certified Hill Solver
            oracle_adapt = EnergyGradientOracle(prob.energy_grad_fn, dim=prob.dim)
            res_adapt = AdaptiveCertifiedHillSolver(prob.config).solve(
                oracle_adapt, prob.path_fn, mapping, prob.h_ref
            )

            # 2. Equal-Force-Budget Coarse Global Cosine/Fourier Spectral Interpolation
            m_equal = max(5, res_adapt.nodal_curvatures_evaluated)
            oracle_coarse = EnergyGradientOracle(prob.energy_grad_fn, dim=prob.dim)
            res_coarse = CoarseGlobalSpectralSolver(prob.config, num_nodes=m_equal).solve(
                oracle_coarse, prob.path_fn, mapping, prob.h_ref
            )

            # 3. Equal-Cap Uniform-Weight Adaptive Solver (no Green's-function resolvent leverage)
            cfg_unif_w = HillConfig(
                **{
                    **asdict(prob.config),
                    "max_nodal_evals": m_equal,
                }
            )
            oracle_uw = EnergyGradientOracle(prob.energy_grad_fn, dim=prob.dim)
            res_uw = UniformWeightAdaptiveSolver(cfg_unif_w).solve(
                oracle_uw, prob.path_fn, mapping, prob.h_ref
            )

            # 4. Standard Full-Grid Hill Baseline (dealiased 2*N_modes quadrature grid, plus minimal N_modes+1 count)
            oracle_full = EnergyGradientOracle(prob.energy_grad_fn, dim=prob.dim)
            res_full = FullGridHillSolver(prob.config).solve(
                oracle_full, prob.path_fn, mapping, prob.h_ref
            )
            minimal_colloc_nodes = (
                2 * prob.config.n_modes - 1
                if prob.config.mode == "full_periodic"
                else prob.config.n_modes + 1
            )
            minimal_colloc_forces = 4 * prob.dim * minimal_colloc_nodes

            err_vs_ode = abs(res_adapt.ln_abs_det_ratio - ln_ode_true)
            err_vs_full = abs(res_adapt.ln_abs_det_ratio - res_full.ln_abs_det_ratio)
            coarse_err_vs_ode = abs(res_coarse.ln_abs_det_ratio - ln_ode_true)
            uw_err_vs_ode = abs(res_uw.ln_abs_det_ratio - ln_ode_true)
            full_err_vs_ode = abs(res_full.ln_abs_det_ratio - ln_ode_true)

            rows.append(
                {
                    "problem": prob.name,
                    "dim": prob.dim,
                    "mode": prob.config.mode,
                    "mapping": map_label,
                    "beta": prob.beta,
                    "ln_det_ode_ref": ln_ode_true,
                    # Adaptive Certified results
                    "certified": res_adapt.certified,
                    "ln_det_adaptive": res_adapt.ln_abs_det_ratio,
                    "ln_det_raw_no_tail": res_adapt.ln_abs_det_raw,
                    "trace_tail_correction": res_adapt.trace_tail_correction,
                    "abs_err_vs_ode": err_vs_ode,
                    "abs_err_vs_full_hill": err_vs_full,
                    "certified_bound": res_adapt.error_bound,
                    "nodal_bound": res_adapt.nodal_error_bound,
                    "tail_bound": res_adapt.tail_error_bound,
                    "bound_holds_vs_ode": bool(err_vs_ode <= res_adapt.error_bound),
                    "bound_holds_vs_full": bool(err_vs_full <= res_adapt.error_bound),
                    "rho_1": res_adapt.rho_1,
                    "rho_2": res_adapt.rho_2,
                    "neg_index_adaptive": res_adapt.negative_mode_index,
                    "neg_index_expected": prob.config.expected_negative_modes,
                    "sep_mode_eig_adaptive": res_adapt.separation_mode_eig,
                    "sep_mode_eig_full": res_full.separation_mode_eig,
                    "nodal_evals_adaptive": res_adapt.nodal_curvatures_evaluated,
                    "forces_adaptive": res_adapt.force_evaluations,
                    "forces_minimal_colloc": minimal_colloc_forces,
                    "forces_dealiased_full": res_full.force_evaluations,
                    "speedup_vs_minimal_colloc": (
                        minimal_colloc_forces / res_adapt.force_evaluations
                        if res_adapt.force_evaluations
                        else float("inf")
                    ),
                    "speedup_vs_dealiased_full": (
                        res_full.force_evaluations / res_adapt.force_evaluations
                        if res_adapt.force_evaluations
                        else float("inf")
                    ),
                    "num_panels": res_adapt.num_panels,
                    "num_kink_panels": res_adapt.num_kink_panels,
                    "n_modes_used": res_adapt.n_modes_used,
                    # Equal-budget Coarse Global Spectral comparison
                    "forces_coarse_global": res_coarse.force_evaluations,
                    "abs_err_coarse_global": coarse_err_vs_ode,
                    "neg_index_coarse_global": res_coarse.negative_mode_index,
                    "sep_mode_eig_coarse": res_coarse.separation_mode_eig,
                    # Equal-budget Uniform-Weight Adaptive comparison
                    "forces_uniform_weight_adapt": res_uw.force_evaluations,
                    "abs_err_uniform_weight_adapt": uw_err_vs_ode,
                    "neg_index_uniform_weight_adapt": res_uw.negative_mode_index,
                    # Full-grid Hill accuracy check
                    "abs_err_full_hill_vs_ode": full_err_vs_ode,
                    "refusal_reason": res_adapt.refusal_reason.value if res_adapt.refusal_reason else None,
                }
            )

    refusals = run_refusal_benchmark_suite()
    summary = {"benchmarks": rows, "refusal_suite": refusals}
    if output_json is not None:
        def _json_default(obj):
            if isinstance(obj, np.generic):
                return obj.item()
            raise TypeError("Object of type %s is not JSON serializable" % type(obj).__name__)

        output_json.write_text(json.dumps(summary, indent=2, default=_json_default))
    return summary


def format_markdown_report(summary: dict) -> str:
    lines = []
    lines.append(
        "| Problem | d | Map | Cert | Forces (Adapt / MinGrid / Full2N) | Speedup (Min / 2N) | "
        "|Err vs ODE| | Cert Bound | Equal-Force Global Err (Idx) | n_- (Exp) | Sep Eig (Adapt / Ref) |"
    )
    lines.append(
        "|---|---:|---|:---:|---|---:|---:|---:|---|:---:|---|"
    )
    for r in summary["benchmarks"]:
        cert_str = "YES" if r["certified"] else f"NO ({r['refusal_reason']})"
        forces_str = f"{r['forces_adaptive']} / {r['forces_minimal_colloc']} / {r['forces_dealiased_full']}"
        sp_str = f"{r['speedup_vs_minimal_colloc']:.2f}x / {r['speedup_vs_dealiased_full']:.2f}x"
        glob_str = f"{r['abs_err_coarse_global']:.2e} ({r['neg_index_coarse_global']})"
        idx_str = f"{r['neg_index_adaptive']} ({r['neg_index_expected']})"
        sep_str = f"{r['sep_mode_eig_adaptive']:.3e} / {r['sep_mode_eig_full']:.3e}"
        lines.append(
            f"| `{r['problem']}` | {r['dim']} | {r['mapping']} | {cert_str} | {forces_str} | {sp_str} | "
            f"{r['abs_err_vs_ode']:.2e} | {r['certified_bound']:.2e} | {glob_str} | {idx_str} | {sep_str} |"
        )

    lines.append("\n### Adversarial Refusal Suite\n")
    lines.append("| Case | Certified | Triggered Refusal | Expected Refusal | Forces Used | Passed |")
    lines.append("|---|:---:|---|---|---:|:---:|")
    for rf in summary["refusal_suite"]:
        lines.append(
            f"| `{rf['case']}` | {rf['certified']} | `{rf['refusal_reason']}` | "
            f"`{rf['expected_reason']}` | {rf['force_evaluations']} | {'PASS' if rf['passed'] else 'FAIL'} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    out_path = Path(__file__).resolve().parent.parent / "benchmark_results.json"
    res = run_full_benchmark_suite(output_json=out_path)
    print(format_markdown_report(res))
