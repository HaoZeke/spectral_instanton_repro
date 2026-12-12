"""End-to-end adaptive certified Hill determinant solver, baselines, and ODE validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.integrate
import scipy.linalg

from .hill_operator import (
    SectorAnalysis,
    _assemble_potential_block,
    _continuum_trace_and_hs_norm_sq,
    analyze_hill_sector,
    build_panel_quadrature,
    evaluate_basis,
)
from .oracle import (
    EnergyGradientOracle,
    FiniteDifferenceHVP,
    NodalCurvatureEvaluator,
    RefusalError,
    RefusalReason,
)
from .reconstruction import AdaptiveLocalReconstructor
from .time_mapping import TimeMapping


@dataclass(frozen=True)
class HillConfig:
    mode: str = "cosine_sector"  # "cosine_sector" | "full_bounce" | "full_periodic"
    n_modes: int = 96
    max_n_modes: int = 256
    auto_expand_basis: bool = True
    ln_det_tol: float = 1.0e-3
    initial_panels: int = 2
    max_nodal_evals: int = 65
    min_panel_width: float = 1.0e-7
    cosine_zero_modes: int = 0
    sine_zero_modes: int = 1
    periodic_zero_modes: int = 1
    expected_negative_modes: int | None = None
    fd_step_size: float = 5.0e-4
    fd_symmetry_tol: float = 1.0e-5
    sixth_deriv_bound: float = 1.0e4


@dataclass
class HillResult:
    certified: bool
    ln_abs_det_ratio: float
    ln_abs_det_raw: float
    trace_tail_correction: float
    error_bound: float
    nodal_error_bound: float
    tail_error_bound: float
    rho_1: float
    rho_2: float
    negative_mode_index: int
    index_certified: bool
    separation_mode_eig: float
    min_nonzero_abs_eig: float
    nodal_curvatures_evaluated: int
    hvp_evaluations: int
    force_evaluations: int
    n_modes_used: int
    num_panels: int
    num_kink_panels: int
    refusal_reason: RefusalReason | None = None
    refusal_message: str | None = None
    sectors: dict[str, SectorAnalysis] = field(default_factory=dict)


def _combine_sectors(
    sectors: dict[str, SectorAnalysis],
    evaluator: NodalCurvatureEvaluator,
    reconstructor: AdaptiveLocalReconstructor,
    n_modes_used: int,
) -> HillResult:
    ln_raw = sum(s.ln_abs_det_raw for s in sectors.values())
    tail_corr = sum(s.trace_tail_correction for s in sectors.values())
    ln_corr = sum(s.ln_abs_det_corrected for s in sectors.values())
    nodal_bd = sum(s.nodal_ln_det_bound for s in sectors.values())
    tail_bd = sum(s.tail_ln_det_bound for s in sectors.values())
    tot_bd = nodal_bd + tail_bd
    rho1 = sum(s.rho_1 for s in sectors.values())
    rho2 = max(s.rho_2 for s in sectors.values())
    neg_idx = sum(s.negative_mode_index for s in sectors.values())
    idx_cert = all(s.index_certified for s in sectors.values())
    min_eig = min(s.min_nonzero_abs_eig for s in sectors.values())
    # Report the signed eigenvalue with smallest magnitude across retained spectra
    sep_sector = min(sectors.values(), key=lambda s: abs(s.separation_mode_eig))
    sep_eig = sep_sector.separation_mode_eig

    return HillResult(
        certified=idx_cert and np.isfinite(tot_bd),
        ln_abs_det_ratio=float(ln_corr),
        ln_abs_det_raw=float(ln_raw),
        trace_tail_correction=float(tail_corr),
        error_bound=float(tot_bd),
        nodal_error_bound=float(nodal_bd),
        tail_error_bound=float(tail_bd),
        rho_1=float(rho1),
        rho_2=float(rho2),
        negative_mode_index=int(neg_idx),
        index_certified=bool(idx_cert),
        separation_mode_eig=float(sep_eig),
        min_nonzero_abs_eig=float(min_eig),
        nodal_curvatures_evaluated=evaluator.num_unique_nodes,
        hvp_evaluations=evaluator.fd_hvp.hvp_calls,
        force_evaluations=evaluator.fd_hvp.oracle.force_calls,
        n_modes_used=int(n_modes_used),
        num_panels=len(reconstructor.panels),
        num_kink_panels=sum(1 for p in reconstructor.panels if p.is_kink),
        sectors=sectors,
    )


class AdaptiveCertifiedHillSolver:
    """Adaptive local reconstruction + Green's-function leverage + operator/tail certification."""

    def __init__(self, config: HillConfig, uniform_weights: bool = False):
        self.config = config
        self.uniform_weights = bool(uniform_weights)

    def _evaluate_active_sectors(
        self,
        reconstructor: AdaptiveLocalReconstructor,
        mapping: TimeMapping,
        h_ref: np.ndarray,
        n_modes: int,
        compute_continuum_tail: bool = True,
    ) -> dict[str, SectorAnalysis]:
        cfg = self.config
        if cfg.mode == "cosine_sector":
            return {
                "cosine": analyze_hill_sector(
                    reconstructor,
                    mapping,
                    h_ref,
                    n_modes=n_modes,
                    sector="cosine",
                    deflate_zero_modes=cfg.cosine_zero_modes,
                    uniform_panel_weights=self.uniform_weights,
                    compute_continuum_tail=compute_continuum_tail,
                )
            }
        if cfg.mode == "full_bounce":
            return {
                "cosine": analyze_hill_sector(
                    reconstructor,
                    mapping,
                    h_ref,
                    n_modes=n_modes,
                    sector="cosine",
                    deflate_zero_modes=cfg.cosine_zero_modes,
                    uniform_panel_weights=self.uniform_weights,
                    compute_continuum_tail=compute_continuum_tail,
                ),
                "sine": analyze_hill_sector(
                    reconstructor,
                    mapping,
                    h_ref,
                    n_modes=n_modes,
                    sector="sine",
                    deflate_zero_modes=cfg.sine_zero_modes,
                    uniform_panel_weights=self.uniform_weights,
                    compute_continuum_tail=compute_continuum_tail,
                ),
            }
        if cfg.mode == "full_periodic":
            return {
                "periodic": analyze_hill_sector(
                    reconstructor,
                    mapping,
                    h_ref,
                    n_modes=n_modes,
                    sector="periodic",
                    deflate_zero_modes=cfg.periodic_zero_modes,
                    uniform_panel_weights=self.uniform_weights,
                    compute_continuum_tail=compute_continuum_tail,
                )
            }
        raise ValueError(f"Unsupported solver mode '{cfg.mode}'.")

    def solve(
        self,
        oracle: EnergyGradientOracle,
        path_fn: Callable[[float], np.ndarray],
        mapping: TimeMapping,
        h_ref: np.ndarray,
        raise_on_refusal: bool = False,
    ) -> HillResult:
        cfg = self.config
        oracle.reset_counter()
        fd_hvp = FiniteDifferenceHVP(
            oracle=oracle,
            step_size=cfg.fd_step_size,
            symmetry_tol=cfg.fd_symmetry_tol,
            sixth_deriv_bound=cfg.sixth_deriv_bound,
        )
        evaluator = NodalCurvatureEvaluator(
            path_fn=path_fn,
            tau_fn=mapping.tau,
            fd_hvp=fd_hvp,
            periodic_2pi=(mapping.domain == "full_periodic"),
        )

        try:
            mapping.validate()
            expected_domain = "full_periodic" if cfg.mode == "full_periodic" else "half_period"
            if mapping.domain != expected_domain:
                raise RefusalError(
                    RefusalReason.INVALID_TIME_MAPPING,
                    f"Mode '{cfg.mode}' requires mapping domain '{expected_domain}', got '{mapping.domain}'.",
                )

            reconstructor = AdaptiveLocalReconstructor(
                evaluator=evaluator,
                u_max=mapping.u_max,
                domain=mapping.domain,
                initial_panels=cfg.initial_panels,
                min_panel_width=cfg.min_panel_width,
            )

            n_modes = cfg.n_modes
            while True:
                sectors = self._evaluate_active_sectors(
                    reconstructor, mapping, h_ref, n_modes, compute_continuum_tail=False
                )
                res = _combine_sectors(sectors, evaluator, reconstructor, n_modes)

                if res.index_certified and res.nodal_error_bound <= 0.90 * cfg.ln_det_tol:
                    # Nodal curvature error meets tolerance: now compute exact continuum tail & certify!
                    sectors = self._evaluate_active_sectors(
                        reconstructor, mapping, h_ref, n_modes, compute_continuum_tail=True
                    )
                    res = _combine_sectors(sectors, evaluator, reconstructor, n_modes)
                    while (
                        cfg.auto_expand_basis
                        and res.tail_error_bound > 0.25 * cfg.ln_det_tol
                        and n_modes < cfg.max_n_modes
                    ):
                        n_modes = min(cfg.max_n_modes, 2 * n_modes)
                        sectors = self._evaluate_active_sectors(
                            reconstructor, mapping, h_ref, n_modes, compute_continuum_tail=True
                        )
                        res = _combine_sectors(sectors, evaluator, reconstructor, n_modes)

                if res.index_certified and res.tail_error_bound > 0.0 and res.error_bound <= cfg.ln_det_tol:
                    if (
                        cfg.expected_negative_modes is not None
                        and res.negative_mode_index != cfg.expected_negative_modes
                    ):
                        raise RefusalError(
                            RefusalReason.INVALID_INSTANTON_MORSE_INDEX,
                            (
                                f"Certified negative-mode index is {res.negative_mode_index}, expected "
                                f"{cfg.expected_negative_modes} for a valid instanton saddle."
                            ),
                            diagnostics={"negative_mode_index": res.negative_mode_index},
                        )
                    res.certified = True
                    return res

                # Each dyadic panel bisection adds strictly 4 new unique nodal curvature evaluations!
                if evaluator.num_unique_nodes + 4 > cfg.max_nodal_evals:
                    sectors = self._evaluate_active_sectors(
                        reconstructor, mapping, h_ref, n_modes, compute_continuum_tail=True
                    )
                    res = _combine_sectors(sectors, evaluator, reconstructor, n_modes)
                    if res.index_certified and res.error_bound <= cfg.ln_det_tol:
                        if (
                            cfg.expected_negative_modes is not None
                            and res.negative_mode_index != cfg.expected_negative_modes
                        ):
                            raise RefusalError(
                                RefusalReason.INVALID_INSTANTON_MORSE_INDEX,
                                (
                                    f"Certified negative-mode index is {res.negative_mode_index}, expected "
                                    f"{cfg.expected_negative_modes} for a valid instanton saddle."
                                ),
                                diagnostics={"negative_mode_index": res.negative_mode_index},
                            )
                        res.certified = True
                        return res
                    if not res.index_certified:
                        raise RefusalError(
                            RefusalReason.UNRESOLVED_MORSE_INDEX_OR_NEAR_ZERO_MODE,
                            (
                                f"Relative operator norm rho_2={res.rho_2:.3e} >= 1 at nodal budget "
                                f"{evaluator.num_unique_nodes}/{cfg.max_nodal_evals}; cannot certify Morse index "
                                f"or sign of near-zero separation mode ({res.separation_mode_eig:.3e})."
                            ),
                            diagnostics={"rho_2": res.rho_2, "separation_mode_eig": res.separation_mode_eig},
                        )
                    if (
                        cfg.expected_negative_modes is not None
                        and res.negative_mode_index != cfg.expected_negative_modes
                    ):
                        raise RefusalError(
                            RefusalReason.INVALID_INSTANTON_MORSE_INDEX,
                            (
                                f"Certified negative-mode index is {res.negative_mode_index}, expected "
                                f"{cfg.expected_negative_modes}."
                            ),
                        )
                    raise RefusalError(
                        RefusalReason.TOLERANCE_NOT_CERTIFIED_WITHIN_BUDGET,
                        (
                            f"Certified bound {res.error_bound:.3e} exceeds requested tolerance "
                            f"{cfg.ln_det_tol:.3e} at budget {evaluator.num_unique_nodes}/{cfg.max_nodal_evals} nodes."
                        ),
                        diagnostics={"error_bound": res.error_bound, "ln_det_tol": cfg.ln_det_tol},
                    )

                # Sum panel priorities across active sectors and bisect the highest-leverage panel
                combined_panel_scores = sum(s.panel_contributions for s in sectors.values())
                order = np.argsort(combined_panel_scores)[::-1]
                bisected = False
                for idx in order:
                    if reconstructor.bisect_panel(int(idx)):
                        bisected = True
                        break
                if not bisected:
                    if not res.index_certified:
                        raise RefusalError(
                            RefusalReason.UNRESOLVED_MORSE_INDEX_OR_NEAR_ZERO_MODE,
                            f"Reached min_panel_width={cfg.min_panel_width:.1e} with rho_2={res.rho_2:.3e} >= 1.",
                        )
                    raise RefusalError(
                        RefusalReason.TOLERANCE_NOT_CERTIFIED_WITHIN_BUDGET,
                        f"Reached min_panel_width={cfg.min_panel_width:.1e} with bound {res.error_bound:.3e} > {cfg.ln_det_tol:.3e}.",
                    )

        except RefusalError as exc:
            if raise_on_refusal:
                raise
            # Return partial diagnostics if reconstructor already exists, otherwise empty failed result
            if "reconstructor" in locals() and len(reconstructor.panels) > 0:
                sectors = self._evaluate_active_sectors(reconstructor, mapping, h_ref, cfg.n_modes)
                partial = _combine_sectors(sectors, evaluator, reconstructor, cfg.n_modes)
                partial.certified = False
                partial.refusal_reason = exc.reason
                partial.refusal_message = exc.message
                return partial
            return HillResult(
                certified=False,
                ln_abs_det_ratio=float("nan"),
                ln_abs_det_raw=float("nan"),
                trace_tail_correction=float("nan"),
                error_bound=float("inf"),
                nodal_error_bound=float("inf"),
                tail_error_bound=float("inf"),
                rho_1=float("inf"),
                rho_2=float("inf"),
                negative_mode_index=-1,
                index_certified=False,
                separation_mode_eig=float("nan"),
                min_nonzero_abs_eig=float("nan"),
                nodal_curvatures_evaluated=evaluator.num_unique_nodes,
                hvp_evaluations=fd_hvp.hvp_calls,
                force_evaluations=oracle.force_calls,
                n_modes_used=cfg.n_modes,
                num_panels=0,
                num_kink_panels=0,
                refusal_reason=exc.reason,
                refusal_message=exc.message,
            )


class UniformWeightAdaptiveSolver(AdaptiveCertifiedHillSolver):
    """Baseline adaptive local solver WITHOUT Green's-function resolvent weighting."""

    def __init__(self, config: HillConfig):
        super().__init__(config=config, uniform_weights=True)


def _solve_from_interpolated_curvature(
    eval_h_fn: Callable[[np.ndarray], np.ndarray],
    mapping: TimeMapping,
    h_ref: np.ndarray,
    config: HillConfig,
    nodal_evals: int,
    hvp_calls: int,
    force_calls: int,
) -> HillResult:
    """Assemble Hill sectors from an uncertified curvature interpolant (for baselines)."""
    n_modes = config.n_modes
    d = h_ref.shape[0]
    eye_d = np.eye(d, dtype=np.float64)

    # Dense composite Gauss-Legendre rule on 32 uniform intervals for baseline assembly
    n_seg = 32
    edges = np.linspace(0.0, mapping.u_max, n_seg + 1)
    sub_edges = [(float(edges[i]), float(edges[i + 1])) for i in range(n_seg)]
    from numpy.polynomial.legendre import leggauss

    q_ord = max(16, int(np.ceil(2.5 * n_modes / n_seg)) + 8)
    xi_g, w_g = leggauss(q_ord)
    u_list, wu_list = [], []
    for a_s, b_s in sub_edges:
        half = 0.5 * (b_s - a_s)
        mid = 0.5 * (a_s + b_s)
        u_list.append(mid + half * xi_g)
        wu_list.append(half * w_g)
    u_q = np.concatenate(u_list)
    wu_q = np.concatenate(wu_list)
    jac_q = np.asarray(mapping.jacobian(u_q), dtype=np.float64)
    wtau_q = wu_q * jac_q
    h_q = eval_h_fn(u_q)

    active = (
        [("cosine", config.cosine_zero_modes)]
        if config.mode == "cosine_sector"
        else [("cosine", config.cosine_zero_modes), ("sine", config.sine_zero_modes)]
        if config.mode == "full_bounce"
        else [("periodic", config.periodic_zero_modes)]
    )

    ln_raw_tot = 0.0
    tail_corr_tot = 0.0
    neg_tot = 0
    min_abs = float("inf")
    sep_eig = float("inf")

    for sector, n_zero in active:
        phi, dphi = evaluate_basis(u_q, n_modes=n_modes, sector=sector)
        m_basis = phi.shape[1]
        m_scalar = 0.5 * ((phi.T * wtau_q[None, :]) @ phi + ((phi.T * wtau_q[None, :]) @ phi).T)
        k_scalar = 0.5 * ((dphi.T * (wu_q / jac_q)[None, :]) @ dphi + ((dphi.T * (wu_q / jac_q)[None, :]) @ dphi).T)
        eig_ms, u_ms = scipy.linalg.eigh(m_scalar)
        inv_sqrt_ms = (u_ms * (1.0 / np.sqrt(eig_ms))[None, :]) @ u_ms.T
        k_tilde = 0.5 * (inv_sqrt_ms @ k_scalar @ inv_sqrt_ms + (inv_sqrt_ms @ k_scalar @ inv_sqrt_ms).T)
        eig_kt, u_kt = scipy.linalg.eigh(k_tilde)
        h_ref_sym = 0.5 * (h_ref + h_ref.T)
        eig_h0, u_h0 = scipy.linalg.eigh(h_ref_sym)
        eig_ref_grid = eig_kt[:, None] + eig_h0[None, :]
        eigs_ref = eig_ref_grid.ravel()

        v_mat = _assemble_potential_block(phi, wtau_q, h_q)
        v_tilde_4d = np.einsum(
            "kp,paqb,ql->kalb",
            inv_sqrt_ms,
            v_mat.reshape(m_basis, d, m_basis, d),
            inv_sqrt_ms,
            optimize=True,
        )
        l_4d = v_tilde_4d.copy()
        idx_d = np.arange(d)
        l_4d[:, idx_d, :, idx_d] += k_tilde[None, :, :]
        l_mat = l_4d.reshape(m_basis * d, m_basis * d)
        l_mat = 0.5 * (l_mat + l_mat.T)

        eigs = scipy.linalg.eigvalsh(l_mat)
        if n_zero > 0:
            kept = np.delete(eigs, np.argsort(np.abs(eigs))[:n_zero])
        else:
            kept = eigs

        neg_tot += int(np.sum(kept < 0.0))
        abs_k = np.abs(kept)
        min_abs = min(min_abs, float(np.min(abs_k)))
        cand_sep = float(kept[int(np.argmin(abs_k))])
        if abs(cand_sep) < abs(sep_eig):
            sep_eig = cand_sep
        ln_raw_tot += float(np.sum(np.log(abs_k)) - np.sum(np.log(eigs_ref)))

        # Trace of L_ref^{-1/2} (v_tilde - I_M (x) H_ref) L_ref^{-1/2} without any large eigh!
        dv_4d = v_tilde_4d.copy()
        idx_m = np.arange(m_basis)
        dv_4d[idx_m, :, idx_m, :] -= h_ref_sym[None, :, :]
        diag_rot = np.einsum("pm,ia,piqj,qm,ja->ma", u_kt, u_h0, dv_4d, u_kt, u_h0, optimize=True)
        tr_tn = float(np.sum(diag_rot / eig_ref_grid))
        tr_cont, _ = _continuum_trace_and_hs_norm_sq(
            lambda u_in: (eval_h_fn(u_in), np.zeros_like(u_in)),
            sub_edges,
            mapping,
            h_ref,
            sector=sector,
        )
        tail_corr_tot += tr_cont - tr_tn

    return HillResult(
        certified=False,
        ln_abs_det_ratio=float(ln_raw_tot + tail_corr_tot),
        ln_abs_det_raw=float(ln_raw_tot),
        trace_tail_correction=float(tail_corr_tot),
        error_bound=float("nan"),
        nodal_error_bound=float("nan"),
        tail_error_bound=float("nan"),
        rho_1=float("nan"),
        rho_2=float("nan"),
        negative_mode_index=neg_tot,
        index_certified=False,
        separation_mode_eig=sep_eig,
        min_nonzero_abs_eig=min_abs,
        nodal_curvatures_evaluated=nodal_evals,
        hvp_evaluations=hvp_calls,
        force_evaluations=force_calls,
        n_modes_used=n_modes,
        num_panels=0,
        num_kink_panels=0,
    )


class CoarseGlobalSpectralSolver:
    """Baseline: global cosine (DCT-I) or Fourier interpolation from M nodal Hessians."""

    def __init__(self, config: HillConfig, num_nodes: int):
        self.config = config
        self.num_nodes = int(num_nodes)

    def solve(
        self,
        oracle: EnergyGradientOracle,
        path_fn: Callable[[float], np.ndarray],
        mapping: TimeMapping,
        h_ref: np.ndarray,
    ) -> HillResult:
        oracle.reset_counter()
        mapping.validate()
        fd_hvp = FiniteDifferenceHVP(
            oracle=oracle,
            step_size=self.config.fd_step_size,
            symmetry_tol=self.config.fd_symmetry_tol,
            sixth_deriv_bound=self.config.sixth_deriv_bound,
        )
        evaluator = NodalCurvatureEvaluator(
            path_fn=path_fn,
            tau_fn=mapping.tau,
            fd_hvp=fd_hvp,
            periodic_2pi=(mapping.domain == "full_periodic"),
        )
        d = h_ref.shape[0]
        m = self.num_nodes

        if mapping.domain == "half_period":
            # M-node Clenshaw-Curtis / DCT-I cosine grid on [0, pi]
            u_nodes = np.linspace(0.0, np.pi, m)
            h_nodes = np.stack([evaluator.evaluate(float(u)).hessian for u in u_nodes], axis=0)  # (M, d, d)
            w_cc = np.ones(m, dtype=np.float64)
            w_cc[0] = 0.5
            w_cc[-1] = 0.5
            k_vec = np.arange(m, dtype=np.float64)
            cos_mat = np.cos(np.outer(k_vec, u_nodes))
            coeffs = (2.0 / (m - 1)) * np.einsum("ku,u,uab->kab", cos_mat, w_cc, h_nodes)
            coeffs[0] *= 0.5
            coeffs[-1] *= 0.5

            def eval_fn(u_in: np.ndarray) -> np.ndarray:
                c_eval = np.cos(np.outer(u_in, k_vec))
                out = np.einsum("qk,kab->qab", c_eval, coeffs, optimize=True)
                return 0.5 * (out + np.swapaxes(out, 1, 2))

        else:
            u_nodes = (2.0 * np.pi / m) * np.arange(m, dtype=np.float64)
            h_nodes = np.stack([evaluator.evaluate(float(u)).hessian for u in u_nodes], axis=0)
            fft_c = np.fft.rfft(h_nodes, axis=0) / m
            freqs = np.arange(fft_c.shape[0], dtype=np.float64)

            def eval_fn(u_in: np.ndarray) -> np.ndarray:
                phase = np.exp(1j * np.outer(u_in, freqs))
                # Reconstruct real trigonometric interpolant
                mult = np.full(fft_c.shape[0], 2.0, dtype=np.float64)
                mult[0] = 1.0
                if m % 2 == 0:
                    mult[-1] = 1.0
                out = np.real(np.einsum("qk,k,kab->qab", phase, mult, fft_c, optimize=True))
                return 0.5 * (out + np.swapaxes(out, 1, 2)).reshape(u_in.shape[0], d, d)

        return _solve_from_interpolated_curvature(
            eval_fn,
            mapping,
            h_ref,
            self.config,
            nodal_evals=evaluator.num_unique_nodes,
            hvp_calls=fd_hvp.hvp_calls,
            force_calls=oracle.force_calls,
        )


class FullGridHillSolver(CoarseGlobalSpectralSolver):
    """Standard full-grid Hill baseline evaluating H(u_j) at all N_q = 2*N_modes quadrature nodes."""

    def __init__(self, config: HillConfig, quadrature_nodes: int | None = None):
        if quadrature_nodes is None:
            quadrature_nodes = (
                2 * config.n_modes if config.mode == "full_periodic" else (2 * config.n_modes + 1)
            )
        super().__init__(config=config, num_nodes=quadrature_nodes)


def gelfand_yaglom_reference(
    exact_hessian_fn: Callable[[float], np.ndarray],
    beta: float,
    h_ref: np.ndarray,
    mode: str = "cosine_sector",
    cosine_zero_modes: int = 0,
    sine_zero_modes: int = 1,
    periodic_zero_modes: int = 1,
    n_segments: int = 64,
) -> dict[str, float | int]:
    """Overflow- and conjugate-pole-free QR-rescaled Gel'fand-Yaglom / monodromy reference."""
    d = h_ref.shape[0]
    eye_d = np.eye(d, dtype=np.float64)
    eig_h0, _ = scipy.linalg.eigh(h_ref)
    omegas = np.sqrt(eig_h0)

    def _shoot_half_period(sector: str, shift: float = 0.0) -> tuple[float, int]:
        tau_edges = np.linspace(0.0, 0.5 * beta, n_segments + 1)
        if sector == "cosine":
            z = np.vstack([eye_d, np.zeros((d, d), dtype=np.float64)])
        else:
            z = np.vstack([np.zeros((d, d), dtype=np.float64), eye_d])

        log_scale = 0.0
        sign_acc = 1
        for s_idx in range(n_segments):
            t0, t1 = float(tau_edges[s_idx]), float(tau_edges[s_idx + 1])

            def rhs(tau: float, flat_z: np.ndarray) -> np.ndarray:
                mat = flat_z.reshape(2 * d, d)
                y = mat[:d]
                dy = mat[d:]
                h_t = exact_hessian_fn(tau) + shift * eye_d
                return np.vstack([dy, h_t @ y]).ravel()

            sol = scipy.integrate.solve_ivp(
                rhs,
                (t0, t1),
                z.ravel(),
                method="DOP853",
                rtol=1.0e-12,
                atol=1.0e-14,
            )
            z_end = sol.y[:, -1].reshape(2 * d, d)
            q_mat, r_mat = np.linalg.qr(z_end, mode="reduced")
            diag_r = np.diag(r_mat)
            signs = np.where(diag_r >= 0.0, 1.0, -1.0)
            q_mat = q_mat * signs[None, :]
            r_pos = np.abs(diag_r)
            log_scale += float(np.sum(np.log(r_pos)))
            z = q_mat

        boundary_block = z[d:] if sector == "cosine" else z[:d]
        sign_b, logdet_b = np.linalg.slogdet(boundary_block)
        ln_num = log_scale + float(logdet_b)

        # Analytical reference log-determinant for H_ref:
        # Cosine: det(sqrt(H_0) sinh(sqrt(H_0) beta / 2))
        # Sine:   det(H_0^{-1/2} sinh(sqrt(H_0) beta / 2))
        ln_ref = 0.0
        for om in omegas:
            # log(sinh(x)) = x + log(1 - e^{-2x}) - log(2)
            x = 0.5 * beta * float(om)
            log_sinh = x + float(np.log1p(-np.exp(-2.0 * x))) - float(np.log(2.0))
            if sector == "cosine":
                ln_ref += float(np.log(om)) + log_sinh
            else:
                ln_ref += -float(np.log(om)) + log_sinh

        return ln_num - ln_ref, int(round(sign_b * sign_acc))

    def _deflated_half_period(sector: str, n_zero: int) -> float:
        if n_zero == 0:
            val, _ = _shoot_half_period(sector, shift=0.0)
            return val
        if n_zero == 1:
            # Richardson-extrapolated derivative d/d(eps) det(L + eps I)|_{eps=0}
            eps1 = 1.0e-6
            eps2 = 2.0e-6
            v1, s1 = _shoot_half_period(sector, shift=eps1)
            v2, s2 = _shoot_half_period(sector, shift=eps2)
            # det(L + eps I)/det(L_0) = c_1 * eps + c_2 * eps^2 + O(eps^3)
            # In log-space factoring out exp(v1):
            # c_1 = [4 * (s1 * exp(v1)/eps1) - (s2 * exp(v2)/eps2)] / 3 in rescaled coordinates
            v_base = v1 - float(np.log(eps1))
            r1 = s1 * 1.0
            r2 = s2 * float(np.exp((v2 - np.log(eps2)) - v_base))
            corr = abs((4.0 * r1 - r2) / 3.0)
            return v_base + float(np.log(corr))
        raise ValueError("ODE reference currently supports 0 or 1 exact zero modes per sector.")

    if mode == "cosine_sector":
        ln_c = _deflated_half_period("cosine", cosine_zero_modes)
        return {"ln_abs_det_ratio": ln_c}

    if mode == "full_bounce":
        ln_c = _deflated_half_period("cosine", cosine_zero_modes)
        ln_s = _deflated_half_period("sine", sine_zero_modes)
        return {"ln_abs_det_ratio": ln_c + ln_s, "ln_cosine": ln_c, "ln_sine": ln_s}

    if mode == "full_periodic":
        # Stabilized cyclic segment transfer-matrix determinant on [0, beta]
        def _periodic_det(shift: float = 0.0) -> tuple[float, float]:
            tau_edges = np.linspace(0.0, beta, n_segments + 1)
            dim2 = 2 * d
            big_n = n_segments * dim2
            cyclic = np.zeros((big_n, big_n), dtype=np.float64)
            eye2 = np.eye(dim2, dtype=np.float64)

            for s_idx in range(n_segments):
                t0, t1 = float(tau_edges[s_idx]), float(tau_edges[s_idx + 1])

                def rhs_mat(tau: float, flat_m: np.ndarray) -> np.ndarray:
                    m_cur = flat_m.reshape(dim2, dim2)
                    h_t = exact_hessian_fn(tau) + shift * eye_d
                    top = m_cur[d:]
                    bot = h_t @ m_cur[:d]
                    return np.vstack([top, bot]).ravel()

                sol = scipy.integrate.solve_ivp(
                    rhs_mat,
                    (t0, t1),
                    eye2.ravel(),
                    method="DOP853",
                    rtol=1.0e-12,
                    atol=1.0e-14,
                )
                t_seg = sol.y[:, -1].reshape(dim2, dim2)
                r0 = s_idx * dim2
                c_next = ((s_idx + 1) % n_segments) * dim2
                cyclic[r0 : r0 + dim2, r0 : r0 + dim2] = -t_seg
                cyclic[r0 : r0 + dim2, c_next : c_next + dim2] = eye2

            sgn, logdet_cyc = np.linalg.slogdet(cyclic)
            # det_0 = prod_a 4 sinh^2(beta * omega_a / 2)
            ln_ref = 0.0
            for om in omegas:
                x = 0.5 * beta * float(om)
                ln_ref += 2.0 * (x + float(np.log1p(-np.exp(-2.0 * x))))
            return float(logdet_cyc - ln_ref), float(sgn)

        if periodic_zero_modes == 0:
            val, _ = _periodic_det(0.0)
            return {"ln_abs_det_ratio": val}
        if periodic_zero_modes == 1:
            eps1, eps2 = 1.0e-6, 2.0e-6
            v1, s1 = _periodic_det(eps1)
            v2, s2 = _periodic_det(eps2)
            v_base = v1 - float(np.log(eps1))
            r1 = s1 * 1.0
            r2 = s2 * float(np.exp((v2 - np.log(eps2)) - v_base))
            return {"ln_abs_det_ratio": v_base + float(np.log(abs((4.0 * r1 - r2) / 3.0)))}
        raise ValueError("Periodic ODE reference supports 0 or 1 zero modes.")

    raise ValueError(f"Unsupported mode '{mode}'.")
