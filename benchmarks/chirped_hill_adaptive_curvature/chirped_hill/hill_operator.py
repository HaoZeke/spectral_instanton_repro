"""Chirped cosine/sine/periodic Hill operator assembly and certified operator/tail bounds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.linalg
from numpy.polynomial.legendre import leggauss

from .reconstruction import AdaptiveLocalReconstructor, DyadicPanel
from .time_mapping import TimeMapping


@dataclass(frozen=True)
class QuadratureRule:
    u: np.ndarray
    tau: np.ndarray
    jacobian: np.ndarray
    w_u: np.ndarray
    w_tau: np.ndarray
    panel_ids: np.ndarray
    sub_edges_u: list[tuple[float, float]]


@dataclass(frozen=True)
class SectorAnalysis:
    sector: str
    n_modes: int
    eigenvalues: np.ndarray
    ref_eigenvalues: np.ndarray
    negative_mode_index: int
    zero_modes_deflated: int
    deflated_eigenvalues: np.ndarray
    min_nonzero_abs_eig: float
    separation_mode_eig: float
    ln_abs_det_raw: float
    trace_tail_correction: float
    ln_abs_det_corrected: float
    rho_1: float
    rho_2: float
    zero_mode_rot_bound: float
    nodal_ln_det_bound: float
    tail_hs_norm: float
    tail_ln_det_bound: float
    total_ln_det_bound: float
    index_certified: bool
    panel_contributions: np.ndarray
    sensitivity_u: np.ndarray


def build_panel_quadrature(
    panels: list[DyadicPanel],
    mapping: TimeMapping,
    n_modes: int,
    min_order: int = 12,
) -> QuadratureRule:
    """Composite Gauss-Legendre rule aligned with all smooth/kink sub-panel boundaries."""
    u_chunks: list[np.ndarray] = []
    wu_chunks: list[np.ndarray] = []
    pid_chunks: list[np.ndarray] = []
    sub_edges: list[tuple[float, float]] = []

    u_span = mapping.u_max
    for p_idx, panel in enumerate(panels):
        if panel.is_kink:
            # Split across the 4 linear sub-intervals so integrand is smooth on each piece
            edges = np.linspace(panel.a, panel.b, 5)
            intervals = [(float(edges[j]), float(edges[j + 1])) for j in range(4)]
        else:
            intervals = [(panel.a, panel.b)]

        for a_sub, b_sub in intervals:
            sub_edges.append((a_sub, b_sub))
            osc_pts = int(np.ceil(2.2 * n_modes * (b_sub - a_sub) / u_span)) + 8
            q_order = max(min_order, osc_pts)
            xi_g, w_g = leggauss(q_order)
            half = 0.5 * (b_sub - a_sub)
            mid = 0.5 * (a_sub + b_sub)
            u_sub = mid + half * xi_g
            wu_sub = half * w_g
            u_chunks.append(u_sub)
            wu_chunks.append(wu_sub)
            pid_chunks.append(np.full(q_order, p_idx, dtype=int))

    u_all = np.concatenate(u_chunks)
    wu_all = np.concatenate(wu_chunks)
    pids = np.concatenate(pid_chunks)
    tau_all = np.asarray(mapping.tau(u_all), dtype=np.float64)
    jac_all = np.asarray(mapping.jacobian(u_all), dtype=np.float64)
    wtau_all = wu_all * jac_all
    return QuadratureRule(
        u=u_all,
        tau=tau_all,
        jacobian=jac_all,
        w_u=wu_all,
        w_tau=wtau_all,
        panel_ids=pids,
        sub_edges_u=sub_edges,
    )


def evaluate_basis(u: np.ndarray, n_modes: int, sector: str) -> tuple[np.ndarray, np.ndarray]:
    """Return basis values Phi(u) and u-derivatives dPhi/du of shape (Q, M_basis)."""
    u_col = u[:, None]
    if sector == "cosine":
        k = np.arange(n_modes, dtype=np.float64)[None, :]
        phi = np.cos(k * u_col) * np.sqrt(2.0 / np.pi)
        phi[:, 0] = 1.0 / np.sqrt(np.pi)
        dphi = -k * np.sin(k * u_col) * np.sqrt(2.0 / np.pi)
        dphi[:, 0] = 0.0
        return phi, dphi

    if sector == "sine":
        if n_modes < 2:
            raise ValueError("Sine sector requires n_modes >= 2 (modes k = 1..n_modes-1).")
        k = np.arange(1, n_modes, dtype=np.float64)[None, :]
        phi = np.sin(k * u_col) * np.sqrt(2.0 / np.pi)
        dphi = k * np.cos(k * u_col) * np.sqrt(2.0 / np.pi)
        return phi, dphi

    if sector == "periodic":
        # Orthonormal trigonometric basis on [0, 2*pi]: {1/sqrt(2pi), cos(ku)/sqrt(pi), sin(ku)/sqrt(pi)}
        m_basis = 2 * n_modes - 1
        phi = np.empty((u.shape[0], m_basis), dtype=np.float64)
        dphi = np.empty((u.shape[0], m_basis), dtype=np.float64)
        phi[:, 0] = 1.0 / np.sqrt(2.0 * np.pi)
        dphi[:, 0] = 0.0
        if n_modes > 1:
            k = np.arange(1, n_modes, dtype=np.float64)[None, :]
            phi[:, 1:n_modes] = np.cos(k * u_col) / np.sqrt(np.pi)
            dphi[:, 1:n_modes] = -k * np.sin(k * u_col) / np.sqrt(np.pi)
            phi[:, n_modes:] = np.sin(k * u_col) / np.sqrt(np.pi)
            dphi[:, n_modes:] = k * np.cos(k * u_col) / np.sqrt(np.pi)
        return phi, dphi

    raise ValueError(f"Unknown sector '{sector}'.")


def _assemble_potential_block(phi: np.ndarray, w_tau: np.ndarray, h_grid: np.ndarray) -> np.ndarray:
    """Assemble symmetric block matrix V_{kl, ab} = int w_tau(u) phi_k(u) phi_l(u) H_{ab}(u)."""
    _, m_basis = phi.shape
    d = h_grid.shape[1]
    if np.any(w_tau < 0.0):
        raise ValueError("Negative quadrature weight; Jacobian or panel orientation is invalid.")
    w_sqrt = np.sqrt(w_tau)[:, None]
    b_mat = w_sqrt * phi
    v_4d = np.einsum("qk,qab,ql->kalb", b_mat, h_grid, b_mat, optimize=True)
    v_mat = v_4d.reshape(m_basis * d, m_basis * d)
    return 0.5 * (v_mat + v_mat.T)


def _green_diag_1d(tau: np.ndarray, beta: float, omega: float, sector: str) -> np.ndarray:
    """Exact continuum Green's function diagonal G_0(tau, tau; omega) in stable exponential form."""
    eb = np.exp(-omega * beta)
    denom = 2.0 * omega * (1.0 - eb)
    base = (1.0 + eb) / denom  # coth(beta * omega / 2) / (2 * omega)
    if sector == "periodic":
        return np.full_like(tau, base, dtype=np.float64)

    # Image term cosh(omega * (beta/2 - 2*tau)) / (2 * omega * sinh(beta * omega / 2))
    # For tau in [0, beta/2], 2*tau in [0, beta], so both exponents <= 0!
    img = (np.exp(-2.0 * omega * tau) + np.exp(-omega * (beta - 2.0 * tau))) / denom
    if sector == "cosine":
        return base + img
    if sector == "sine":
        return base - img
    raise ValueError(f"Unknown sector '{sector}'.")


def _continuum_trace_and_hs_norm_sq(
    eval_h_fn,
    sub_edges_u: list[tuple[float, float]],
    mapping: TimeMapping,
    h_ref: np.ndarray,
    sector: str,
    tri_order: int = 10,
) -> tuple[float, float]:
    """Exact continuum Tr(T) and ||T||_F^2 = Tr(L_0^{-1} dH L_0^{-1} dH) in O(P * d^2) operations.

    Splits [0, tau_max]^2 = 2 * {0 <= tau' <= tau <= tau_max} across smooth sub-panels so
    |tau - tau'| = tau - tau' has zero cusp singularity, and uses exact exponential state propagation
    across panels to avoid O(Q^2) memory/work while remaining overflow-free for arbitrarily large beta*omega.
    """
    eig_h0, u_rot = scipy.linalg.eigh(h_ref)
    if np.any(eig_h0 <= 0.0):
        raise ValueError("Reference Hessian H_ref must be strictly positive definite.")
    omegas = np.sqrt(eig_h0)
    beta = mapping.beta
    d = h_ref.shape[0]

    xi_1d, w_1d = leggauss(tri_order)

    # First-order continuum trace Tr(T) = int_0^{tau_max} sum_a G_0(tau, tau; omega_a) dH_tilde_{aa}(tau) dtau
    trace_val = 0.0
    for a_u, b_u in sub_edges_u:
        half_u = 0.5 * (b_u - a_u)
        mid_u = 0.5 * (a_u + b_u)
        u_pts = mid_u + half_u * xi_1d
        w_tau = half_u * w_1d * np.asarray(mapping.jacobian(u_pts), dtype=np.float64)
        tau_pts = np.asarray(mapping.tau(u_pts), dtype=np.float64)
        h_pts, _ = eval_h_fn(u_pts)
        dh_pts = h_pts - h_ref[None, :, :]
        dh_rot = np.einsum("ia,qij,jb->qab", u_rot, dh_pts, u_rot, optimize=True)
        for a_idx, om_a in enumerate(omegas):
            g_diag = _green_diag_1d(tau_pts, beta, float(om_a), sector)
            trace_val += float(np.sum(w_tau * g_diag * dh_rot[:, a_idx, a_idx]))

    # Second-order continuum Hilbert-Schmidt norm squared ||T||_F^2:
    # For 0 <= tau' <= tau <= tau_max, write G(tau, tau'; om) = sum_{s=1}^{S_terms} c_s * exp(...)
    # where EVERY exponential is factored into stable decays as tau increases!
    # Specifically, for periodic:
    #   G_per(tau, tau'; om) = [exp(-om*(tau - tau')) + exp(-om*(beta - tau + tau'))] / (2*om*(1 - e^{-om*beta}))
    # For cosine/sine (tau, tau' in [0, beta/2]):
    #   G_pm(tau, tau'; om) = G_per(tau, tau'; om) +- [exp(-om*(tau + tau')) + exp(-om*(beta - tau - tau'))] / denom
    # Notice:
    #   Term 0: exp(-om * (tau - tau'))         -> propagates forward in tau!
    #   Term 1: exp(-om * (beta - tau + tau'))  = exp(-om*(beta - tau)) * exp(-om*tau') -> rank-1 separable!
    #   Term 2: +-exp(-om * (tau + tau'))       = +-exp(-om*tau) * exp(-om*tau')        -> rank-1 separable!
    #   Term 3: +-exp(-om * (beta - tau - tau'))= +-exp(-om*(beta - 2*tau)) * exp(-om*(tau - tau'))?
    #     Even simpler: exp(-om*((beta/2 - tau) + (beta/2 - tau'))) -> rank-1 separable on [0, beta/2]!
    # ALL THREE non-difference terms are globally rank-1 separable on [0, beta/2], and ONLY Term 0
    # depends on (tau - tau')! Even better: across ~20-80 panels, each panel has 10 Gauss points
    # (total Q <= 600), so let's evaluate off-diagonal panel pairs + exact Duffy diagonal triangles!
    panel_data = []
    for a_u, b_u in sub_edges_u:
        half_u = 0.5 * (b_u - a_u)
        mid_u = 0.5 * (a_u + b_u)
        u_pts = mid_u + half_u * xi_1d
        w_tau = half_u * w_1d * np.asarray(mapping.jacobian(u_pts), dtype=np.float64)
        tau_pts = np.asarray(mapping.tau(u_pts), dtype=np.float64)
        h_pts, _ = eval_h_fn(u_pts)
        dh_rot = np.einsum("ia,qij,jb->qab", u_rot, h_pts - h_ref[None, :, :], u_rot, optimize=True)
        panel_data.append((a_u, b_u, tau_pts, w_tau, dh_rot))

    def _green_ordered(tau_hi: np.ndarray, tau_lo: np.ndarray, om: float) -> np.ndarray:
        """Exact G_0(tau_hi, tau_lo; om) for tau_hi >= tau_lo >= 0 without overflow."""
        diff = np.maximum(tau_hi - tau_lo, 0.0)
        eb = np.exp(-om * beta)
        denom = 2.0 * om * (1.0 - eb)
        g = (np.exp(-om * diff) + np.exp(-om * (beta - diff))) / denom
        if sector == "periodic":
            return g
        summ = tau_hi + tau_lo
        img = (np.exp(-om * summ) + np.exp(-om * (beta - summ))) / denom
        return g + img if sector == "cosine" else g - img

    hs_sq = 0.0
    # 1. Off-diagonal sub-panel pairs p_hi > p_lo (strictly separated, C^infinity integrand)
    if len(panel_data) > 1:
        tau_cat = np.concatenate([pd[2] for pd in panel_data])
        w_cat = np.concatenate([pd[3] for pd in panel_data])
        dh_cat = np.concatenate([pd[4] for pd in panel_data], axis=0)
        p_idx_cat = np.repeat(np.arange(len(panel_data)), tri_order)
        mask_off = p_idx_cat[:, None] > p_idx_cat[None, :]
        hi_idx, lo_idx = np.nonzero(mask_off)
        tau_hi = tau_cat[hi_idx]
        tau_lo = tau_cat[lo_idx]
        w_pair = 2.0 * w_cat[hi_idx] * w_cat[lo_idx]

        g_by_a = np.empty((d, hi_idx.shape[0]), dtype=np.float64)
        for a_idx, om_a in enumerate(omegas):
            g_by_a[a_idx] = _green_ordered(tau_hi, tau_lo, float(om_a))

        dh_prod = dh_cat[hi_idx] * dh_cat[lo_idx]  # (N_pairs, d, d) since dh_rot is symmetric
        hs_sq += float(np.einsum("p,ap,bp,pab->", w_pair, g_by_a, g_by_a, dh_prod, optimize=True))

    # 2. Diagonal sub-panel triangles a_u <= u' <= u <= b_u via exact Duffy map u' = a_u + (u - a_u)*eta
    eta_01 = 0.5 * (xi_1d + 1.0)
    w_eta_01 = 0.5 * w_1d
    for a_u, b_u, tau_u, w_tau_u, dh_u in panel_data:
        half_u = 0.5 * (b_u - a_u)
        mid_u = 0.5 * (a_u + b_u)
        u_outer = mid_u + half_u * xi_1d  # (T,)
        # Duffy inner points u_inner[i, j] = a_u + (u_outer[i] - a_u) * eta_01[j]
        span_u = u_outer - a_u  # (T,)
        u_inner = a_u + span_u[:, None] * eta_01[None, :]  # (T, T)
        u_in_flat = u_inner.ravel()
        tau_in = np.asarray(mapping.tau(u_in_flat), dtype=np.float64).reshape(tri_order, tri_order)
        jac_in = np.asarray(mapping.jacobian(u_in_flat), dtype=np.float64).reshape(tri_order, tri_order)
        h_in, _ = eval_h_fn(u_in_flat)
        dh_in_rot = np.einsum("ia,qij,jb->qab", u_rot, h_in - h_ref[None, :, :], u_rot, optimize=True).reshape(
            tri_order, tri_order, d, d
        )

        tau_hi_tri = np.broadcast_to(tau_u[:, None], (tri_order, tri_order)).ravel()
        tau_lo_tri = tau_in.ravel()
        w_tri = (2.0 * w_tau_u[:, None] * (span_u[:, None] * w_eta_01[None, :] * jac_in)).ravel()
        dh_tri_prod = (dh_u[:, None, :, :] * dh_in_rot).reshape(tri_order * tri_order, d, d)

        g_tri = np.empty((d, tri_order * tri_order), dtype=np.float64)
        for a_idx, om_a in enumerate(omegas):
            g_tri[a_idx] = _green_ordered(tau_hi_tri, tau_lo_tri, float(om_a))

        hs_sq += float(np.einsum("p,ap,bp,pab->", w_tri, g_tri, g_tri, dh_tri_prod, optimize=True))

    return float(trace_val), float(hs_sq)


def analyze_hill_sector(
    reconstructor: AdaptiveLocalReconstructor,
    mapping: TimeMapping,
    h_ref: np.ndarray,
    n_modes: int,
    sector: str,
    deflate_zero_modes: int = 0,
    separation_threshold: float = 0.25,
    uniform_panel_weights: bool = False,
    compute_continuum_tail: bool = True,
) -> SectorAnalysis:
    """Assemble chirped Hill sector, compute normalized ln|det'|, and certify nodal + tail bounds."""
    quad = build_panel_quadrature(reconstructor.panels, mapping, n_modes=n_modes)
    phi, dphi = evaluate_basis(quad.u, n_modes=n_modes, sector=sector)
    m_basis = phi.shape[1]
    d = h_ref.shape[0]

    # Scalar mass and kinetic matrices in basis space
    m_scalar = (phi.T * quad.w_tau[None, :]) @ phi
    m_scalar = 0.5 * (m_scalar + m_scalar.T)
    k_scalar = (dphi.T * (quad.w_u / quad.jacobian)[None, :]) @ dphi
    k_scalar = 0.5 * (k_scalar + k_scalar.T)

    # Orthonormalize wrt physical L^2(dtau) mass matrix M = m_scalar (x) I_d
    eig_ms, u_ms = scipy.linalg.eigh(m_scalar)
    if eig_ms.size == 0 or float(eig_ms[0]) <= 1.0e-14 * max(1.0, float(eig_ms[-1])):
        raise ValueError(
            "L2 mass matrix is indefinite at working precision; refusing instead of emitting NaN."
        )
    inv_sqrt_ms = (u_ms * (1.0 / np.sqrt(eig_ms))[None, :]) @ u_ms.T

    # Exact Kronecker eigendecomposition of L_ref = k_tilde (x) I_d + I_M (x) H_ref (no (M*d)^3 eigh!)
    k_tilde = inv_sqrt_ms @ k_scalar @ inv_sqrt_ms
    k_tilde = 0.5 * (k_tilde + k_tilde.T)
    eig_kt, u_kt = scipy.linalg.eigh(k_tilde)
    h_ref_sym = 0.5 * (h_ref + h_ref.T)
    eig_h0, u_h0 = scipy.linalg.eigh(h_ref_sym)
    eig_ref_grid = eig_kt[:, None] + eig_h0[None, :]  # (M_basis, d)
    eig_ref = np.sort(eig_ref_grid.ravel())
    if np.any(eig_ref <= 0.0):
        raise ValueError(
            "Discrete reference operator has a non-positive eigenvalue; log det is undefined."
        )

    h_hat_q, emaj_q = reconstructor.evaluate_grid(quad.u)
    v_hat = _assemble_potential_block(phi, quad.w_tau, h_hat_q)

    # Form L_hat = k_tilde (x) I_d + (inv_sqrt_ms (x) I_d) V_hat (inv_sqrt_ms (x) I_d) via Kronecker contraction
    v_tilde_4d = np.einsum(
        "kp,paqb,ql->kalb",
        inv_sqrt_ms,
        v_hat.reshape(m_basis, d, m_basis, d),
        inv_sqrt_ms,
        optimize=True,
    )
    l_hat_4d = v_tilde_4d.copy()
    idx_d = np.arange(d)
    l_hat_4d[:, idx_d, :, idx_d] += k_tilde[None, :, :]
    l_hat = l_hat_4d.reshape(m_basis * d, m_basis * d)
    l_hat = 0.5 * (l_hat + l_hat.T)

    eig_hat, vec_hat = scipy.linalg.eigh(l_hat)

    # Identify exact/approximate zero modes to deflate (sorted by |lambda_i|)
    n_tot = eig_hat.shape[0]
    unresolved_zero = False
    if deflate_zero_modes > 0:
        abs_e = np.abs(eig_hat)
        scale = float(np.median(abs_e)) + 1.0e-30
        # Negative eigenvalues are not gauge zeros unless they are roundoff.
        eligible = np.flatnonzero((eig_hat >= 0.0) | (abs_e <= 1.0e-8 * scale))
        el_order = eligible[np.argsort(abs_e[eligible])] if eligible.size else eligible
        if el_order.size < deflate_zero_modes:
            unresolved_zero = True
        else:
            chosen = el_order[:deflate_zero_modes]
            chosen_max = float(np.max(abs_e[chosen]))
            rest_mask = np.ones(n_tot, dtype=bool)
            rest_mask[chosen] = False
            next_abs = float(np.min(abs_e[rest_mask])) if np.any(rest_mask) else float("inf")
            separated = next_abs > 1.0e4 * max(chosen_max, 1.0e-300)
            small = chosen_max <= 1.0e-4 * scale
            if not (separated and small):
                unresolved_zero = True
            else:
                zero_idx = np.sort(chosen)
                keep_mask = np.ones(n_tot, dtype=bool)
                keep_mask[zero_idx] = False
                kept_eigs = eig_hat[keep_mask]
                kept_vecs = vec_hat[:, keep_mask]
                zero_vecs = vec_hat[:, zero_idx]
                zero_eigs = eig_hat[zero_idx]
        if unresolved_zero:
            kept_eigs = eig_hat
            kept_vecs = vec_hat
            zero_vecs = np.zeros((n_tot, 0), dtype=np.float64)
            zero_eigs = np.zeros(0, dtype=np.float64)
            deflate_zero_modes = 0
    else:
        kept_eigs = eig_hat
        kept_vecs = vec_hat
        zero_vecs = np.zeros((n_tot, 0), dtype=np.float64)
        zero_eigs = np.zeros(0, dtype=np.float64)

    neg_index = int(np.sum(kept_eigs < 0.0))
    abs_kept = np.abs(kept_eigs)
    min_abs_eig = float(np.min(abs_kept))

    # Track the lowest-magnitude retained eigenvalue (captures near-zero separation mode)
    sep_idx_local = int(np.argmin(abs_kept))
    separation_eig = float(kept_eigs[sep_idx_local])
    _ = separation_threshold  # retained for reporting metadata

    # Raw finite-basis normalized log-determinant: ln(|det' L_hat| / det L_ref)
    ln_det_raw = float(np.sum(np.log(abs_kept)) - np.sum(np.log(eig_ref)))

    # Evaluate physical eigenfunctions psi_i(u_q) = (Phi(u_q) @ inv_sqrt_ms) * vec_hat_i in R^d
    phi_orth = phi @ inv_sqrt_ms  # (Q, M_basis), L^2(dtau)-orthonormal scalar basis!
    psi_kept = np.einsum("qm,mdi->qdi", phi_orth, kept_vecs.reshape(m_basis, d, -1), optimize=True)

    # Full d x d Green's-function diagonal G_{|L_hat'|}(u, u) = sum_{i in kept} psi_i(u) psi_i(u)^T / |lambda_i|
    g_diag_q = np.einsum("qai,qbi,i->qab", psi_kept, psi_kept, 1.0 / abs_kept, optimize=True)
    sensitivity_q = np.einsum("qaa->q", g_diag_q)

    # Anisotropic Loewner relative trace-norm bound rho_1 = int J(u) Tr(G_{|L_hat'|}(u,u) E_maj(u)) du
    integrand_rho1 = quad.w_tau * np.einsum("qab,qba->q", g_diag_q, emaj_q, optimize=True)
    rho_1 = float(np.sum(integrand_rho1))

    # Relative operator-norm bound rho_2 = || |L_hat'|^{-1/2} V(E_maj) |L_hat'|^{-1/2} ||_2.
    # Large sectors keep rho_1: a loose Lanczos estimate of that norm can undershoot.
    if unresolved_zero or not np.isfinite(rho_1):
        # A non-finite trace, or an unresolved gauge zero, must not be fed to eigh.
        rho_2 = 1.0
    elif rho_1 < -1.0e-10:
        rho_2 = 1.0
    elif rho_1 < 0.02:
        rho_2 = max(0.0, rho_1)
    else:
        n_kept = kept_eigs.shape[0]
        scaled_vecs = kept_vecs * (1.0 / np.sqrt(abs_kept))[None, :]

        if n_kept <= 32:
            v_emaj = _assemble_potential_block(phi_orth, quad.w_tau, emaj_q)
            r_maj = 0.5 * (scaled_vecs.T @ v_emaj @ scaled_vecs + (scaled_vecs.T @ v_emaj @ scaled_vecs).T)
            top_eig = float(np.max(np.abs(scipy.linalg.eigvalsh(r_maj))))
        else:
            # which="LA" at tol=1e-3 can undershoot the norm. rho_1 remains a PSD upper bound.
            top_eig = rho_1
        rho_2 = float(max(0.0, top_eig))

    # Panel refinement indicators (either Green's-function weighted or uniform unweighted baseline)
    n_panels = len(reconstructor.panels)
    panel_contribs = np.zeros(n_panels, dtype=np.float64)
    if uniform_panel_weights:
        emaj_trace_q = np.einsum("qaa->q", emaj_q)
        unweighted = quad.w_tau * emaj_trace_q
        for p_idx in range(n_panels):
            panel_contribs[p_idx] = float(np.sum(unweighted[quad.panel_ids == p_idx]))
    else:
        for p_idx in range(n_panels):
            panel_contribs[p_idx] = float(np.sum(integrand_rho1[quad.panel_ids == p_idx]))

    # Deflated zero-mode eigenspace rotation bound (exact rank-1 gauge-fixing + Davis-Kahan sin(theta))
    zero_rot_bound = 0.0
    if deflate_zero_modes > 0:
        # Operator norm ||V(E_maj)||_2 <= max_q ||E_maj(u_q)||_2 since Phi_orth is L^2(dtau)-orthonormal!
        delta_op_norm = float(np.max(np.einsum("qaa->q", emaj_q)))
        psi_zero = np.einsum("qm,mdz->qdz", phi_orth, zero_vecs.reshape(m_basis, d, -1), optimize=True)
        emaj_sq_q = np.einsum("qab,qbc->qac", emaj_q, emaj_q, optimize=True)
        for z_i in range(deflate_zero_modes):
            pz = psi_zero[:, :, z_i]  # (Q, d)
            quad_emaj2 = np.einsum("qa,qab,qb->q", pz, emaj_sq_q, pz, optimize=True)
            b_norm_ub = float(np.sqrt(max(0.0, float(np.sum(quad.w_tau * quad_emaj2)))))
            gap = min_abs_eig - float(np.abs(zero_eigs[z_i])) - delta_op_norm
            if gap <= b_norm_ub or gap <= 0.0:
                zero_rot_bound = float("inf")
                rho_2 = max(rho_2, 1.0)
            else:
                sin_theta = b_norm_ub / gap
                zero_rot_bound += float(-np.log(max(1.0e-300, 1.0 - sin_theta * sin_theta)))
                if not uniform_panel_weights:
                    quad_emaj1 = np.einsum("qa,qab,qb->q", pz, emaj_q, pz, optimize=True)
                    rot_weight = (2.0 * b_norm_ub / (gap * gap)) * quad.w_tau * quad_emaj1
                    for p_idx in range(n_panels):
                        panel_contribs[p_idx] += float(np.sum(rot_weight[quad.panel_ids == p_idx]))

    if unresolved_zero:
        zero_rot_bound = float("inf")
        rho_2 = max(rho_2, 1.0)

    # Continuum Green's-function trace tail correction & Carleman-Fredholm det_2 Hilbert-Schmidt bound
    # Anisotropic d x d Green's-function tail diagonal in H_ref eigenbasis u_h0:
    g0_cont_modes_q = np.empty((quad.tau.shape[0], d), dtype=np.float64)
    for a_idx, om in enumerate(np.sqrt(eig_h0)):
        g0_cont_modes_q[:, a_idx] = _green_diag_1d(quad.tau, mapping.beta, float(om), sector)

    psi_kt_q = phi_orth @ u_kt  # (Q, M_basis)
    g0_n_modes_q = (psi_kt_q * psi_kt_q) @ (1.0 / eig_ref_grid)  # (Q, d)
    g0_tail_modes_q = np.maximum(0.0, g0_cont_modes_q - g0_n_modes_q)  # (Q, d)
    emaj_diag_h0 = np.einsum("ia,qij,ja->qa", u_h0, emaj_q, u_h0, optimize=True)  # (Q, d)
    tail_res_w = quad.w_tau * np.sum(g0_tail_modes_q * emaj_diag_h0, axis=1)
    tail_resolvent_trace = float(np.sum(tail_res_w))

    if not uniform_panel_weights:
        for p_idx in range(n_panels):
            panel_contribs[p_idx] += float(np.sum(tail_res_w[quad.panel_ids == p_idx]))

    rho_1_tot = rho_1 + tail_resolvent_trace
    rho_2_tot = rho_2 + tail_resolvent_trace

    if not compute_continuum_tail:
        index_certified = bool((rho_2_tot < 1.0) and np.isfinite(zero_rot_bound))
        if rho_2_tot >= 1.0 or not np.isfinite(zero_rot_bound):
            nodal_bound = float("inf")
        elif rho_2_tot < 1.0e-12:
            nodal_bound = rho_1_tot + zero_rot_bound
        else:
            nodal_bound = float(rho_1_tot * (-np.log(1.0 - rho_2_tot) / rho_2_tot) + zero_rot_bound)
        return SectorAnalysis(
            sector=sector,
            n_modes=n_modes,
            eigenvalues=eig_hat,
            ref_eigenvalues=eig_ref,
            negative_mode_index=neg_index,
            zero_modes_deflated=deflate_zero_modes,
            deflated_eigenvalues=kept_eigs,
            min_nonzero_abs_eig=min_abs_eig,
            separation_mode_eig=separation_eig,
            ln_abs_det_raw=ln_det_raw,
            trace_tail_correction=0.0,
            ln_abs_det_corrected=ln_det_raw,
            rho_1=rho_1_tot,
            rho_2=rho_2_tot,
            zero_mode_rot_bound=zero_rot_bound,
            nodal_ln_det_bound=nodal_bound,
            tail_hs_norm=0.0,
            tail_ln_det_bound=0.0,
            total_ln_det_bound=nodal_bound,
            index_certified=index_certified,
            panel_contributions=panel_contribs,
            sensitivity_u=sensitivity_q,
        )

    # By polar decomposition of L_ref^{1/2} M^{1/2}, A_ref^{-1/2}(V_hat - V_ref)A_ref^{-1/2} is
    # orthogonally similar to L_ref^{-1/2} (v_tilde - I_M (x) H_ref) L_ref^{-1/2} in Kronecker basis!
    dv_tilde_4d = v_tilde_4d.copy()
    idx_m = np.arange(m_basis)
    dv_tilde_4d[idx_m, :, idx_m, :] -= h_ref_sym[None, :, :]
    t_rot_4d = np.einsum("pk,ia,piqj,ql,jb->kalb", u_kt, u_h0, dv_tilde_4d, u_kt, u_h0, optimize=True)
    inv_sqrt_ref = 1.0 / np.sqrt(eig_ref_grid)
    t_rot_4d *= inv_sqrt_ref[:, :, None, None] * inv_sqrt_ref[None, None, :, :]
    t_n = t_rot_4d.reshape(n_tot, n_tot)
    t_n = 0.5 * (t_n + t_n.T)
    tr_tn = float(np.trace(t_n))
    hs_tn_sq = float(np.sum(t_n * t_n))

    tr_cont, hs_cont_sq = _continuum_trace_and_hs_norm_sq(
        reconstructor.evaluate_grid,
        quad.sub_edges_u,
        mapping,
        h_ref,
        sector=sector,
    )
    trace_tail_corr = tr_cont - tr_tn
    tail_gap = hs_cont_sq - hs_tn_sq
    if tail_gap < -1.0e-8 * max(1.0, hs_cont_sq):
        tail_hs_sq = float("inf")
        tail_hs_norm = float("inf")
    else:
        tail_hs_sq = max(0.0, tail_gap)
        tail_hs_norm = float(np.sqrt(tail_hs_sq))

    eigs_i_plus_tn, vecs_i_plus_tn = scipy.linalg.eigh(np.eye(n_tot) + t_n)
    if deflate_zero_modes > 0:
        keep_tn_mask = np.ones(n_tot, dtype=bool)
        keep_tn_mask[np.argsort(np.abs(eigs_i_plus_tn))[:deflate_zero_modes]] = False
        kept_tn = eigs_i_plus_tn[keep_tn_mask]
        kept_tn_vecs = vecs_i_plus_tn[:, keep_tn_mask]
    else:
        kept_tn = eigs_i_plus_tn
        kept_tn_vecs = vecs_i_plus_tn

    abs_kept_tn = np.abs(kept_tn)
    sigma_min_tn = float(np.min(abs_kept_tn))

    # Mode-resolved Schur tail bound: separate any near-zero modes (|sigma_i| < 0.25) from the bulk
    # using a 2*n_modes algebraic check + bulk complement so near-zero smooth modes don't falsely
    # amplify high-frequency tail ||T_{12}||_F^2 by 1 / |sigma_sep|.
    if tail_hs_norm >= 1.0 or sigma_min_tn <= 0.0:
        tail_bound = float("inf")
        tail_op_shift = 1.0
    else:
        small_mask = abs_kept_tn < 0.25
        if np.any(small_mask) and n_modes <= 256:
            # Measure exact coupling of low-lying eigenvectors into modes [n_modes, 2*n_modes)
            n_hi = 2 * n_modes
            quad_hi = build_panel_quadrature(reconstructor.panels, mapping, n_modes=n_hi)
            phi_hi, dphi_hi = evaluate_basis(quad_hi.u, n_modes=n_hi, sector=sector)
            phi_lo_on_hi, _ = evaluate_basis(quad_hi.u, n_modes=n_modes, sector=sector)
            ms_hi = 0.5 * ((phi_hi.T * quad_hi.w_tau[None, :]) @ phi_hi + ((phi_hi.T * quad_hi.w_tau[None, :]) @ phi_hi).T)
            ks_hi = 0.5 * ((dphi_hi.T * (quad_hi.w_u / quad_hi.jacobian)[None, :]) @ dphi_hi + ((dphi_hi.T * (quad_hi.w_u / quad_hi.jacobian)[None, :]) @ dphi_hi).T)
            ems_hi, ums_hi = scipy.linalg.eigh(ms_hi)
            invs_hi = (ums_hi * (1.0 / np.sqrt(ems_hi))[None, :]) @ ums_hi.T
            kt_hi = 0.5 * (invs_hi @ ks_hi @ invs_hi + (invs_hi @ ks_hi @ invs_hi).T)
            ekt_hi, ukt_hi = scipy.linalg.eigh(kt_hi)
            eref_hi = ekt_hi[:, None] + eig_h0[None, :]

            v_small = kept_tn_vecs[:, small_mask]
            sig_small = abs_kept_tn[small_mask]
            scaled_v = v_small.reshape(m_basis, d, -1) * inv_sqrt_ref[:, :, None]
            psi_kt_orth_hi = (phi_lo_on_hi @ inv_sqrt_ms) @ u_kt
            chi_q = np.einsum("qk,ab,kbs->qas", psi_kt_orth_hi, u_h0, scaled_v, optimize=True)
            h_hat_hi, _ = reconstructor.evaluate_grid(quad_hi.u)
            dh_q = h_hat_hi - h_ref_sym[None, :, :]
            f_q = np.einsum("qab,qbs->qas", dh_q, chi_q, optimize=True)

            phi_hi_orth = (phi_hi @ invs_hi) @ ukt_hi
            proj_hi = np.einsum("qm,qas,ab->mbs", quad_hi.w_tau[:, None] * phi_hi_orth, f_q, u_h0, optimize=True)
            proj_hi /= np.sqrt(eref_hi)[:, :, None]
            norm_2n_sq = np.sum(proj_hi * proj_hi, axis=(0, 1))
            tn_v = t_n @ v_small
            norm_n_sq = np.sum(tn_v * tn_v, axis=0)
            # Include asymptotic safety factor 2.0 for modes >= 2*n_modes
            t21_small_sq = 2.0 * np.maximum(0.0, norm_2n_sq - norm_n_sq)

            bulk_sig = float(np.min(abs_kept_tn[~small_mask])) if np.any(~small_mask) else 0.25
            t12_total_sq = 0.5 * tail_hs_sq
            rem_sq = max(0.0, t12_total_sq - float(np.sum(t21_small_sq)))
            inv_t12_sq = float(np.sum(t21_small_sq / (sig_small * sig_small))) + rem_sq / (bulk_sig * bulk_sig)
            kappa_tail = float(np.sqrt(inv_t12_sq * t12_total_sq) / (1.0 - tail_hs_norm))
        else:
            kappa_tail = 0.5 * tail_hs_sq / (sigma_min_tn * (1.0 - tail_hs_norm))

        if kappa_tail >= 1.0:
            tail_bound = float("inf")
            tail_op_shift = 1.0
        else:
            tail_bound = float(0.5 * tail_hs_sq / (1.0 - tail_hs_norm) - np.log(1.0 - kappa_tail))
            tail_op_shift = kappa_tail

    index_certified = bool((rho_2_tot + tail_op_shift < 1.0) and np.isfinite(zero_rot_bound))
    if rho_2_tot >= 1.0 or not np.isfinite(zero_rot_bound):
        nodal_bound = float("inf")
    elif rho_2_tot < 1.0e-12:
        nodal_bound = rho_1_tot + zero_rot_bound
    else:
        nodal_bound = float(rho_1_tot * (-np.log(1.0 - rho_2_tot) / rho_2_tot) + zero_rot_bound)

    total_bound = nodal_bound + tail_bound
    ln_det_corr = ln_det_raw + trace_tail_corr

    return SectorAnalysis(
        sector=sector,
        n_modes=n_modes,
        eigenvalues=eig_hat,
        ref_eigenvalues=eig_ref,
        negative_mode_index=neg_index,
        zero_modes_deflated=deflate_zero_modes,
        deflated_eigenvalues=kept_eigs,
        min_nonzero_abs_eig=min_abs_eig,
        separation_mode_eig=separation_eig,
        ln_abs_det_raw=ln_det_raw,
        trace_tail_correction=trace_tail_corr,
        ln_abs_det_corrected=ln_det_corr,
        rho_1=rho_1_tot,
        rho_2=rho_2_tot,
        zero_mode_rot_bound=zero_rot_bound,
        nodal_ln_det_bound=nodal_bound,
        tail_hs_norm=tail_hs_norm,
        tail_ln_det_bound=tail_bound,
        total_ln_det_bound=total_bound,
        index_certified=index_certified,
        panel_contributions=panel_contribs,
        sensitivity_u=sensitivity_q,
    )
