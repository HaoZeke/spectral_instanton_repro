#!/usr/bin/env python3
"""Fit a symmetric GP correction to collinear H3 diffusion Monte Carlo data.

Compute relaxed-path WKB rates, conditional bands from draws at the measured
geometries, and a separate two-dimensional instanton diagnostic.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

HA_TO_KCAL = 627.5094740631
BOHR_TO_CM = 5.29177210903e-9
AMU_TO_ME = 1822.888486209
M_H_AU = 1.00782503223 * AMU_TO_ME
KB_HA_K = 3.1668115634556e-6
AU_TIME_TO_S = 2.4188843265857e-17
AU_RATE_TO_CM3_S = (BOHR_TO_CM ** 3) / AU_TIME_TO_S
HA_TO_CM1 = 219474.63136320

# Exact quantum thermal rate constants (cm^3 molecule^-1 s^-1) for H + H2 -> H2 + H on BKMP2,
# Table VII of Vanicek, Miller, Castillo and Aoiz, J. Chem. Phys. 123, 054108 (2005).
LIT_H3_EXACT_QD = {
    200.0: 2.01e-18,
    250.0: 3.67e-17,
    300.0: 3.24e-16,
    350.0: 1.71e-15,
    400.0: 6.30e-15,
}


def inv_dist_features_r12(r1: float, r2: float, phi: float = 0.0) -> np.ndarray:
    r02 = math.sqrt(r1 * r1 + r2 * r2 + 2.0 * r1 * r2 * math.cos(phi))
    return np.array([1.0 / r1, 1.0 / r2, 1.0 / r02], dtype=float)


def inv_dist_features(coords_bohr: np.ndarray) -> np.ndarray:
    p = coords_bohr.reshape(3, 3)
    r01 = float(np.linalg.norm(p[0] - p[1]))
    r12 = float(np.linalg.norm(p[1] - p[2]))
    r02 = float(np.linalg.norm(p[0] - p[2]))
    return np.array([1.0 / r01, 1.0 / r12, 1.0 / r02], dtype=float)


class HeteroscedasticSymDeltaGP:
    """Exchange-symmetric inverse-distance GP with per-point DMC noise estimates."""

    def __init__(self, X_coords: list[np.ndarray], y_delta: np.ndarray, sigma_y: np.ndarray, *, prior="recorded"):
        self.Q = np.array([inv_dist_features(c) for c in X_coords], dtype=float)
        self.Q_swap = self.Q[:, [1, 0, 2]]
        self.mu0 = float(y_delta[0])
        self.y = np.asarray(y_delta, dtype=float) - self.mu0
        self.var_y = np.asarray(sigma_y, dtype=float) ** 2
        self._fit_hyperparameters(prior)

    def _kernel_matrix(self, Q1: np.ndarray, Q2: np.ndarray, Q2_sw: np.ndarray, sf2: float, ell: np.ndarray) -> np.ndarray:
        inv_l = np.array([1.0 / ell[0], 1.0 / ell[0], 1.0 / ell[1]])
        d1 = (Q1[:, None, :] - Q2[None, :, :]) * inv_l[None, None, :]
        d2 = (Q1[:, None, :] - Q2_sw[None, :, :]) * inv_l[None, None, :]
        return 0.5 * sf2 * (np.exp(-0.5 * np.sum(d1 ** 2, axis=-1)) + np.exp(-0.5 * np.sum(d2 ** 2, axis=-1)))

    def _fit_hyperparameters(self, prior):
        y_scale = max(float(np.std(self.y)), float(np.sqrt(np.mean(self.var_y))), 1e-6)
        log_sf_emp = math.log(y_scale)
        q_diffs = np.abs(self.Q[:, None, :] - self.Q[None, :, :])
        pos_q = q_diffs[q_diffs > 0.0]
        log_ell_emp = math.log(float(np.median(pos_q))) if pos_q.size else 0.0
        jitter = max(float(np.finfo(float).eps) * (y_scale ** 2), 1e-12)
        if prior == "recorded":
            # The deposited fits use absolute log scales in Hartree and inverse bohr.
            log_sf_emp, log_ell_emp = -4.5, -0.3
            jitter = 1e-12
        elif prior != "empirical":
            raise ValueError(f"Unknown log-scale prior {prior}")

        def nll(theta):
            sf2 = math.exp(2.0 * theta[0])
            ell = np.exp(theta[1:3])
            K = self._kernel_matrix(self.Q, self.Q, self.Q_swap, sf2, ell)
            C = K + np.diag(self.var_y + jitter)
            try:
                cf = cho_factor(C, lower=True)
            except np.linalg.LinAlgError:
                return 1e12
            alpha = cho_solve(cf, self.y)
            logdet = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
            # The quadratic penalty has log-scale standard deviation sqrt(10).
            prior = 0.05 * (theta[0] - log_sf_emp) ** 2 + 0.05 * float(np.sum((theta[1:3] - log_ell_emp) ** 2))
            return 0.5 * float(self.y @ alpha) + 0.5 * logdet + prior

        bounds = [
            (log_sf_emp - 5.0, log_sf_emp + 3.0),
            (log_ell_emp - 3.0, log_ell_emp + 3.0),
            (log_ell_emp - 3.0, log_ell_emp + 3.0),
        ]
        inits = (
            [log_sf_emp, log_ell_emp, log_ell_emp],
            [log_sf_emp - 0.5, log_ell_emp - 0.5, log_ell_emp + 0.3],
            [log_sf_emp + 0.5, log_ell_emp + 0.5, log_ell_emp - 0.3],
        )
        if prior == "recorded":
            bounds = [(-10.0, -1.5), (-2.0, 2.5), (-2.0, 2.5)]
            inits = ([-5.0, -0.3, -0.3], [-4.5, -0.8, 0.0], [-5.5, 0.3, 0.3])
        best = None
        for init in inits:
            res = minimize(nll, init, method="L-BFGS-B", bounds=bounds)
            if res.success and np.isfinite(res.fun) and (best is None or res.fun < best.fun):
                best = res
        if best is None:
            raise ArithmeticError("No hyperparameter optimization converged")
        self.sf2 = math.exp(2.0 * best.x[0])
        self.ell = np.exp(best.x[1:3])
        self.K = self._kernel_matrix(self.Q, self.Q, self.Q_swap, self.sf2, self.ell)
        self.C = self.K + np.diag(self.var_y + jitter)
        self.cf = cho_factor(self.C, lower=True)
        self.alpha = cho_solve(self.cf, self.y)
        C_inv = cho_solve(self.cf, np.eye(len(self.y)))
        c_diag = np.diag(C_inv)
        self.loo_mean = self.mu0 + self.y - self.alpha / c_diag
        self.loo_pred_std = np.sqrt(np.maximum(1.0 / c_diag - self.var_y, 1e-16))
        self.loo_obs_std = np.sqrt(np.maximum(1.0 / c_diag, 1e-16))
        self.loo_z = (self.mu0 + self.y - self.loo_mean) / self.loo_obs_std

    def predict_q(self, q: np.ndarray, alpha_vec: np.ndarray | None = None) -> tuple[float, float]:
        q2 = q[None, :]
        k_vec = self._kernel_matrix(q2, self.Q, self.Q_swap, self.sf2, self.ell)[0]
        a = self.alpha if alpha_vec is None else alpha_vec
        mean = self.mu0 + float(k_vec @ a)
        if alpha_vec is not None:
            return mean, 0.0
        k_ss = self._kernel_matrix(q2, q2, q2[:, [1, 0, 2]], self.sf2, self.ell)[0, 0]
        v = cho_solve(self.cf, k_vec)
        var = max(float(k_ss - k_vec @ v), 1e-16)
        return mean, math.sqrt(var)

    def predict_r12(self, r1: float, r2: float, phi: float = 0.0, alpha_vec: np.ndarray | None = None) -> tuple[float, float]:
        return self.predict_q(inv_dist_features_r12(r1, r2, phi), alpha_vec=alpha_vec)

    def sample_posterior_alphas(self, n_draws: int = 200, seed: int = 7) -> np.ndarray:
        rng = np.random.default_rng(seed)
        K_invC = cho_solve(self.cf, self.K)
        post_mean_f = self.K @ self.alpha
        post_cov_f = self.K - self.K @ K_invC
        post_cov_f = 0.5 * (post_cov_f + post_cov_f.T) + 1e-13 * np.eye(len(self.y))
        L = np.linalg.cholesky(post_cov_f)
        cf_K = cho_factor(self.K + 1e-11 * np.eye(len(self.y)), lower=True)
        alphas = np.empty((n_draws, len(self.y)))
        for s in range(n_draws):
            f_draw = post_mean_f + L @ rng.standard_normal(len(self.y))
            alphas[s] = cho_solve(cf_K, f_draw)
        return alphas


def eval_pyscf_h3(r1: float, r2: float, phi: float = 0.0, do_ccsdt: bool = False, checks=None):
    from pyscf import cc, dft, gto, scf

    info = {"r1": r1, "r2": r2, "phi": phi}
    if checks is not None:
        checks.append(info)
    if r1 > 4.2 and r2 > 4.2:
        info["method"] = "fixed far-corner boundary"
        return (-1.5015, -1.4999) if do_ccsdt else -1.5015
    c = np.array([[0.0, 0.0, -r1], [0.0, 0.0, 0.0], [r2 * math.sin(phi), 0.0, r2 * math.cos(phi)]])
    mol = gto.M(atom=[("H", tuple(x)) for x in c], basis="aug-cc-pvtz", spin=1, unit="Bohr", verbose=0)
    mf = dft.UKS(mol)
    mf.xc = "PBE0"
    mf.conv_tol = 1e-9
    mf.max_cycle = 80
    mf.run()
    info["pbe0_retry"] = not bool(mf.converged)
    if not mf.converged:
        density = mf.make_rdm1()
        mf = mf.newton()
        mf.kernel(dm0=density)
    if not mf.converged:
        raise ArithmeticError(f"PBE0 failed at {r1}, {r2}, {phi}")
    e_pbe0 = float(mf.e_tot)
    if not do_ccsdt:
        return e_pbe0
    mf_hf = scf.UHF(mol)
    mf_hf.conv_tol = 1e-9
    mf_hf.max_cycle = 80
    mf_hf.run()
    info["uhf_retry"] = not bool(mf_hf.converged)
    if not mf_hf.converged:
        mf_hf = mf_hf.newton()
        mf_hf.kernel(dm0=mf.make_rdm1())
    if not mf_hf.converged:
        raise ArithmeticError(f"UHF failed at {r1}, {r2}, {phi}")
    mycc = cc.UCCSD(mf_hf)
    mycc.max_cycle = 150
    mycc.run()
    if not mycc.converged:
        raise ArithmeticError(f"CCSD failed at {r1}, {r2}, {phi}")
    info.update(method="UKS and UCCSD(T)", converged=True, hf_spin2=float(mf_hf.spin_square()[0]),
                pbe0_spin2=float(mf.spin_square()[0]), hf_energy=float(mf_hf.e_tot))
    if info["uhf_retry"] or info["pbe0_retry"]:
        print("SCF retry", info, flush=True)
    return e_pbe0, float(mycc.e_tot + mycc.ccsd_t())


def build_2d_surfaces(cache_path: Path, *, recompute=False):
    if cache_path.is_file() and not recompute:
        return json.loads(cache_path.read_text())
    r_grid = np.array([1.15, 1.30, 1.401, 1.56, 1.757, 1.98, 2.35, 3.00, 4.50, 14.0])
    n = len(r_grid)
    E_pbe0 = np.zeros((n, n))
    E_ccsdt = np.zeros((n, n))
    t0 = time.perf_counter()
    checks = []
    tasks = [(i, j, float(r_grid[i]), float(r_grid[j])) for i in range(n) for j in range(i, n)]
    for k_idx, (i, j, r1, r2) in enumerate(tasks):
        ep, ec = eval_pyscf_h3(r1, r2, phi=0.0, do_ccsdt=True, checks=checks)
        E_pbe0[i, j] = E_pbe0[j, i] = ep
        E_ccsdt[i, j] = E_ccsdt[j, i] = ec
        if (k_idx + 1) % 10 == 0:
            print(f"  grid {k_idx+1}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    dphi = 0.05
    ep0, ec0 = eval_pyscf_h3(1.757, 1.757, 0.0, do_ccsdt=True, checks=checks)
    ep1, ec1 = eval_pyscf_h3(1.757, 1.757, dphi, do_ccsdt=True, checks=checks)
    kphi_pbe0 = 2.0 * (ep1 - ep0) / (dphi ** 2)
    kphi_ccsdt = 2.0 * (ec1 - ec0) / (dphi ** 2)
    data = {
        "checks": checks,
        "r_grid": r_grid.tolist(),
        "E_pbe0": E_pbe0.tolist(),
        "E_ccsdt": E_ccsdt.tolist(),
        "kphi_pbe0": kphi_pbe0,
        "kphi_ccsdt": kphi_ccsdt,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data) + "\n")
    return data


def solve_2d_spectral_instanton(e_r12_fn, r_ts: float, e_ts: float, om_b: float, om_sym: float, T_K: float, K: int = 16):
    beta = 1.0 / (KB_HA_K * T_K)
    m = np.array([2.0 * M_H_AU, (2.0 / 3.0) * M_H_AU])
    inv_sm = 1.0 / np.sqrt(m)
    M = 2 * K
    th = np.linspace(0.0, np.pi, M + 1)
    w = np.full(M + 1, np.pi / M); w[0] *= 0.5; w[-1] *= 0.5
    cos_mat = np.cos(np.outer(th, np.arange(K)))
    nu = 2.0 * np.pi * np.arange(K) / beta

    def v_su(s, u):
        return e_r12_fn(s - u, s + u) - e_ts

    def grad_hess_su(s, u, h=2e-3):
        v0 = v_su(s, u)
        vs_p = v_su(s + h, u); vs_m = v_su(s - h, u)
        vu_p = v_su(s, u + h); vu_m = v_su(s, u - h)
        vpp = v_su(s + h, u + h); vpm = v_su(s + h, u - h)
        vmp = v_su(s - h, u + h); vmm = v_su(s - h, u - h)
        g = np.array([(vs_p - vs_m) / (2.0 * h), (vu_p - vu_m) / (2.0 * h)])
        H = np.array([
            [(vs_p - 2.0 * v0 + vs_m) / (h * h), (vpp - vpm - vmp + vmm) / (4.0 * h * h)],
            [(vpp - vpm - vmp + vmm) / (4.0 * h * h), (vu_p - 2.0 * v0 + vu_m) / (h * h)],
        ])
        return v0, g, H

    C = np.zeros((K, 2))
    C[0, 0] = r_ts
    best_a, best_s = 0.2, 1e30
    for a in np.linspace(0.05, 1.5, 25):
        C_t = C.copy(); C_t[1, 1] = a
        xs = cos_mat @ C_t
        vs = np.array([v_su(xs[j, 0], xs[j, 1]) for j in range(M + 1)])
        B = 0.5 * beta * (nu[1] ** 2) * m[1] * a * a
        sv = 0.5 * B + (beta / np.pi) * float(np.sum(w * vs))
        if sv < best_s:
            best_s = sv; best_a = a
    C[1, 1] = best_a

    for _ in range(18):
        xs = cos_mat @ C
        G_nodes = np.empty((M + 1, 2))
        H_nodes = np.empty((M + 1, 2, 2))
        for j in range(M + 1):
            _, G_nodes[j], H_nodes[j] = grad_hess_su(xs[j, 0], xs[j, 1])
        grad_C = np.zeros_like(C)
        grad_C[1:, :] = 0.5 * beta * (nu[1:, None] ** 2) * (m[None, :] * C[1:, :])
        grad_C += (beta / np.pi) * (cos_mat.T @ (w[:, None] * G_nodes))
        g_mw = (grad_C * inv_sm[None, :]).ravel()
        if float(np.max(np.abs(g_mw))) < 1e-7:
            break
        H_mw = (inv_sm[None, :, None] * H_nodes) * inv_sm[None, None, :]
        wH = ((beta / np.pi) * w)[:, None, None] * H_mw
        H_gal = np.einsum("jk,jab,jl->kalb", cos_mat, wH, cos_mat)
        for k in range(1, K):
            H_gal[k, [0, 1], k, [0, 1]] += 0.5 * beta * (nu[k] ** 2)
        H2 = 0.5 * (H_gal.reshape(2 * K, 2 * K) + H_gal.reshape(2 * K, 2 * K).T)
        ev, U = np.linalg.eigh(H2)
        denom = np.where(np.abs(ev) < 1e-8, np.sign(ev + 1e-16) * 1e-8, ev)
        step = -(U @ ((U.T @ g_mw) / denom))
        nrm = float(np.linalg.norm(step))
        if nrm > 15.0:
            step *= 15.0 / nrm
        C = C + (step.reshape(K, 2) * inv_sm[None, :])

    xs = cos_mat @ C
    E_nodes = np.array([v_su(xs[j, 0], xs[j, 1]) for j in range(M + 1)])
    H_nodes = np.array([grad_hess_su(xs[j, 0], xs[j, 1])[2] for j in range(M + 1)])
    B_int = 0.5 * beta * float(np.sum((nu[:, None] ** 2) * (m[None, :] * (C ** 2))))
    S_tot = 0.5 * B_int + (beta / np.pi) * float(np.sum(w * E_nodes))
    H_mw = (inv_sm[None, :, None] * H_nodes) * inv_sm[None, None, :]
    J_win = 10
    n_max = 2 * J_win + 1
    cos_n = np.cos(np.outer(th, np.arange(n_max)))
    W_hat = np.einsum("j,jn,jab->nab", w, cos_n, H_mw) / np.pi
    side = 2 * J_win + 1
    L = np.zeros((side, 2, side, 2))
    for i_idx, j_mode in enumerate(range(-J_win, J_win + 1)):
        nu_j = 2.0 * np.pi * j_mode / beta
        for k_idx, k_mode in enumerate(range(-J_win, J_win + 1)):
            diff = abs(j_mode - k_mode)
            if diff < n_max:
                L[i_idx, :, k_idx, :] = W_hat[diff]
            if j_mode == k_mode:
                L[i_idx, [0, 1], k_idx, [0, 1]] += nu_j ** 2
    L2 = 0.5 * (L.reshape(2 * side, 2 * side) + L.reshape(2 * side, 2 * side).T)
    v_ph = np.zeros((side, 2))
    for i_idx, j_mode in enumerate(range(-J_win, J_win + 1)):
        aj = abs(j_mode)
        if 0 < aj < K:
            v_ph[i_idx, :] = (1.0 if j_mode > 0 else -1.0) * aj * np.sqrt(m) * C[aj, :]
    v_ph = v_ph.ravel()
    v_ph /= max(float(np.linalg.norm(v_ph)), 1e-15)
    U_f, _, _ = np.linalg.svd(v_ph[:, None], full_matrices=True)
    Q_perp = U_f[:, 1:]
    eigs_red = np.linalg.eigvalsh(0.5 * (Q_perp.T @ L2 @ Q_perp + (Q_perp.T @ L2 @ Q_perp).T))
    n_neg = int(np.sum(eigs_red < 0.0))
    ln_det_L = float(np.sum(np.log(np.abs(eigs_red))))
    ln_det_L0 = sum(4.0 * math.log((2.0 * np.pi * j / beta) ** 2) for j in range(1, J_win + 1))
    w0_eigs = np.linalg.eigvalsh(0.5 * (W_hat[0] + W_hat[0].T))
    ln_mat = 0.0
    for lam0 in w0_eigs:
        om = math.sqrt(abs(lam0))
        if om < 1e-10:
            continue
        full_p = math.log(math.sinh(0.5 * beta * om) / (0.5 * beta * om)) if lam0 > 0 else math.log(abs(math.sin(0.5 * beta * om) / (0.5 * beta * om)))
        win_p = sum(math.log(abs(1.0 + lam0 / ((2.0 * np.pi * j / beta) ** 2))) for j in range(1, J_win + 1))
        ln_mat += 2.0 * (full_p - win_p)
    log_det = -0.5 * (ln_det_L - ln_det_L0 + ln_mat) - 1.0 * math.log(beta)
    phase = 0.5 * (math.log(2.0 * np.pi) + math.log(max(B_int, 1e-30)))
    sinh_sum = math.log(2.0 * math.sinh(0.5 * beta * om_sym))
    ln_kappa = log_det + phase + sinh_sum - S_tot
    forces = np.array([grad_hess_su(s, u)[1] for s, u in xs])
    resid = (beta / np.pi) * cos_mat.T @ (w[:, None] * forces)
    resid[1:] += 0.5 * beta * nu[1:, None]**2 * (m[None, :] * C[1:, :])
    max_residual = float(np.max(np.abs(resid * inv_sm[None, :])))
    return {"S_tot": S_tot, "n_neg": n_neg, "ln_kappa": ln_kappa,
            "kappa": math.exp(ln_kappa), "max_residual": max_residual,
            "stationary_index_one": n_neg == 1 and max_residual < 1e-7}


def evaluate_surface_kinetics(e_r12_fn, kphi_ts: float, compute_spectral: bool = True):
    res_h2 = minimize(lambda r: e_r12_fn(14.0, float(r[0])), [1.401], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-9})
    if not res_h2.success:
        raise ArithmeticError(res_h2.message)
    r_h2 = float(res_h2.x[0])
    e_re = float(res_h2.fun)
    h = 4e-3
    k_h2 = (e_r12_fn(14.0, r_h2 + h) - 2.0 * e_re + e_r12_fn(14.0, r_h2 - h)) / (h * h)
    om_h2 = math.sqrt(max(k_h2, 1e-8) / (0.5 * M_H_AU))

    res_ts = minimize(lambda r: e_r12_fn(float(r[0]), float(r[0])), [1.757], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-9})
    if not res_ts.success:
        raise ArithmeticError(res_ts.message)
    r_ts = float(res_ts.x[0])
    e_ts = float(res_ts.fun)
    k_ss = (e_r12_fn(r_ts + h, r_ts + h) - 2.0 * e_ts + e_r12_fn(r_ts - h, r_ts - h)) / (h * h)
    k_uu = (e_r12_fn(r_ts - h, r_ts + h) - 2.0 * e_ts + e_r12_fn(r_ts + h, r_ts - h)) / (h * h)
    om_sym = math.sqrt(max(k_ss, 1e-8) / (2.0 * M_H_AU))
    om_b = math.sqrt(max(-k_uu, 1e-8) / ((2.0 / 3.0) * M_H_AU))
    om_bend = math.sqrt(max(kphi_ts, 1e-8) / (M_H_AU * (r_ts ** 2) / 6.0))
    Tc = om_b / (2.0 * math.pi * KB_HA_K)
    barrier_ha = e_ts - e_re

    u_grid = np.linspace(0.0, 3.0, 41)
    s_mep = np.empty_like(u_grid)
    v_mep = np.empty_like(u_grid)
    s_cur = r_ts
    for idx, u_val in enumerate(u_grid):
        rs = minimize(lambda sv: e_r12_fn(max(float(sv[0]) - u_val, 1.16), max(float(sv[0]) + u_val, 1.16)),
                      [max(s_cur, u_val + 1.38)], method="Nelder-Mead", options={"xatol": 1e-4, "maxiter": 60})
        if not rs.success:
            raise ArithmeticError(rs.message)
        s_cur = float(rs.x[0])
        s_mep[idx] = s_cur
        v_mep[idx] = float(rs.fun) - e_re
    ds_du = np.gradient(s_mep, u_grid)
    m_eff = (2.0 / 3.0) * M_H_AU + (2.0 * M_H_AU) * (ds_du ** 2)
    zpe_re = 0.5 * om_h2
    zpe_ts = 0.5 * om_sym + om_bend
    frac = np.clip(v_mep / max(barrier_ha, 1e-6), 0.0, 1.0)
    va_mep = v_mep + (zpe_re + frac * (zpe_ts - zpe_re))
    va_ts = barrier_ha + zpe_ts
    va_re = zpe_re

    def wkb_W(E_abs: float) -> float:
        if E_abs >= va_ts:
            return -2.0 * math.pi * (E_abs - va_ts) / om_b
        if E_abs <= va_mep[-1]:
            u_turn = float(u_grid[-1])
        else:
            idx = int(np.argmax(va_mep <= E_abs))
            if idx == 0:
                return 0.0
            t = (va_mep[idx - 1] - E_abs) / max(va_mep[idx - 1] - va_mep[idx], 1e-12)
            u_turn = float(u_grid[idx - 1] + t * (u_grid[idx] - u_grid[idx - 1]))
        n_q = 64
        th = (np.arange(n_q) + 0.5) * (0.5 * math.pi / n_q)
        us = u_turn * np.sin(th)
        va_u = np.interp(us, u_grid, va_mep)
        me_u = np.interp(us, u_grid, m_eff)
        integrand = np.sqrt(np.maximum(2.0 * me_u * (va_u - E_abs), 0.0)) * (u_turn * np.cos(th))
        return 4.0 * float(np.sum(integrand) * (0.5 * math.pi / n_q))

    mu_rel = (2.0 / 3.0) * M_H_AU
    I_h2 = 0.5 * M_H_AU * (r_h2 ** 2)
    I_ts = 2.0 * M_H_AU * (r_ts ** 2)
    nodes_gl, weights_gl = np.polynomial.legendre.leggauss(48)

    temps = [200.0, 250.0, 300.0, 350.0, 400.0]
    temp_out = {}
    for T_K in temps:
        beta = 1.0 / (KB_HA_K * T_K)
        q_trans_rel = (mu_rel / (2.0 * math.pi * beta)) ** 1.5
        q_rot_ratio = 2.0 * (I_ts / I_h2)
        q_vib_h2 = 1.0 / (2.0 * math.sinh(0.5 * beta * om_h2))
        q_vib_ts = (1.0 / (2.0 * math.sinh(0.5 * beta * om_sym))) * ((1.0 / (2.0 * math.sinh(0.5 * beta * om_bend))) ** 2)
        k_tst_au = (1.0 / (2.0 * math.pi * beta)) * (1.0 / q_trans_rel) * q_rot_ratio * (q_vib_ts / q_vib_h2) * math.exp(-beta * barrier_ha)

        def integrate_flux(a_e, b_e):
            mid = 0.5 * (a_e + b_e); half = 0.5 * (b_e - a_e)
            acc = 0.0
            for xi, wi in zip(nodes_gl, weights_gl):
                E_val = mid + half * float(xi)
                W_val = wkb_W(E_val)
                expo = -beta * (E_val - va_ts)
                if W_val > 50.0:
                    term = math.exp(expo - W_val)
                elif W_val < -50.0:
                    term = math.exp(expo)
                else:
                    term = math.exp(expo) / (1.0 + math.exp(W_val))
                acc += float(wi) * half * term
            return acc

        kappa_g = beta * (integrate_flux(va_re, va_ts) + integrate_flux(va_ts, va_ts + 14.0 / beta))
        sp_info = solve_2d_spectral_instanton(e_r12_fn, r_ts, e_ts, om_b, om_sym, T_K, K=16) if (compute_spectral and T_K < 0.92 * Tc) else None
        temp_out[T_K] = {
            "kappa": kappa_g,
            "ln_kappa": math.log(kappa_g),
            "k_tst_cm3_s": k_tst_au * AU_RATE_TO_CM3_S,
            "k_total_cm3_s": k_tst_au * kappa_g * AU_RATE_TO_CM3_S,
            "spectral_2d": sp_info,
        }

    return {
        "r_h2_bohr": r_h2,
        "r_ts_bohr": r_ts,
        "barrier_kcal": barrier_ha * HA_TO_KCAL,
        "om_h2_cm1": om_h2 * HA_TO_CM1,
        "om_sym_cm1": om_sym * HA_TO_CM1,
        "om_b_cm1": om_b * HA_TO_CM1,
        "om_bend_cm1": om_bend * HA_TO_CM1,
        "Tc_K": Tc,
        "k_uu_au": k_uu,
        "u_mep_bohr": u_grid.tolist(),
        "v_mep_kcal": (v_mep * HA_TO_KCAL).tolist(),
        "rates": temp_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dmc-json", required=True, help="Input 17-point qmcpackc DMC JSON")
    ap.add_argument("--grid-cache", required=True, help="Cache JSON for 2D PBE0+CCSD(T)/aug-cc-pVTZ spline grid")
    ap.add_argument("--recompute-grid", action="store_true", help="Replace the grid cache with fresh SCF solutions")
    ap.add_argument("--out-json", required=True, help="Output diagnostics JSON path")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--prior", choices=("recorded", "empirical"), default="recorded",
                    help="Center the log-scale penalty on the archived values or the data scales.")
    args = ap.parse_args()

    dmc_doc = json.loads(Path(args.dmc_json).read_text())
    recs = dmc_doc["records"]
    coords_list = [np.array(r["coords_bohr"], dtype=float) for r in recs]
    y_delta = np.array([r["delta_dmc_pbe0_ha"] for r in recs], dtype=float)
    sig_dmc = np.array([r["sigma_dmc_ha"] for r in recs], dtype=float)

    t0 = time.perf_counter()
    gp = HeteroscedasticSymDeltaGP(coords_list, y_delta, sig_dmc, prior=args.prior)
    gp_fit_s = time.perf_counter() - t0
    loo_rmse_kcal = math.sqrt(float(np.mean((gp.mu0 + gp.y - gp.loo_mean) ** 2))) * HA_TO_KCAL
    loo_rms_z = math.sqrt(float(np.mean(gp.loo_z ** 2)))

    for i, (r, c) in enumerate(zip(recs, coords_list)):
        m_gp, s_gp = gp.predict_q(inv_dist_features(c))
        r["gp_delta_mean_ha"] = m_gp
        r["gp_delta_std_ha"] = s_gp
        r["gp_loo_mean_ha"] = float(gp.loo_mean[i])
        r["gp_loo_z"] = float(gp.loo_z[i])

    grid_data = build_2d_surfaces(Path(args.grid_cache), recompute=args.recompute_grid)
    rg = np.array(grid_data["r_grid"])
    spl_pbe0 = RectBivariateSpline(rg, rg, np.array(grid_data["E_pbe0"]), kx=3, ky=3)
    spl_ccsdt = RectBivariateSpline(rg, rg, np.array(grid_data["E_ccsdt"]), kx=3, ky=3)

    dphi = 0.05
    kphi_gp = 2.0 * (gp.predict_r12(1.757, 1.757, dphi)[0] - gp.predict_r12(1.757, 1.757, 0.0)[0]) / (dphi ** 2)
    kphi_dmc = grid_data["kphi_pbe0"] + kphi_gp

    pbe0_props = evaluate_surface_kinetics(lambda r1, r2: spl_pbe0(r1, r2, grid=False).item(), grid_data["kphi_pbe0"], compute_spectral=True)
    ccsdt_props = evaluate_surface_kinetics(lambda r1, r2: spl_ccsdt(r1, r2, grid=False).item(), grid_data["kphi_ccsdt"], compute_spectral=True)
    dmc_gp_props = evaluate_surface_kinetics(lambda r1, r2: spl_pbe0(r1, r2, grid=False).item() + gp.predict_r12(r1, r2)[0], kphi_dmc, compute_spectral=True)

    alphas = gp.sample_posterior_alphas(n_draws=args.draws, seed=7)
    barriers_post, tc_post, kuu_post, mep_post = [], [], [], []
    rates_post = {T: [] for T in [200.0, 250.0, 300.0, 350.0, 400.0]}
    ln_k_post = {T: [] for T in [200.0, 250.0, 300.0, 350.0, 400.0]}
    for a_s in alphas:
        kphi_s = grid_data["kphi_pbe0"] + 2.0 * (
            gp.predict_r12(1.757, 1.757, dphi, alpha_vec=a_s)[0] - gp.predict_r12(1.757, 1.757, 0.0, alpha_vec=a_s)[0]
        ) / (dphi ** 2)
        pr = evaluate_surface_kinetics(
            lambda r1, r2, _a=a_s: spl_pbe0(r1, r2, grid=False).item() + gp.predict_r12(r1, r2, alpha_vec=_a)[0],
            kphi_s,
            compute_spectral=False,
        )
        barriers_post.append(pr["barrier_kcal"])
        tc_post.append(pr["Tc_K"])
        kuu_post.append(pr["k_uu_au"])
        mep_post.append(pr["v_mep_kcal"])
        for T in rates_post:
            rates_post[T].append(pr["rates"][T]["k_total_cm3_s"])
            ln_k_post[T].append(pr["rates"][T]["ln_kappa"])

    mep_post = np.array(mep_post)
    summary = {
        "prior": args.prior,
        "draws": args.draws,
        "rate_model": "relaxed-path WKB",
        "gp_sf_kcal": math.sqrt(gp.sf2) * HA_TO_KCAL,
        "gp_ell": gp.ell.tolist(),
        "gp_fit_s": gp_fit_s,
        "gp_loo_rmse_kcal": loo_rmse_kcal,
        "gp_loo_rms_z": loo_rms_z,
        "dmc_total_wall_s": sum(r["qmc_wall_s"] for r in recs),
        "dmc_evals": len(recs),
        "sig_dmc_saddle_ha": float(recs[3]["sigma_dmc_ha"]),
        "kuu_gp_std_au": float(np.std(kuu_post, ddof=1)),
        "pbe0": pbe0_props,
        "ccsdt": ccsdt_props,
        "dmc_gp": dmc_gp_props,
        "mep_post_lo95_kcal": np.percentile(mep_post, 2.5, axis=0).tolist(),
        "mep_post_hi95_kcal": np.percentile(mep_post, 97.5, axis=0).tolist(),
        "barrier_post_std_kcal": float(np.std(barriers_post, ddof=1)),
        "tc_post_std_K": float(np.std(tc_post, ddof=1)),
        "rates_post_ci95": {str(int(T)): [float(x) for x in np.percentile(rates_post[T], [2.5, 97.5])] for T in rates_post},
        "ln_kappa_post_ci95": {str(int(T)): [float(x) for x in np.percentile(ln_k_post[T], [2.5, 97.5])] for T in ln_k_post},
        "lit_exact_qd": {str(int(T)): v for T, v in LIT_H3_EXACT_QD.items()},
        "records": recs,
    }
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_path} (barrier={dmc_gp_props['barrier_kcal']:.3f}+/-{summary['barrier_post_std_kcal']:.3f} kcal/mol)", flush=True)


if __name__ == "__main__":
    main()
