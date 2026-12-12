#!/usr/bin/env python3
"""GPU-accelerated MLIP (MACE-OFF23-M float64 autograd Hessians, PET-MAD)
spectral cosine vs bordered ring-polymer instanton benchmark on Malonaldehyde (27 DOF),
H + CH4 (18 DOF), and H + H2 (9 DOF).
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

BOHR_TO_ANG = 0.529177210903
ANG_TO_BOHR = 1.0 / BOHR_TO_ANG
EV_TO_HA = 1.0 / 27.211386245988
HA_TO_KCAL = 627.5094740631
AMU_TO_ME = 1822.888486209
KB_HA_K = 3.1668115634556e-6
HA_TO_CM1 = 219474.63136320

MASS_AMU = {"H": 1.00794, "C": 12.011, "O": 15.9994}

MALO_SYMBOLS = ["O", "C", "C", "C", "O", "H", "H", "H", "H"]
MALO_TS_INIT_BOHR = np.array([
    0.15864544, 0.14373791, 0.0,
    2.24360763, 1.32082637, 0.0,
    4.58714519, 0.11734818, 0.0,
    4.63038836, -2.51678509, 0.0,
    2.65273777, -3.86641567, 0.0,
    0.87643031, -2.19050995, 0.0,
    2.16157338, 3.38341893, 0.0,
    6.31078418, 1.18935570, 0.0,
    6.44413698, -3.50234770, 0.0,
], dtype=float)

HCH4_SYMBOLS = ["H", "C", "H", "H", "H", "H"]
HCH4_TS_INIT_BOHR = np.array([
    2.71983088, 3.29910592, 2.82461446,
    0.96217012, 1.18328299, 0.99459563,
    -0.08207847, 0.09559063, 2.39388039,
    2.40144205, 0.12322452, -0.02339256,
    -0.19424723, 2.41448899, -0.17943943,
    3.57463457, 4.32809473, 3.71460807,
], dtype=float)


def inertia_tensor(x_bohr: np.ndarray, m_atom: np.ndarray) -> np.ndarray:
    pts = x_bohr.reshape(-1, 3)
    com = np.sum(m_atom[:, None] * pts, axis=0) / float(np.sum(m_atom))
    r = pts - com[None, :]
    I = np.zeros((3, 3), dtype=float)
    for a in range(len(m_atom)):
        I += m_atom[a] * (float(np.dot(r[a], r[a])) * np.eye(3) - np.outer(r[a], r[a]))
    return I


def log_abs_det3(I: np.ndarray) -> float:
    return math.log(abs(float(np.linalg.det(I))))


def eckart_basis(x_bohr: np.ndarray, masses: np.ndarray):
    d = len(masses)
    nat = d // 3
    m_atom = masses[0::3]
    pts = x_bohr.reshape(nat, 3)
    com = np.sum(m_atom[:, None] * pts, axis=0) / float(np.sum(m_atom))
    r = pts - com[None, :]
    I = inertia_tensor(x_bohr, m_atom)
    evals, evecs = np.linalg.eigh(I)
    cols = []
    for ax in range(3):
        v = np.zeros((nat, 3), dtype=float)
        v[:, ax] = np.sqrt(m_atom)
        cols.append(v.ravel())
    i_max = max(float(np.max(np.abs(evals))), 1e-30)
    log_i = 0.0
    for k in range(3):
        if evals[k] > 1e-10 * i_max:
            axis = evecs[:, k]
            v = np.cross(np.broadcast_to(axis, (nat, 3)), r) * np.sqrt(m_atom)[:, None]
            cols.append(v.ravel())
            log_i += math.log(float(evals[k]))
    Q, _ = np.linalg.qr(np.column_stack(cols))
    return Q, log_i


def saddle_spectrum(x_ts: np.ndarray, H_ts: np.ndarray, masses: np.ndarray):
    d = len(masses)
    inv_sm = 1.0 / np.sqrt(masses)
    Q_ext, log_i_ts = eckart_basis(x_ts, masses)
    n_ext = Q_ext.shape[1]
    P = np.eye(d) - Q_ext @ Q_ext.T
    H_mw = (inv_sm[:, None] * H_ts) * inv_sm[None, :]
    H_proj = 0.5 * (P @ H_mw @ P + (P @ H_mw @ P).T)
    evals, evecs = np.linalg.eigh(H_proj)
    drop = set(np.argsort(np.abs(evals))[:n_ext].tolist())
    keep_idx = [i for i in range(d) if i not in drop]
    vib_vals = evals[keep_idx]
    vib_vecs = evecs[:, keep_idx]
    order = np.argsort(vib_vals)
    vib_vals = vib_vals[order]
    vib_vecs = vib_vecs[:, order]
    n_neg = int(np.sum(vib_vals < -1e-10))
    lam_u = float(vib_vals[0])
    u_cart = inv_sm * vib_vecs[:, 0]
    u_cart /= max(float(np.linalg.norm(u_cart)), 1e-15)
    omega_b = math.sqrt(abs(lam_u)) if lam_u < 0.0 else 0.0
    return {
        "n_ext": n_ext,
        "n_neg": n_neg,
        "lam_unstable": lam_u,
        "omega_b": omega_b,
        "nu_b_cm1": omega_b * HA_TO_CM1,
        "Tc_K": omega_b / (2.0 * math.pi * KB_HA_K) if omega_b > 0 else 0.0,
        "stable_om": np.sqrt(np.maximum(vib_vals[1:], 0.0)),
        "u_unstable_cart": u_cart,
        "log_det_I_ts": log_i_ts,
        "Q_ext": Q_ext,
    }


def log_two_sinh(x: float) -> float:
    return x if x > 40.0 else math.log(2.0 * math.sinh(x))


class BasePes:
    def __init__(self, masses_au: np.ndarray, is_molecule: bool = True):
        self.masses_au = np.asarray(masses_au, dtype=float)
        self.dof = len(self.masses_au)
        self.is_molecule = is_molecule
        self.reset_counts()

    def reset_counts(self):
        self.e_calls = 0
        self.g_calls = 0
        self.h_calls = 0


class Eckart1DPes(BasePes):
    def __init__(self, V0: float = 0.015, a: float = 0.8, m: float = 1836.15267343):
        super().__init__(np.array([m]), is_molecule=False)
        self.V0 = V0
        self.a = a

    def energy_grad(self, x: np.ndarray):
        self.e_calls += 1; self.g_calls += 1
        q = float(x[0]); c = math.cosh(q / self.a); t = math.tanh(q / self.a)
        return self.V0 / (c * c), np.array([-2.0 * self.V0 * t / (self.a * c * c)])

    def hessian(self, x: np.ndarray):
        self.h_calls += 1
        q = float(x[0]); c = math.cosh(q / self.a); t = math.tanh(q / self.a)
        return np.array([[(2.0 * self.V0 / (self.a * self.a)) * (3.0 * t * t - 1.0) / (c * c)]])


class AsePesAu(BasePes):
    def __init__(self, symbols, calc, fd_step_bohr: float = 1e-3, use_analytic_hessian: bool = False):
        from ase import Atoms
        masses = np.repeat([MASS_AMU[s] * AMU_TO_ME for s in symbols], 3)
        super().__init__(masses, is_molecule=True)
        self.symbols = list(symbols)
        self.nat = len(symbols)
        self.calc = calc
        self.fd_step = fd_step_bohr
        self.use_analytic_hessian = use_analytic_hessian and hasattr(calc, "get_hessian")
        self._atoms = Atoms(symbols=self.symbols, positions=np.zeros((self.nat, 3)))
        self._atoms.calc = calc
        self._verified_hess = False

    def energy_grad(self, x_bohr: np.ndarray):
        self.e_calls += 1; self.g_calls += 1
        self._atoms.set_positions(x_bohr.reshape(self.nat, 3) * BOHR_TO_ANG)
        e_ha = float(self._atoms.get_potential_energy()) * EV_TO_HA
        g_ha_bohr = (-np.asarray(self._atoms.get_forces(), dtype=float) * (EV_TO_HA * BOHR_TO_ANG)).ravel()
        return e_ha, g_ha_bohr

    def hessian(self, x_bohr: np.ndarray):
        self.h_calls += 1
        d = self.dof
        if self.use_analytic_hessian:
            self._atoms.set_positions(x_bohr.reshape(self.nat, 3) * BOHR_TO_ANG)
            H = np.asarray(self.calc.get_hessian(self._atoms), dtype=float).reshape(d, d) * (EV_TO_HA * BOHR_TO_ANG * BOHR_TO_ANG)
            H = 0.5 * (H + H.T)
            if not self._verified_hess:
                h = 1e-3
                xp = x_bohr.copy(); xp[0] += h
                xm = x_bohr.copy(); xm[0] -= h
                _, gp = self.energy_grad(xp); _, gm = self.energy_grad(xm)
                err = float(np.max(np.abs(H[:, 0] - (gp - gm) / (2.0 * h))))
                assert err < 1e-3, f"Autograd Hessian mismatch: {err}"
                self._verified_hess = True
                self.e_calls -= 2; self.g_calls -= 2
            return H
        h = self.fd_step
        H = np.zeros((d, d), dtype=float)
        for i in range(d):
            xp = x_bohr.copy(); xp[i] += h
            xm = x_bohr.copy(); xm[i] -= h
            _, gp = self.energy_grad(xp); _, gm = self.energy_grad(xm)
            H[:, i] = (gp - gm) / (2.0 * h)
        return 0.5 * (H + H.T)


def find_saddle_rfo(pes: BasePes, x0: np.ndarray, max_iter: int = 40, tol_g: float = 3e-5, max_step: float = 0.12):
    x = x0.copy(); d = pes.dof; inv_sm = 1.0 / np.sqrt(pes.masses_au); gnorm = 1.0
    for _ in range(max_iter):
        _, g = pes.energy_grad(x); H = pes.hessian(x)
        if pes.is_molecule:
            Q_ext, _ = eckart_basis(x, pes.masses_au)
            _, evecs_p = np.linalg.eigh(np.eye(d) - Q_ext @ Q_ext.T)
            B = evecs_p[:, Q_ext.shape[1]:]
        else:
            B = np.eye(d)
        g_int = B.T @ (inv_sm * g)
        H_int = 0.5 * (B.T @ ((inv_sm[:, None] * H) * inv_sm[None, :]) @ B + (B.T @ ((inv_sm[:, None] * H) * inv_sm[None, :]) @ B).T)
        gnorm = float(np.max(np.abs(g_int)))
        ev, U = np.linalg.eigh(H_int)
        if gnorm < tol_g and int(np.sum(ev < -1e-10)) == 1:
            break
        g_m = U.T @ g_int
        lam_p = max(0.5 * (ev[0] + math.sqrt(ev[0] * ev[0] + 4.0 * g_m[0] * g_m[0])), ev[0] + 1e-6)
        step_m = np.zeros_like(ev); step_m[0] = -g_m[0] / (ev[0] - lam_p)
        m_sub = len(ev) - 1
        if m_sub > 0:
            aug = np.zeros((m_sub + 1, m_sub + 1))
            aug[:m_sub, :m_sub] = np.diag(ev[1:]); aug[:m_sub, m_sub] = g_m[1:]; aug[m_sub, :m_sub] = g_m[1:]
            lam_n = float(np.linalg.eigvalsh(aug)[0])
            denom = ev[1:] - lam_n
            denom = np.where(np.abs(denom) < 1e-6, np.sign(denom + 1e-12) * 1e-6, denom)
            step_m[1:] = -g_m[1:] / denom
        dx = inv_sm * (B @ (U @ step_m))
        nrm = float(np.linalg.norm(dx))
        if nrm > max_step:
            dx *= max_step / nrm
        x = x + dx
    e, _ = pes.energy_grad(x); H = pes.hessian(x)
    spec = saddle_spectrum(x, H, pes.masses_au) if pes.is_molecule else {
        "n_ext": 0, "n_neg": int(H[0, 0] < 0), "lam_unstable": float(H[0, 0] / pes.masses_au[0]),
        "omega_b": math.sqrt(abs(float(H[0, 0] / pes.masses_au[0]))),
        "nu_b_cm1": math.sqrt(abs(float(H[0, 0] / pes.masses_au[0]))) * HA_TO_CM1,
        "Tc_K": math.sqrt(abs(float(H[0, 0] / pes.masses_au[0]))) / (2.0 * math.pi * KB_HA_K),
        "stable_om": np.array([]), "u_unstable_cart": np.array([1.0]),
        "log_det_I_ts": 0.0, "Q_ext": np.zeros((1, 0)),
    }
    return x, e, H, spec, gnorm


def optimize_minimum(pes: BasePes, x0: np.ndarray, maxiter: int = 80):
    res = minimize(lambda x: pes.energy_grad(x), x0, jac=True, method="BFGS", options={"gtol": 1e-5, "maxiter": maxiter})
    return res.x, float(res.fun)


def _eval_cosine_action_grad(pes: BasePes, C: np.ndarray, beta: float, e_ts: float, M: int):
    K, d = C.shape; m = pes.masses_au
    th = np.linspace(0.0, np.pi, M + 1)
    w = np.full(M + 1, np.pi / M); w[0] *= 0.5; w[-1] *= 0.5
    cos_mat = np.cos(np.outer(th, np.arange(K)))
    xs = cos_mat @ C
    E_nodes = np.empty(M + 1); G_nodes = np.empty((M + 1, d))
    for j in range(M + 1):
        E_nodes[j], G_nodes[j] = pes.energy_grad(xs[j])
    nu = 2.0 * np.pi * np.arange(K) / beta
    B_int = 0.5 * beta * float(np.sum((nu[:, None] ** 2) * (m[None, :] * (C ** 2))))
    S_tot = 0.5 * B_int + (beta / np.pi) * float(np.sum(w * (E_nodes - e_ts)))
    grad_C = np.zeros_like(C)
    grad_C[1:, :] = 0.5 * beta * (nu[1:, None] ** 2) * (m[None, :] * C[1:, :])
    grad_C += (beta / np.pi) * (cos_mat.T @ (w[:, None] * G_nodes))
    return S_tot, B_int, grad_C, xs, E_nodes, th, w, cos_mat


def _cosine_newton_solve(pes: BasePes, x_ts: np.ndarray, e_ts: float, spec: dict, T_K: float, K: int = 12, C_init=None, max_iter: int = 16, tol_g: float = 2e-6):
    beta = 1.0 / (KB_HA_K * T_K); d = pes.dof; m = pes.masses_au; inv_sm = 1.0 / np.sqrt(m); M = 2 * K
    th = np.linspace(0.0, np.pi, M + 1); w = np.full(M + 1, np.pi / M); w[0] *= 0.5; w[-1] *= 0.5
    cos_mat = np.cos(np.outer(th, np.arange(K))); nu = 2.0 * np.pi * np.arange(K) / beta
    if C_init is None:
        C = np.zeros((K, d)); C[0] = x_ts.copy(); u = spec["u_unstable_cart"]
        def s_of_amp(amp):
            Ct = np.zeros((K, d)); Ct[0] = x_ts; Ct[1] = amp * u
            En = np.array([pes.energy_grad((cos_mat @ Ct)[j])[0] for j in range(M + 1)])
            return 0.25 * beta * (nu[1] ** 2) * float(np.sum(m * (amp * u) ** 2)) + (beta / np.pi) * float(np.sum(w * (En - e_ts)))
        best_amp, best_s, amp = 0.05, 1e30, 0.02
        while amp < 3.0:
            sv = s_of_amp(amp)
            if sv < best_s: best_s, best_amp = sv, amp
            elif sv > best_s + 0.05 and amp > 0.1: break
            amp *= 1.35
        lo, hi, gr = best_amp / 1.4, best_amp * 1.4, (math.sqrt(5.0) - 1.0) / 2.0
        for _ in range(8):
            a1, a2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
            if s_of_amp(a1) < s_of_amp(a2): hi = a2
            else: lo = a1
        C[1] = 0.5 * (lo + hi) * u
    else:
        C = np.zeros((K, d)); kc = min(K, C_init.shape[0]); C[:kc] = C_init[:kc]

    if pes.is_molecule:
        Q_ext = spec["Q_ext"]; n_ext = Q_ext.shape[1]
        _, ev0 = np.linalg.eigh(np.eye(d) - Q_ext @ Q_ext.T); B0 = ev0[:, n_ext:]
    else:
        n_ext, B0 = 0, np.eye(d)
    d0 = d - n_ext; gnorm = 1.0
    for _ in range(max_iter):
        _, _, grad_C, xs, _, _, _, _ = _eval_cosine_action_grad(pes, C, beta, e_ts, M)
        g_mw = grad_C * inv_sm[None, :]
        g_red = np.concatenate([B0.T @ g_mw[0]] + [g_mw[k] for k in range(1, K)])
        gnorm = float(np.max(np.abs(g_red)))
        if gnorm < tol_g: break
        H_nodes = np.array([pes.hessian(xs[j]) for j in range(M + 1)])
        wH = ((beta / np.pi) * w)[:, None, None] * ((inv_sm[None, :, None] * H_nodes) * inv_sm[None, None, :])
        H_gal = np.einsum("jk,jab,jl->kalb", cos_mat, wH, cos_mat)
        for k in range(1, K): H_gal[k, np.arange(d), k, np.arange(d)] += 0.5 * beta * (nu[k] ** 2)
        H_red = np.zeros((d0 + (K - 1) * d, d0 + (K - 1) * d))
        H_red[:d0, :d0] = B0.T @ H_gal[0, :, 0, :] @ B0
        for l in range(1, K):
            sl = slice(d0 + (l - 1) * d, d0 + l * d); blk = B0.T @ H_gal[0, :, l, :]
            H_red[:d0, sl] = blk; H_red[sl, :d0] = blk.T
        for k in range(1, K):
            sk = slice(d0 + (k - 1) * d, d0 + k * d)
            for l in range(1, K):
                H_red[sk, slice(d0 + (l - 1) * d, d0 + l * d)] = H_gal[k, :, l, :]
        ev, U = np.linalg.eigh(0.5 * (H_red + H_red.T))
        denom = np.where(np.abs(ev) < 1e-8, np.sign(ev + 1e-16) * 1e-8, ev)
        step_red = -(U @ ((U.T @ g_red) / denom))
        cap = 1.5 * math.sqrt(np.mean(m))
        if float(np.linalg.norm(step_red)) > cap: step_red *= cap / float(np.linalg.norm(step_red))
        dC_mw = np.zeros_like(C); dC_mw[0] = B0 @ step_red[:d0]
        for k in range(1, K): dC_mw[k] = step_red[d0 + (k - 1) * d : d0 + k * d]
        C = C + dC_mw * inv_sm[None, :]
        if float(np.linalg.norm(C[1])) < 1e-5: break
    return C, gnorm


def spectral_instanton_solve(pes: BasePes, x_ts: np.ndarray, e_ts: float, spec: dict, T_K: float, K: int = 12, J_win: int = 10, C_init=None):
    pes.reset_counts(); t0 = time.perf_counter()
    beta = 1.0 / (KB_HA_K * T_K); d = pes.dof; m = pes.masses_au; inv_sm = 1.0 / np.sqrt(m)
    C, gnorm = _cosine_newton_solve(pes, x_ts, e_ts, spec, T_K, K=K, C_init=C_init)
    M = 2 * K; S_tot, B_int, _, xs, _, th, w, _ = _eval_cosine_action_grad(pes, C, beta, e_ts, M)
    H_mw = (inv_sm[None, :, None] * np.array([pes.hessian(xs[j]) for j in range(M + 1)])) * inv_sm[None, None, :]
    n_max = 2 * J_win + 1; W_hat = np.einsum("j,jn,jab->nab", w, np.cos(np.outer(th, np.arange(n_max))), H_mw) / np.pi
    side = 2 * J_win + 1; L = np.zeros((side, d, side, d))
    for i_idx, jm in enumerate(range(-J_win, J_win + 1)):
        for k_idx, km in enumerate(range(-J_win, J_win + 1)):
            if abs(jm - km) < n_max: L[i_idx, :, k_idx, :] = W_hat[abs(jm - km)]
            if jm == km: L[i_idx, np.arange(d), k_idx, np.arange(d)] += (2.0 * np.pi * jm / beta) ** 2
    L2 = 0.5 * (L.reshape(side * d, side * d) + L.reshape(side * d, side * d).T)
    n_zero = spec["n_ext"] + 1; zero_cols = []
    if pes.is_molecule:
        nat = d // 3; m_atom = m[0::3]
        for ax in range(3):
            v = np.zeros((side, d)); vf = np.zeros((nat, 3)); vf[:, ax] = np.sqrt(m_atom); v[J_win, :] = vf.ravel(); zero_cols.append(v.ravel())
        pts = xs.reshape(M + 1, nat, 3); coms = np.sum(m_atom[None, :, None] * pts, axis=1) / float(np.sum(m_atom)); r_all = pts - coms[:, None, :]
        I_avg = sum((w[j] / np.pi) * inertia_tensor(xs[j], m_atom) for j in range(M + 1))
        evals_I, evecs_I = np.linalg.eigh(I_avg); imx = max(float(np.max(np.abs(evals_I))), 1e-30)
        for k in range(3):
            if evals_I[k] > 1e-10 * imx:
                rf = (np.cross(np.broadcast_to(evecs_I[:, k], (M + 1, nat, 3)), r_all) * np.sqrt(m_atom)[None, :, None]).reshape(M + 1, d)
                v = np.zeros((side, d))
                for i_idx, jm in enumerate(range(-J_win, J_win + 1)): v[i_idx, :] = (w * np.cos(abs(jm) * th)) @ rf / np.pi
                zero_cols.append(v.ravel())
        log_rot = 0.5 * (log_abs_det3(I_avg) - spec["log_det_I_ts"])
    else:
        log_rot = 0.0
    vp = np.zeros((side, d))
    for i_idx, jm in enumerate(range(-J_win, J_win + 1)):
        if 0 < abs(jm) < K: vp[i_idx, :] = (1.0 if jm > 0 else -1.0) * abs(jm) * np.sqrt(m) * C[abs(jm), :]
    zero_cols.append(vp.ravel())
    Qz, _ = np.linalg.qr(np.column_stack(zero_cols))
    Q_perp = np.linalg.svd(Qz, full_matrices=True)[0][:, n_zero:]
    eigs_red = np.linalg.eigvalsh(0.5 * (Q_perp.T @ L2 @ Q_perp + (Q_perp.T @ L2 @ Q_perp).T))
    ln_det_L = float(np.sum(np.log(np.abs(eigs_red))))
    ln_det_L0 = sum(2.0 * d * math.log((2.0 * np.pi * j / beta) ** 2) for j in range(1, J_win + 1))
    ln_mat = 0.0
    for lam0 in np.linalg.eigvalsh(0.5 * (W_hat[0] + W_hat[0].T)):
        if abs(lam0) < 1e-12: continue
        om = math.sqrt(abs(lam0))
        fp = (log_two_sinh(0.5 * beta * om) - math.log(beta * om)) if lam0 > 0 else math.log(abs(math.sin(0.5 * beta * om) / (0.5 * beta * om)))
        wp = sum(math.log(abs(1.0 + lam0 / ((2.0 * np.pi * j / beta) ** 2))) for j in range(1, J_win + 1))
        ln_mat += 2.0 * (fp - wp)
    ln_tail = 0.0
    for n in range(1, min(n_max, J_win + 1)):
        f2 = float(np.sum(W_hat[n] * W_hat[n]))
        if f2 < 1e-30: continue
        js = np.arange(J_win + 1, J_win + 500, dtype=float)
        ln_tail -= float(np.sum(1.0 / (((2.0 * np.pi * js / beta) ** 2) * ((2.0 * np.pi * (js + n) / beta) ** 2)))) * f2
    log_det = -0.5 * (ln_det_L - ln_det_L0 + ln_mat + ln_tail) - (d - n_zero) * math.log(beta)
    phase = 0.5 * (math.log(2.0 * np.pi) + math.log(max(B_int, 1e-30)))
    sinh_sum = sum(log_two_sinh(0.5 * beta * float(om)) for om in spec["stable_om"])
    ln_kappa = log_det + phase + log_rot + sinh_sum - S_tot
    return {
        "method": "spectral", "T_K": T_K, "K": K, "J": J_win, "S_tot": S_tot, "B_int": B_int,
        "n_neg": int(np.sum(eigs_red < 0.0)), "gnorm": gnorm, "log_det": log_det, "phase": phase,
        "log_rot": log_rot, "sinh_sum": sinh_sum, "ln_kappa": ln_kappa,
        "kappa": math.exp(min(max(ln_kappa, -500.0), 500.0)),
        "e_calls": pes.e_calls, "g_calls": pes.g_calls, "h_calls": pes.h_calls,
        "wall_s": time.perf_counter() - t0, "C": C,
    }


def ring_polymer_instanton_solve(pes: BasePes, x_ts: np.ndarray, e_ts: float, spec: dict, T_K: float, N_beads: int, C_seed: np.ndarray, max_iter: int = 10, tol_g: float = 2e-6):
    pes.reset_counts(); t0 = time.perf_counter()
    beta = 1.0 / (KB_HA_K * T_K); beta_N = beta / N_beads; d = pes.dof; m = pes.masses_au; sm = np.sqrt(m); inv_sm = 1.0 / sm
    m_half = N_beads // 2 + 1; X_half = np.cos(np.outer(2.0 * np.pi * np.arange(m_half) / N_beads, np.arange(C_seed.shape[0]))) @ C_seed
    w_half = np.full(m_half, 2.0); w_half[0] = 1.0; w_half[-1] = 1.0; s_spring = 1.0 / (beta_N ** 2)
    sw = np.sqrt(w_half)[:, None] * sm[None, :]; gnorm = 1.0
    for _ in range(max_iter):
        G_half = np.array([pes.energy_grad(X_half[j])[1] for j in range(m_half)])
        grad_half = np.zeros_like(X_half)
        for j in range(m_half):
            jm = 1 if j == 0 else j - 1; jp = m_half - 2 if j == m_half - 1 else j + 1
            grad_half[j] = w_half[j] * (G_half[j] + s_spring * m * (2.0 * X_half[j] - X_half[jm] - X_half[jp]))
        g_mw = (grad_half / sw).ravel()
        if pes.is_molecule:
            nat = d // 3; m_atom = m[0::3]; ext_cols = []
            for ax in range(3):
                v = np.zeros((m_half, nat, 3)); v[:, :, ax] = np.sqrt(w_half)[:, None] * np.sqrt(m_atom)[None, :]; ext_cols.append(v.ravel())
            pts = X_half.reshape(m_half, nat, 3); coms = np.sum(m_atom[None, :, None] * pts, axis=1) / float(np.sum(m_atom)); r = pts - coms[:, None, :]
            I_avg = sum((w_half[j] / N_beads) * inertia_tensor(X_half[j], m_atom) for j in range(m_half))
            evals_I, evecs_I = np.linalg.eigh(I_avg); imx = max(float(np.max(np.abs(evals_I))), 1e-30)
            for k in range(3):
                if evals_I[k] > 1e-10 * imx:
                    ext_cols.append((np.cross(np.broadcast_to(evecs_I[:, k], (m_half, nat, 3)), r) * (np.sqrt(w_half)[:, None, None] * np.sqrt(m_atom)[None, :, None])).ravel())
            Q_half, _ = np.linalg.qr(np.column_stack(ext_cols))
            g_proj = g_mw - Q_half @ (Q_half.T @ g_mw)
        else:
            Q_half = np.zeros((m_half * d, 0)); g_proj = g_mw
        gnorm = float(np.max(np.abs(g_proj))) * beta_N
        if gnorm < tol_g: break
        H_half = np.array([pes.hessian(X_half[j]) for j in range(m_half)])
        H_ring = np.zeros((m_half * d, m_half * d))
        for j in range(m_half):
            sl = slice(j * d, (j + 1) * d)
            H_ring[sl, sl] = (inv_sm[:, None] * H_half[j]) * inv_sm[None, :] + 2.0 * s_spring * np.eye(d)
            if j + 1 < m_half:
                slp = slice((j + 1) * d, (j + 2) * d); ce = -2.0 * s_spring / math.sqrt(w_half[j] * w_half[j + 1])
                H_ring[sl, slp] = ce * np.eye(d); H_ring[slp, sl] = ce * np.eye(d)
        if Q_half.shape[1] > 0:
            Qp = np.linalg.svd(Q_half, full_matrices=True)[0][:, Q_half.shape[1]:]
            ev, U = np.linalg.eigh(0.5 * (Qp.T @ H_ring @ Qp + (Qp.T @ H_ring @ Qp).T))
            step = Qp @ (-(U @ ((U.T @ (Qp.T @ g_mw)) / np.where(np.abs(ev) < 1e-8, np.sign(ev + 1e-16) * 1e-8, ev))))
        else:
            ev, U = np.linalg.eigh(0.5 * (H_ring + H_ring.T))
            step = -(U @ ((U.T @ g_mw) / np.where(np.abs(ev) < 1e-8, np.sign(ev + 1e-16) * 1e-8, ev)))
        dX = step.reshape(m_half, d) / sw
        if float(np.linalg.norm(dX)) > 0.3 * math.sqrt(m_half): dX *= (0.3 * math.sqrt(m_half)) / float(np.linalg.norm(dX))
        X_half = X_half + dX

    idx_full = [j if j < m_half else N_beads - j for j in range(N_beads)]
    X_full = X_half[idx_full]
    E_full = np.array([pes.energy_grad(X_half[j])[0] for j in range(m_half)])[idx_full]
    H_full = np.array([pes.hessian(X_half[j]) for j in range(m_half)])[idx_full]
    B_N = float(np.sum(((np.roll(X_full, -1, axis=0) - X_full) ** 2) * m[None, :]))
    S_N = beta_N * float(np.sum(E_full - e_ts)) + 0.5 * B_N / beta_N
    U2 = np.zeros((N_beads * d, N_beads * d))
    for j in range(N_beads):
        sl = slice(j * d, (j + 1) * d); sln = slice(((j + 1) % N_beads) * d, (((j + 1) % N_beads) + 1) * d)
        U2[sl, sl] = (inv_sm[:, None] * H_full[j]) * inv_sm[None, :] + 2.0 * s_spring * np.eye(d)
        U2[sl, sln] = -s_spring * np.eye(d); U2[sln, sl] = -s_spring * np.eye(d)
    zero_cols = []
    if pes.is_molecule:
        nat = d // 3; m_atom = m[0::3]
        for ax in range(3):
            v = np.zeros((N_beads, nat, 3)); v[:, :, ax] = np.sqrt(m_atom)[None, :]; zero_cols.append(v.ravel())
        pts = X_full.reshape(N_beads, nat, 3); coms = np.sum(m_atom[None, :, None] * pts, axis=1) / float(np.sum(m_atom)); r = pts - coms[:, None, :]
        I_avg = sum(inertia_tensor(X_full[j], m_atom) for j in range(N_beads)) / N_beads
        evals_I, evecs_I = np.linalg.eigh(I_avg); imx = max(float(np.max(np.abs(evals_I))), 1e-30)
        for k in range(3):
            if evals_I[k] > 1e-10 * imx:
                zero_cols.append((np.cross(np.broadcast_to(evecs_I[:, k], (N_beads, nat, 3)), r) * np.sqrt(m_atom)[None, :, None]).ravel())
        log_rot = 0.5 * (log_abs_det3(I_avg) - spec["log_det_I_ts"])
    else:
        log_rot = 0.0
    zero_cols.append(((np.roll(X_full, -1, axis=0) - np.roll(X_full, 1, axis=0)) * sm[None, :]).ravel())
    Qz, _ = np.linalg.qr(np.column_stack(zero_cols)); n_zero = Qz.shape[1]
    Qp = np.linalg.svd(Qz, full_matrices=True)[0][:, n_zero:]
    eigs_red = np.linalg.eigvalsh(0.5 * (Qp.T @ U2 @ Qp + (Qp.T @ U2 @ Qp).T))
    sinh_sum = sum(log_two_sinh(0.5 * beta * float(om)) for om in spec["stable_om"])
    ln_kappa_N = (
        n_zero * math.log(N_beads) - (N_beads * d - n_zero) * math.log(beta_N)
        - 0.5 * float(np.sum(np.log(np.abs(eigs_red))))
        + 0.5 * math.log(2.0 * np.pi * N_beads * B_N / beta) + log_rot + sinh_sum - S_N
    )
    return {
        "method": f"bead_N{N_beads}", "N": N_beads, "T_K": T_K, "S_N": S_N, "B_N": B_N,
        "n_neg": int(np.sum(eigs_red < 0.0)), "gnorm": gnorm, "log_rot": log_rot,
        "ln_kappa": ln_kappa_N, "kappa": math.exp(min(max(ln_kappa_N, -500.0), 500.0)),
        "e_calls": pes.e_calls, "g_calls": pes.g_calls, "h_calls": pes.h_calls,
        "wall_s": time.perf_counter() - t0,
    }


def self_check_eckart() -> None:
    pes = Eckart1DPes()
    x_ts, e_ts, _, spec, _ = find_saddle_rfo(pes, np.array([0.0]))
    T_K = 0.6 * spec["Tc_K"]
    sp = spectral_instanton_solve(pes, x_ts, e_ts, spec, T_K, K=20, J_win=10)
    b32 = ring_polymer_instanton_solve(pes, x_ts, e_ts, spec, T_K, 32, sp["C"])
    b64 = ring_polymer_instanton_solve(pes, x_ts, e_ts, spec, T_K, 64, sp["C"])
    extrap = (4.0 * b64["ln_kappa"] - b32["ln_kappa"]) / 3.0
    assert sp["n_neg"] == 1 and b32["n_neg"] == 1 and b64["n_neg"] == 1
    assert abs(sp["ln_kappa"] - extrap) < 5e-4


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", required=True, help="Output JSON path")
    args = ap.parse_args()

    import torch
    from mace.calculators import mace_off
    from pet_mad.calculator import PETMADCalculator

    device = "cuda" if torch.cuda.is_available() else "cpu"
    self_check_eckart()
    models = [
        ("MACE-OFF23-M", mace_off(model="medium", device=device, default_dtype="float64"), True),
        ("PET-MAD", PETMADCalculator(version="latest", device=device), False),
    ]
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = {"device": device, "models": {}}

    for mname, calc, use_ad in models:
        out["models"][mname] = {}
        h3_pes = AsePesAu(["H", "H", "H"], calc, use_analytic_hessian=use_ad)
        _, e_h3_r = optimize_minimum(h3_pes, np.array([0, 0, -8.0 * ANG_TO_BOHR, 0, 0, 0, 0, 0, 0.7414 * ANG_TO_BOHR]), maxiter=40)
        e_h3_ts, _ = h3_pes.energy_grad(np.array([0, 0, -0.9297 * ANG_TO_BOHR, 0, 0, 0, 0, 0, 0.9297 * ANG_TO_BOHR]))
        out["models"][mname]["H+H2_V_barrier_kcal"] = (e_h3_ts - e_h3_r) * HA_TO_KCAL

        for sys_name, syms, x_init, temps in (
            ("Malonaldehyde", MALO_SYMBOLS, MALO_TS_INIT_BOHR, [600.0, 500.0, 420.0, 150.0, 125.0]),
            ("H+CH4", HCH4_SYMBOLS, HCH4_TS_INIT_BOHR, [250.0, 200.0, 150.0]),
        ):
            t_setup = time.perf_counter()
            pes = AsePesAu(syms, calc, use_analytic_hessian=use_ad)
            x_ts, e_ts, _, spec, g_ts = find_saddle_rfo(pes, x_init)
            if sys_name == "Malonaldehyde":
                _, e_r = optimize_minimum(pes, x_ts + 0.35 * spec["u_unstable_cart"], maxiter=60)
            else:
                xr0 = x_ts.copy().reshape(6, 3); dv = xr0[5] - xr0[1]; dv /= np.linalg.norm(dv); xr0[5] = xr0[1] + 15.0 * dv
                _, e_r = optimize_minimum(pes, xr0.ravel(), maxiter=60)
            v_bar = (e_ts - e_r) * HA_TO_KCAL
            sys_rec = {"V_barrier_kcal": v_bar, "nu_b_cm1": spec["nu_b_cm1"], "Tc_K": spec["Tc_K"],
                       "n_neg_ts": spec["n_neg"], "g_ts": g_ts, "setup_s": time.perf_counter() - t_setup, "runs": []}
            if spec["n_neg"] != 1 or v_bar <= 0.1:
                out["models"][mname][sys_name] = sys_rec
                out_path.write_text(json.dumps(out, indent=2) + "\n")
                continue
            Tc = spec["Tc_K"]
            valid_temps = sorted([T for T in temps if 0.50 * Tc <= T <= 0.90 * Tc], reverse=True) or [round(Tc * 0.75 / 10.0) * 10.0]
            C_prev = None
            for idx_t, T_K in enumerate(valid_temps):
                sp = spectral_instanton_solve(pes, x_ts, e_ts, spec, T_K, K=12, J_win=10, C_init=C_prev)
                if sp["n_neg"] == 1: C_prev = sp["C"]
                rec_T = {k: v for k, v in sp.items() if k != "C"}; rec_T["beads"] = []
                if sp["n_neg"] == 1 and (idx_t == len(valid_temps) - 1 or len(valid_temps) == 1):
                    for Nb in (16, 32, 64):
                        rec_T["beads"].append(ring_polymer_instanton_solve(pes, x_ts, e_ts, spec, T_K, Nb, sp["C"]))
                sys_rec["runs"].append(rec_T)
            out["models"][mname][sys_name] = sys_rec
            out_path.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
