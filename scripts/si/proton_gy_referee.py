#!/usr/bin/env python3
"""Pure-mpmath parity-separated Gel'fand-Yaglom referee on CoupledWell.

Solves the CoupledWell instanton orbit on [0, beta/4] directly in mpmath with
zero float64 inputs, propagates the Dirichlet and Neumann Lagrangian frames on
geometric N-ladders with analytic time-translation removal, locates the negative
Neumann eigenvalue via bracketed root-finding, and verifies convergence under
both step refinement and digit doubling.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import time
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parents[2]

KB_STR = "3.1668152e-6"
AMU_STR = "1822.8885"
PROTON_MASS_AMU_STR = "1.00782503"


def display_output_path(path: Path) -> Path:
    resolved = path.resolve()
    root_resolved = ROOT.resolve()
    return resolved.relative_to(root_resolved) if resolved.is_relative_to(root_resolved) else path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_constants(temperature_str: str) -> dict:
    kb = mp.mpf(KB_STR)
    t_kelvin = mp.mpf(temperature_str)
    beta = mp.mpf(1) / (kb * t_kelvin)
    mass = mp.mpf(AMU_STR) * mp.mpf(PROTON_MASS_AMU_STR)
    x0 = mp.mpf(5)
    v0 = mp.mpf(1)
    spring = (mp.mpf(8) * v0) / (x0 * x0)
    alpha = mp.mpf(1) / x0
    inv_m = mp.mpf(1) / mass
    c1 = -mp.mpf(4) * v0 * alpha * alpha
    c3 = mp.mpf(4) * v0 * (alpha**4) + mp.mpf(2) * alpha * alpha * spring
    cxy = -mp.mpf(2) * alpha * spring
    h0_c = -mp.mpf(4) * v0 * alpha * alpha
    h2_c = mp.mpf(12) * v0 * (alpha**4) + mp.mpf(6) * alpha * alpha * spring
    return {
        "beta": beta,
        "mass": mass,
        "x0": x0,
        "v0": v0,
        "spring": spring,
        "alpha": alpha,
        "inv_m": inv_m,
        "c1": c1,
        "c3": c3,
        "cxy": cxy,
        "h0_c": h0_c,
        "h2_c": h2_c,
    }


def taylor_degree_for(dps: int, h_sub: mp.mpf, consts: dict) -> int:
    omega_high = mp.sqrt(consts["spring"] * consts["inv_m"])
    log10_wh = mp.log10(omega_high * h_sub)
    log10_fac = mp.mpf(0)
    target = -(dps + 12)
    deg = 1
    while True:
        log10_fac += mp.log10(deg)
        if deg * log10_wh - log10_fac < target:
            return deg + 2
        deg += 1


def taylor_coeffs(
    x0_v: mp.mpf,
    y0_v: mp.mpf,
    vx0_v: mp.mpf,
    vy0_v: mp.mpf,
    deg: int,
    consts: dict,
) -> tuple[list[mp.mpf], list[mp.mpf], list[mp.mpf]]:
    zero = mp.mpf(0)
    x = [zero] * (deg + 1)
    y = [zero] * (deg + 1)
    x[0] = x0_v
    x[1] = vx0_v
    y[0] = y0_v
    y[1] = vy0_v
    x2 = [zero] * (deg + 1)
    x3 = [zero] * (deg + 1)
    c1 = consts["c1"]
    c3 = consts["c3"]
    cxy = consts["cxy"]
    spring = consts["spring"]
    alpha = consts["alpha"]
    inv_m = consts["inv_m"]
    for k in range(deg - 1):
        s_x2 = zero
        s_x3 = zero
        s_xy = zero
        for i in range(k + 1):
            xi = x[i]
            xki = x[k - i]
            s_x2 += xi * xki
            s_xy += xi * y[k - i]
        x2[k] = s_x2
        for i in range(k + 1):
            s_x3 += x2[i] * x[k - i]
        x3[k] = s_x3
        gx_k = c1 * x[k] + c3 * s_x3 + cxy * s_xy
        gy_k = spring * (y[k] - alpha * s_x2)
        fac = inv_m / ((k + 1) * (k + 2))
        x[k + 2] = gx_k * fac
        y[k + 2] = gy_k * fac
    return x, y, x2


def eval_val_deriv(poly: list[mp.mpf], t: mp.mpf) -> tuple[mp.mpf, mp.mpf]:
    val = mp.mpf(0)
    der = mp.mpf(0)
    for k in range(len(poly) - 1, -1, -1):
        val = val * t + poly[k]
        if k >= 1:
            der = der * t + k * poly[k]
    return val, der


def taylor_step(
    z: list[mp.mpf],
    h: mp.mpf,
    deg: int,
    consts: dict,
) -> tuple[list[mp.mpf], list[list[mp.mpf]]]:
    x, y, x2 = taylor_coeffs(z[0], z[1], z[2], z[3], deg, consts)
    xv, vxv = eval_val_deriv(x, h)
    yv, vyv = eval_val_deriv(y, h)
    cxy = consts["cxy"]
    h0_c = consts["h0_c"]
    h2_c = consts["h2_c"]
    spring = consts["spring"]
    inv_m = consts["inv_m"]
    hxx = [cxy * y[k] + h2_c * x2[k] for k in range(deg - 1)]
    hxx[0] += h0_c
    hxy = [cxy * x[k] for k in range(deg - 1)]
    zero = mp.mpf(0)
    one = mp.mpf(1)
    cols = []
    for c_idx in range(4):
        dx = [zero] * (deg + 1)
        dy = [zero] * (deg + 1)
        if c_idx == 0:
            dx[0] = one
        elif c_idx == 1:
            dy[0] = one
        elif c_idx == 2:
            dx[1] = one
        else:
            dy[1] = one
        for k in range(deg - 1):
            fx = zero
            fy = zero
            for i in range(k + 1):
                dxi = dx[k - i]
                fx += hxx[i] * dxi + hxy[i] * dy[k - i]
                fy += hxy[i] * dxi
            fy += spring * dy[k]
            fac = inv_m / ((k + 1) * (k + 2))
            dx[k + 2] = fx * fac
            dy[k + 2] = fy * fac
        dxv, dvxv = eval_val_deriv(dx, h)
        dyv, dvyv = eval_val_deriv(dy, h)
        cols.append([dxv, dyv, dvxv, dvyv])
    jac = [[cols[c][r] for c in range(4)] for r in range(4)]
    return [xv, yv, vxv, vyv], jac


def solve_banded_newton(
    j_list: list[list[list[mp.mpf]]],
    rhs_blocks: list[list[mp.mpf]],
) -> list[mp.mpf]:
    m_shoot = len(j_list)
    n_eq = 4 * m_shoot
    rows: list[dict[int, mp.mpf]] = []
    b = [mp.mpf(0)] * n_eq
    zero = mp.mpf(0)
    one = mp.mpf(1)
    for i in range(m_shoot):
        j_i = j_list[i]
        for r in range(4):
            row_idx = 4 * i + r
            b[row_idx] = rhs_blocks[i][r]
            d: dict[int, mp.mpf] = {}
            if i == 0:
                d[0] = j_i[r][0]
                d[1] = j_i[r][1]
            else:
                c0 = 2 + 4 * (i - 1)
                for c in range(4):
                    d[c0 + c] = j_i[r][c]
            if i + 1 == m_shoot:
                if r == 1:
                    d[n_eq - 2] = -one
                if r == 2:
                    d[n_eq - 1] = -one
            else:
                d[2 + 4 * i + r] = -one
            rows.append(d)
    for k in range(n_eq):
        piv = k
        best = abs(rows[k].get(k, zero))
        for i in range(k + 1, min(n_eq, k + 8)):
            v = abs(rows[i].get(k, zero))
            if v > best:
                best = v
                piv = i
        if best == zero:
            raise RuntimeError("singular Jacobian in multiple shooting Newton")
        if piv != k:
            rows[k], rows[piv] = rows[piv], rows[k]
            b[k], b[piv] = b[piv], b[k]
        ak = rows[k][k]
        for i in range(k + 1, min(n_eq, k + 8)):
            if k not in rows[i]:
                continue
            fac = rows[i][k] / ak
            if fac != zero:
                for c, val in rows[k].items():
                    if c > k:
                        nv = rows[i].get(c, zero) - fac * val
                        if nv != zero:
                            rows[i][c] = nv
                        elif c in rows[i]:
                            del rows[i][c]
            del rows[i][k]
            b[i] -= fac * b[k]
    sol = [zero] * n_eq
    for k in range(n_eq - 1, -1, -1):
        s = b[k]
        for c, val in rows[k].items():
            if c > k:
                s -= val * sol[c]
        sol[k] = s / rows[k][k]
    return sol


def shoot_interval(
    z_start: list[mp.mpf],
    h_sub: mp.mpf,
    substeps: int,
    deg: int,
    consts: dict,
) -> tuple[list[mp.mpf], list[list[mp.mpf]]]:
    z = list(z_start)
    j_tot = [[mp.mpf(1 if r == c else 0) for c in range(4)] for r in range(4)]
    for _ in range(substeps):
        z, j_step = taylor_step(z, h_sub, deg, consts)
        j_tot = [
            [
                j_step[r][0] * j_tot[0][c]
                + j_step[r][1] * j_tot[1][c]
                + j_step[r][2] * j_tot[2][c]
                + j_step[r][3] * j_tot[3][c]
                for c in range(4)
            ]
            for r in range(4)
        ]
    return z, j_tot


def solve_orbit_staged(
    temperature_str: str,
    target_dps: int,
    n_panels: int,
    m_shoot: int,
    initial_z: list[list[mp.mpf]] | None = None,
) -> tuple[list[list[mp.mpf]], mp.mpf, int]:
    if n_panels % m_shoot != 0:
        raise ValueError("n_panels must be a multiple of m_shoot")
    substeps = n_panels // m_shoot
    stages = []
    if initial_z is None:
        d_cur = 40
        while d_cur < target_dps:
            stages.append(d_cur)
            d_cur *= 2
        stages.append(target_dps)
    else:
        stages = [target_dps]

    mp.mp.dps = stages[0]
    consts = setup_constants(temperature_str)
    l_quarter = consts["beta"] / 4
    dt = l_quarter / m_shoot
    if initial_z is None:
        kappa_k = mp.sqrt(consts["v0"] * consts["inv_m"]) / consts["x0"]
        x0 = consts["x0"]
        alpha = consts["alpha"]
        z_nodes: list[list[mp.mpf]] = []
        for i in range(m_shoot + 1):
            tau = i * dt
            th = mp.tanh(kappa_k * (l_quarter - tau))
            sech2 = 1 - th * th
            xi = x0 * th
            vxi = -x0 * kappa_k * sech2
            z_nodes.append([xi, alpha * xi * xi, vxi, 2 * alpha * xi * vxi])
        z_nodes[0][2] = mp.mpf(0)
        z_nodes[0][3] = mp.mpf(0)
        z_nodes[m_shoot][0] = mp.mpf(0)
        z_nodes[m_shoot][3] = mp.mpf(0)
    else:
        z_nodes = [[+v for v in row] for row in initial_z]

    max_res = mp.mpf(0)
    deg = 0
    for st_dps in stages:
        mp.mp.dps = st_dps
        consts = setup_constants(temperature_str)
        l_quarter = consts["beta"] / 4
        dt = l_quarter / m_shoot
        h_sub = dt / substeps
        deg = taylor_degree_for(st_dps, h_sub, consts)
        z_nodes = [[+v for v in row] for row in z_nodes]
        stop_tol = mp.mpf(4 * m_shoot) * mp.eps * l_quarter * mp.mpf(10)
        prev_res = mp.inf
        step = 0
        while True:
            j_list = []
            rhs_blocks = []
            max_res = mp.mpf(0)
            for i in range(m_shoot):
                z_end, j_i = shoot_interval(z_nodes[i], h_sub, substeps, deg, consts)
                res = [z_nodes[i + 1][r] - z_end[r] for r in range(4)]
                for v in res:
                    if not mp.isfinite(v):
                        raise RuntimeError("non-finite orbit shooting residual")
                    max_res = max(max_res, abs(v))
                j_list.append(j_i)
                rhs_blocks.append(res)
            if max_res <= stop_tol:
                break
            if step > 1 and max_res >= prev_res:
                raise RuntimeError(
                    f"orbit Newton stagnated at stage dps={st_dps}: {max_res} >= {prev_res}"
                )
            prev_res = max_res
            dx = solve_banded_newton(j_list, rhs_blocks)
            z_nodes[0][0] += dx[0]
            z_nodes[0][1] += dx[1]
            for i in range(1, m_shoot):
                c0 = 2 + 4 * (i - 1)
                for c in range(4):
                    z_nodes[i][c] += dx[c0 + c]
            z_nodes[m_shoot][1] += dx[-2]
            z_nodes[m_shoot][2] += dx[-1]
            step += 1
    return z_nodes, max_res, deg


def poly_sq(p: list[mp.mpf], max_deg: int) -> list[mp.mpf]:
    zero = mp.mpf(0)
    out = [zero] * (2 * max_deg + 1)
    for i in range(max_deg + 1):
        pi = p[i]
        if pi == zero:
            continue
        for j in range(max_deg + 1):
            out[i + j] += pi * p[j]
    return out


def integrate_poly(p: list[mp.mpf], h: mp.mpf) -> mp.mpf:
    s = mp.mpf(0)
    hp = h
    for k, c in enumerate(p):
        s += c * hp / (k + 1)
        hp *= h
    return s


def orthonormalise(top: list[list[mp.mpf]], bottom: list[list[mp.mpf]]) -> mp.mpf:
    log_det = mp.mpf(0)
    for j in range(2):
        for _ in range(2):
            for i in range(j):
                dot = (
                    top[i][0] * top[j][0]
                    + top[i][1] * top[j][1]
                    + bottom[i][0] * bottom[j][0]
                    + bottom[i][1] * bottom[j][1]
                )
                for a in range(2):
                    top[j][a] -= dot * top[i][a]
                    bottom[j][a] -= dot * bottom[i][a]
        norm2 = (
            top[j][0] * top[j][0]
            + top[j][1] * top[j][1]
            + bottom[j][0] * bottom[j][0]
            + bottom[j][1] * bottom[j][1]
        )
        if norm2 <= 0:
            raise RuntimeError("propagated Lagrangian frame collapsed")
        norm = mp.sqrt(norm2)
        log_det += mp.log(norm)
        for a in range(2):
            top[j][a] /= norm
            bottom[j][a] /= norm
    return log_det


class NonFiniteValue(RuntimeError):
    """A determinant or scale the bracket logic reads is NaN or infinite."""


def require_finite(value, what: str):
    """Return `value`, refusing NaN and the infinities.

    A NaN compares false against everything, so a sign test on it neither
    brackets nor rejects a root; every determinant the bracket logic uses goes
    through here first.
    """
    if not mp.isfinite(value):
        raise NonFiniteValue(f"{what} is not finite: {value}")
    return value


def isolate_bracketed_root(
    fn,
    lo: mp.mpf,
    hi: mp.mpf,
    rel_tol: mp.mpf,
) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    """Isolate a sign-changing root inside [lo, hi] without returning an open bracket."""
    if not (lo < hi):
        raise ValueError(f"invalid initial bracket [{lo}, {hi}]")
    flo = require_finite(fn(lo), "function at the lower end")
    fhi = require_finite(fn(hi), "function at the upper end")
    if flo * fhi >= 0:
        raise RuntimeError(f"root is not bracketed: flo={flo}, fhi={fhi}")
    step_idx = 0
    while True:
        mid = (lo + hi) / 2
        if (hi - lo) <= abs(mid) * rel_tol:
            return mid, lo, hi
        if step_idx % 2 == 0 and fhi != flo:
            c = hi - fhi * (hi - lo) / (fhi - flo)
            if not (lo < c < hi):
                c = mid
        else:
            c = mid
        fc = require_finite(fn(c), "function at the trial point")
        if fc == 0:
            # Never exit early on fc == 0 while the bracket is open; tighten to a
            # closed sign-changing bracket around `c` within rel_tol.
            half_w = max(abs(c) * rel_tol / 4, abs(c) * mp.eps * 8)
            tightened = False
            while half_w < (hi - lo) / 2:
                p_lo = max(lo, c - half_w)
                p_hi = min(hi, c + half_w)
                if p_lo < p_hi:
                    f_plo = require_finite(fn(p_lo), "function at the tightened lower end")
                    f_phi = require_finite(fn(p_hi), "function at the tightened upper end")
                    if f_plo * f_phi < 0:
                        lo, flo = p_lo, f_plo
                        hi, fhi = p_hi, f_phi
                        tightened = True
                        break
                half_w *= 2
            if tightened and (hi - lo) <= abs(c) * rel_tol:
                return c, lo, hi
            if not tightened:
                # If no tighter sign change exists down to working precision,
                # continue bisection on a nonzero midpoint or raise if stalled.
                if mid == lo or mid == hi:
                    raise RuntimeError("root bracket collapsed without resolving sign change")
                c = mid
                fc = require_finite(fn(c), "function at the midpoint")
                if fc == 0:
                    raise RuntimeError("function vanished across entire bracket before meeting rel_tol")
            else:
                step_idx += 1
                continue
        if fc * flo < 0:
            hi, fhi = c, fc
        else:
            lo, flo = c, fc
        step_idx += 1


def bracket_negative_mode(
    eval_neumann_det,
    lam0: mp.mpf,
    max_abs_w: mp.mpf,
    n_panels: int,
) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    """Sign-changing bracket and root tolerance for the negative Neumann mode.

    A negative linear estimate `lam0` is bracketed around itself, widening the
    bracket until the determinant changes sign. When the orbit sits just below
    the crossover, the determinant at zero is already negative and the linear
    estimate is not negative. The root is then bracketed from zero by doubling
    leftwards until the determinant changes sign. A NaN or infinite estimate,
    scale or determinant is refused with `NonFiniteValue`.
    """
    require_finite(lam0, "linear estimate of the negative mode")
    require_finite(max_abs_w, "largest frequency")
    if lam0 < 0:
        lo = lam0 * mp.mpf("1.0001")
        hi = lam0 * mp.mpf("0.9999")
        flo = require_finite(eval_neumann_det(lo), "determinant at the lower end")
        fhi = require_finite(eval_neumann_det(hi), "determinant at the upper end")
        expand = mp.mpf("0.1")
        while flo * fhi >= 0:
            lo = lam0 * (mp.mpf(1) + expand)
            hi = lam0 * (mp.mpf(1) - expand)
            flo = require_finite(eval_neumann_det(lo), "determinant at the widened lower end")
            fhi = require_finite(eval_neumann_det(hi), "determinant at the widened upper end")
            expand *= 2
            if expand > mp.mpf("0.99"):
                raise RuntimeError(f"failed to bracket negative Neumann mode: flo={flo}, fhi={fhi}")
        return lo, hi, mp.mpf(n_panels) * mp.mpf(64) * mp.eps * (max_abs_w / abs(lam0))
    f_zero = require_finite(eval_neumann_det(mp.mpf(0)), "determinant at zero")
    left = -mp.mpf(2) ** (-10)
    f_left = require_finite(eval_neumann_det(left), "determinant at the seed point")
    expansions = 0
    while f_left * f_zero >= 0:
        left *= 2
        f_left = require_finite(eval_neumann_det(left), "determinant at the doubled point")
        expansions += 1
        if expansions > 40 or left < -max_abs_w:
            raise RuntimeError(f"no negative Neumann root: left={left}, f_left={f_left}, f0={f_zero}")
    return left, mp.mpf(0), mp.mpf(n_panels) * mp.mpf(64) * mp.eps * (max_abs_w / abs(left))


def refl_mat(cols: list[list[mp.mpf]]) -> list[list[mp.mpf]]:
    return [[cols[0][0], -cols[0][1]], [-cols[1][0], cols[1][1]]]


def evaluate_rung(
    temperature_str: str,
    dps: int,
    n_panels: int,
    m_shoot: int,
    z_nodes: list[list[mp.mpf]],
    orbit_res: mp.mpf,
) -> dict:
    started = time.perf_counter()
    mp.mp.dps = dps
    consts = setup_constants(temperature_str)
    beta = consts["beta"]
    mass = consts["mass"]
    v0 = consts["v0"]
    spring = consts["spring"]
    alpha = consts["alpha"]
    inv_m = consts["inv_m"]
    cxy = consts["cxy"]
    h0_c = consts["h0_c"]
    h2_c = consts["h2_c"]

    l_quarter = beta / 4
    substeps = n_panels // m_shoot
    h_sub = l_quarter / n_panels
    deg = taylor_degree_for(dps, h_sub, consts)

    hess_polys: list[tuple[list[mp.mpf], list[mp.mpf]]] = []
    b_quarter = mp.mpf(0)
    pot_quarter = mp.mpf(0)
    max_abs_w = mp.mpf(0)
    for i in range(m_shoot):
        z = list(z_nodes[i])
        for _ in range(substeps):
            x, y, x2 = taylor_coeffs(z[0], z[1], z[2], z[3], deg, consts)
            hxx = [cxy * y[k] + h2_c * x2[k] for k in range(deg - 1)]
            hxx[0] += h0_c
            hxy = [cxy * x[k] for k in range(deg - 1)]
            max_abs_w = max(max_abs_w, abs(hxx[0]) * inv_m, abs(hxy[0]) * inv_m, spring * inv_m)
            hess_polys.append((hxx, hxy))
            vx = [k * x[k] for k in range(1, deg + 1)]
            vy = [k * y[k] for k in range(1, deg + 1)]
            b_p = [mass * (a + b) for a, b in zip(poly_sq(vx, deg - 1), poly_sq(vy, deg - 1))]
            b_quarter += integrate_poly(b_p, h_sub)
            u2 = [alpha * alpha * v for v in x2]
            tr = [y[k] - alpha * x2[k] for k in range(deg + 1)]
            u4 = poly_sq(u2, deg)
            tr2 = poly_sq(tr, deg)
            vp = [
                v0 * (u4[k] - 2 * (u2[k] if k <= deg else 0)) + mp.mpf("0.5") * spring * tr2[k]
                for k in range(2 * deg + 1)
            ]
            pot_quarter += integrate_poly(vp, h_sub)
            xv, vxv = eval_val_deriv(x, h_sub)
            yv, vyv = eval_val_deriv(y, h_sub)
            z = [xv, yv, vxv, vyv]

    b_int = 4 * b_quarter
    action = 4 * (mp.mpf("0.5") * b_quarter + pot_quarter)
    action_term = -action
    zero_jacobian = mp.mpf("0.5") * mp.log(2 * mp.pi * b_int)
    omega_ts = mp.sqrt(spring * inv_m)
    arg = mp.mpf("0.5") * beta * omega_ts
    saddle_transverse = arg + mp.log(1 - mp.exp(-2 * arg))

    def prop_quarter(
        y0: list[list[mp.mpf]],
        p0: list[list[mp.mpf]],
        lam: mp.mpf,
    ) -> tuple[list[list[mp.mpf]], list[list[mp.mpf]], mp.mpf]:
        y = [[v for v in col] for col in y0]
        p = [[v for v in col] for col in p0]
        log_det = mp.mpf(0)
        zero = mp.mpf(0)
        for hxx, hxy in hess_polys:
            for j in range(2):
                dx = [zero] * (deg + 1)
                dy = [zero] * (deg + 1)
                dx[0] = y[j][0]
                dy[0] = y[j][1]
                dx[1] = p[j][0]
                dy[1] = p[j][1]
                for k in range(deg - 1):
                    fx = zero
                    fy = zero
                    for i in range(k + 1):
                        dxi = dx[k - i]
                        fx += hxx[i] * dxi + hxy[i] * dy[k - i]
                        fy += hxy[i] * dxi
                    fy += spring * dy[k]
                    fac = mp.mpf(1) / ((k + 1) * (k + 2))
                    dx[k + 2] = (fx * inv_m - lam * dx[k]) * fac
                    dy[k + 2] = (fy * inv_m - lam * dy[k]) * fac
                y[j][0], p[j][0] = eval_val_deriv(dx, h_sub)
                y[j][1], p[j][1] = eval_val_deriv(dy, h_sub)
            log_det += orthonormalise(y, p)
        return y, p, log_det

    y_mid = z_nodes[m_shoot][1]
    vx_mid = z_nodes[m_shoot][2]
    root_m = mp.sqrt(mass)
    psi = [root_m * vx_mid, mp.mpf(0)]
    psi_dot = [mp.mpf(0), spring * y_mid / root_m]
    gram = psi[0] * psi[0] + psi[1] * psi[1] + psi_dot[0] * psi_dot[0] + psi_dot[1] * psi_dot[1]
    norm_t = b_int / 2

    zero2 = [[mp.mpf(0), mp.mpf(0)], [mp.mpf(0), mp.mpf(0)]]
    ident2 = [[mp.mpf(1), mp.mpf(0)], [mp.mpf(0), mp.mpf(1)]]

    yf_d, pf_d, ld_f = prop_quarter(zero2, ident2, mp.mpf(0))
    yb_d = refl_mat(yf_d)
    pb_d = [[-v for v in col] for col in refl_mat(pf_d)]
    omega_d = [
        [sum(yf_d[i][a] * pb_d[j][a] - pf_d[i][a] * yb_d[j][a] for a in range(2)) for j in range(2)]
        for i in range(2)
    ]
    qf_d = [sum(yf_d[i][a] * psi[a] + pf_d[i][a] * psi_dot[a] for a in range(2)) for i in range(2)]
    nf = mp.sqrt(qf_d[0] * qf_d[0] + qf_d[1] * qf_d[1])
    qf_d = [v / nf for v in qf_d]
    qb_d = [sum(yb_d[i][a] * psi[a] + pb_d[i][a] * psi_dot[a] for a in range(2)) for i in range(2)]
    nb = mp.sqrt(qb_d[0] * qb_d[0] + qb_d[1] * qb_d[1])
    qb_d = [v / nb for v in qb_d]
    shift_d = sum(qf_d[i] * omega_d[i][j] * qb_d[j] for i in range(2) for j in range(2))
    ud = [-qf_d[1], qf_d[0]]
    vd = [-qb_d[1], qb_d[0]]
    w_perp = sum(ud[i] * omega_d[i][j] * vd[j] for i in range(2) for j in range(2))
    ld = 2 * ld_f + mp.log(abs(w_perp)) + mp.log(norm_t / gram)

    yf_n, pf_n, ln_f = prop_quarter(ident2, zero2, mp.mpf(0))
    yb_n = refl_mat(yf_n)
    pb_n = [[-v for v in col] for col in refl_mat(pf_n)]
    omega_n = [
        [sum(yf_n[i][a] * pb_n[j][a] - pf_n[i][a] * yb_n[j][a] for a in range(2)) for j in range(2)]
        for i in range(2)
    ]
    det_n = omega_n[0][0] * omega_n[1][1] - omega_n[0][1] * omega_n[1][0]
    ln = 2 * ln_f + mp.log(abs(det_n))
    ln_scale = 2 * ln_f

    log_ratio = 2 * mp.log(4) + ld + ln
    raw = -mp.mpf("0.5") * log_ratio + mp.log(beta)
    ln_kappa = raw + action_term + zero_jacobian + saddle_transverse

    def eval_neumann_det(lam: mp.mpf) -> mp.mpf:
        yf_v, pf_v, ln_fv = prop_quarter(ident2, zero2, lam)
        yb_v = refl_mat(yf_v)
        pb_v = [[-v for v in col] for col in refl_mat(pf_v)]
        om_v = [
            [sum(yf_v[i][a] * pb_v[j][a] - pf_v[i][a] * yb_v[j][a] for a in range(2)) for j in range(2)]
            for i in range(2)
        ]
        return mp.exp(2 * ln_fv - ln_scale) * (om_v[0][0] * om_v[1][1] - om_v[0][1] * om_v[1][0])

    delta = max_abs_w * mp.sqrt(mp.eps)
    d0 = det_n
    d1 = eval_neumann_det(-delta)
    slope = (d1 - d0) / (-delta)
    lam0 = -d0 / slope
    lo, hi, rel_tol = bracket_negative_mode(eval_neumann_det, lam0, max_abs_w, n_panels)
    lam, lo, hi = isolate_bracketed_root(eval_neumann_det, lo, hi, rel_tol)
    bracket_half = mp.mpf("0.5") * mp.log(abs(lo / hi))
    negative_factor = -mp.mpf("0.5") * mp.log(abs(lam))
    transverse_det = raw - negative_factor
    status = "converged" if abs(shift_d) < abs(lam) else "unconverged"
    wall_s = time.perf_counter() - started
    return {
        "temperature_K": temperature_str,
        "status": status,
        "dps": dps,
        "N": n_panels,
        "m_shoot": m_shoot,
        "deg": deg,
        "orbit_residual": orbit_res,
        "translation_shift": shift_d,
        "action_term": action_term,
        "zero_mode_jacobian": zero_jacobian,
        "negative_eigenvalue": lam,
        "negative_mode_factor": negative_factor,
        "transverse_det": transverse_det,
        "saddle_transverse": saddle_transverse,
        "ln_kappa": ln_kappa,
        "root_bracket_half_width": bracket_half,
        "wall_s": wall_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "docs" / "measurements",
    )
    parser.add_argument(
        "--temperatures",
        default="50,20,10,5",
        help="Comma-separated list of temperatures in K",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Update only the selected temperatures inside existing CSVs",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    selected_temps = {item.strip() for item in args.temperatures.split(",") if item.strip()}

    # (temperature_str, dps, [N_0, 2*N_0, 4*N_0], m_shoot, doubled_dps)
    specs = [
        row
        for row in [
            ("50", 80, [64, 128, 256], 64, 160),
            ("20", 100, [128, 256, 512], 128, 200),
            ("10", 120, [256, 512, 1024], 128, 240),
            ("5", 180, [512, 1024, 2048], 256, 360),
        ]
        if row[0] in selected_temps
    ]
    if not specs:
        raise ValueError("no matching temperatures selected")

    ladder_fields = [
        "temperature_K",
        "kind",
        "status",
        "dps",
        "N",
        "m_shoot",
        "deg",
        "orbit_residual",
        "translation_shift",
        "action_term",
        "zero_mode_jacobian",
        "negative_eigenvalue",
        "negative_mode_factor",
        "transverse_det",
        "saddle_transverse",
        "ln_kappa",
        "root_bracket_half_width",
        "orbit_wall_s",
        "wall_s",
    ]
    ladder_csv = args.out_dir / "proton-gy-referee-ladder.csv"
    summary_csv = args.out_dir / "proton-gy-referee-summary.csv"

    def format_ladder_row(row: dict) -> dict:
        out = {}
        for k in ladder_fields:
            v = row[k]
            if isinstance(v, mp.mpf):
                out[k] = mp.nstr(v, 22)
            elif isinstance(v, float):
                out[k] = f"{v:.6f}"
            else:
                out[k] = v
        return out

    temp_order = {"50": 0, "20": 1, "10": 2, "5": 3}

    def flush_csvs(l_rows: list[dict], s_rows: list[dict]) -> None:
        ordered_l = sorted(l_rows, key=lambda r: (temp_order.get(str(r["temperature_K"]), 99), 0 if r["kind"] == "rung" else 1, int(r["N"]), int(r["dps"])))
        with ladder_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=ladder_fields, lineterminator="\n")
            writer.writeheader()
            for row in ordered_l:
                writer.writerow(format_ladder_row(row) if isinstance(row.get("ln_kappa"), mp.mpf) else {k: row[k] for k in ladder_fields})
        if s_rows:
            ordered_s = sorted(s_rows, key=lambda r: temp_order.get(str(r["temperature_K"]), 99))
            summary_fields = list(ordered_s[0].keys())
            with summary_csv.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=summary_fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(ordered_s)

    ladder_rows: list[dict] = []
    summary_rows: list[dict] = []
    if args.merge:
        if ladder_csv.exists():
            with ladder_csv.open("r", newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row["temperature_K"] not in selected_temps:
                        ladder_rows.append(row)
        if summary_csv.exists():
            with summary_csv.open("r", newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    if row["temperature_K"] not in selected_temps:
                        summary_rows.append(row)

    for temp_str, dps, n_list, m_shoot, dps2 in specs:
        t_runs = []
        z_seed = None
        for n_panels in n_list:
            t_orb0 = time.perf_counter()
            z_nodes, orb_res, _ = solve_orbit_staged(
                temp_str, dps, n_panels, m_shoot, initial_z=z_seed
            )
            orb_wall = time.perf_counter() - t_orb0
            z_seed = z_nodes
            res = evaluate_rung(temp_str, dps, n_panels, m_shoot, z_nodes, orb_res)
            res["kind"] = "rung"
            res["orbit_wall_s"] = orb_wall
            t_runs.append(res)
            ladder_rows.append(res)
            flush_csvs(ladder_rows, summary_rows)
            print(
                f"[gy] T={temp_str}K N={n_panels} dps={dps} status={res['status']} "
                f"ln_kappa={mp.nstr(res['ln_kappa'], 18)} "
                f"neg={mp.nstr(res['negative_mode_factor'], 12)} trans={mp.nstr(res['transverse_det'], 14)} "
                f"bracket={mp.nstr(res['root_bracket_half_width'], 4)} wall={res['wall_s']:.2f}s",
                flush=True,
            )

        t_orb0 = time.perf_counter()
        z_nodes_2x, orb_res_2x, _ = solve_orbit_staged(
            temp_str, dps2, n_list[-1], m_shoot, initial_z=z_seed
        )
        orb_wall_2x = time.perf_counter() - t_orb0
        res_2x = evaluate_rung(temp_str, dps2, n_list[-1], m_shoot, z_nodes_2x, orb_res_2x)
        res_2x["kind"] = "digit_double"
        res_2x["orbit_wall_s"] = orb_wall_2x
        if res_2x["status"] != "converged":
            raise RuntimeError(f"digit-double rung at T={temp_str}K did not converge")
        ladder_rows.append(res_2x)
        print(
            f"[gy] T={temp_str}K N={n_list[-1]} dps={dps2} status={res_2x['status']} "
            f"ln_kappa={mp.nstr(res_2x['ln_kappa'], 18)} "
            f"neg={mp.nstr(res_2x['negative_mode_factor'], 12)} trans={mp.nstr(res_2x['transverse_det'], 14)} "
            f"bracket={mp.nstr(res_2x['root_bracket_half_width'], 4)} wall={res_2x['wall_s']:.2f}s",
            flush=True,
        )

        # Convergence estimate per factor from converged rungs only: combines step
        # refinement (4N vs 2N), digit doubling (2*dps vs dps), and root bracket.
        converged_runs = [r for r in t_runs if r["status"] == "converged"]
        if len(converged_runs) < 2:
            raise RuntimeError(f"fewer than two converged rungs at T={temp_str}K")
        r_prev = converged_runs[-2]
        r_fine = converged_runs[-1]
        mp.mp.dps = dps2
        lam_abs = abs(res_2x["negative_eigenvalue"])
        orb_sens = (res_2x["orbit_residual"] + abs(res_2x["translation_shift"])) / lam_abs

        def term_conv_est(key: str, extra: mp.mpf = mp.mpf(0)) -> mp.mpf:
            step_diff = abs(r_fine[key] - r_prev[key])
            digit_diff = abs(res_2x[key] - r_fine[key])
            return step_diff + digit_diff + extra

        action_est = term_conv_est("action_term", res_2x["orbit_residual"])
        jac_est = term_conv_est("zero_mode_jacobian", res_2x["orbit_residual"])
        neg_est = term_conv_est(
            "negative_mode_factor",
            res_2x["root_bracket_half_width"] + mp.mpf("0.5") * orb_sens,
        )
        trans_est = term_conv_est("transverse_det")
        saddle_est = term_conv_est("saddle_transverse")
        total_est = action_est + jac_est + neg_est + trans_est + saddle_est

        summary_rows.append(
            {
                "temperature_K": temp_str,
                "bar_type": "convergence_estimate",
                "prev_converged_N": r_prev["N"],
                "finest_N": r_fine["N"],
                "dps": dps,
                "doubled_dps": dps2,
                "action_term": mp.nstr(res_2x["action_term"], 20),
                "action_conv_est": mp.nstr(action_est, 6),
                "zero_mode_jacobian": mp.nstr(res_2x["zero_mode_jacobian"], 20),
                "zero_mode_conv_est": mp.nstr(jac_est, 6),
                "negative_eigenvalue": mp.nstr(res_2x["negative_eigenvalue"], 20),
                "negative_mode_factor": mp.nstr(res_2x["negative_mode_factor"], 20),
                "negative_mode_conv_est": mp.nstr(neg_est, 6),
                "root_bracket_half_width": mp.nstr(res_2x["root_bracket_half_width"], 6),
                "transverse_det": mp.nstr(res_2x["transverse_det"], 20),
                "transverse_det_conv_est": mp.nstr(trans_est, 6),
                "saddle_transverse": mp.nstr(res_2x["saddle_transverse"], 20),
                "saddle_transverse_conv_est": mp.nstr(saddle_est, 6),
                "ln_kappa": mp.nstr(res_2x["ln_kappa"], 20),
                "total_conv_est": mp.nstr(total_est, 6),
                "digit_double_diff": mp.nstr(abs(res_2x["ln_kappa"] - r_fine["ln_kappa"]), 6),
                "step_refine_diff": mp.nstr(abs(r_fine["ln_kappa"] - r_prev["ln_kappa"]), 6),
            }
        )
        flush_csvs(ladder_rows, summary_rows)

    for p in (ladder_csv, summary_csv):
        print(f"{display_output_path(p)} sha256={sha256_file(p)}", flush=True)


if __name__ == "__main__":
    main()
