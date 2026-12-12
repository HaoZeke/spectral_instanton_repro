#!/usr/bin/env python3
"""Enclosed Carleman tail certificate for the periodic-instanton fluctuation determinant.

Target: R = det(L + c P0) / (c det L_r) = det' L / det L_r  (scalar, hbar = 1)
  L   = -M d^2/dtau^2 + M w^2 + W(tau),  L_r = -M d^2/dtau^2 + M w^2,  tau in [0, beta) periodic,
  P0  = |psi0><psi0| / ||psi0||^2,  psi0 = xdot (exact zero mode of L).
T = L_r^{-1/2} (W + c P0) L_r^{-1/2};  P = spectral projector of L_r onto |k| <= N (uniform Fourier),
so G = P T P has entries known from Fourier coefficients C_j of W; no quadrature, no Cholesky.

Certificate (all quantities enclosed):
  log|det(I+T)| in  log|det(I+G)| - tr G + tr T  +/-  eta,
  eta = x^2/(2(1-x)),  x = max(1, 1/min|eig(I+G)|) * sqrt(sup(||T||_HS^2 - ||G||_F^2)),
and if x < 1 the negative-eigenvalue count of L + c P0 equals that of I + G (homotopy
I + PTP + t(T - PTP) = (I+PTP)(I + tX), ||tX|| < 1, stays invertible).
The det_3 centre det_2 - delta^2/2 carries the bound eta + sup(delta^2)/2.

Refusals: eigenvalue interval of I+G containing 0; sup(hs2 - G2) < 0; x >= 1; sampled
coefficients contradicting the declared envelope; final width above tolerance.

Arithmetic: numpy float64 intervals with outward rounding (np.nextafter after every
correctly rounded IEEE op), summation widened by gamma_n = n u/(1 - n u); scalar
transcendentals (exp, log, sqrt, pi, coth, AGM for K, K', E) in mpmath.iv.
Eigenvalues: Weyl + Ostrowski residual enclosure of a float eigendecomposition, with the
floating-point error of V^T A V and V^T V bounded by gamma_{n+2}|.||.| products (Rump-style;
the rounding of these bound computations is absorbed by a 1% safety factor).
"""
import json, sys, time
import numpy as np
import mpmath as mp
from mpmath import iv

U = 2.0 ** -53
iv.dps = 80


def gam(n):
    return n * U / (1 - n * U)


def dn(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


class FI:
    """float64 interval arrays, outward rounded."""

    def __init__(self, lo, hi=None):
        self.lo = np.asarray(lo, dtype=float)
        self.hi = np.asarray(lo if hi is None else hi, dtype=float)

    @staticmethod
    def iv(x):
        x = iv.mpf(x)
        return FI(dn(float(x.a)), up(float(x.b)))

    def toiv(self):
        return iv.mpf([float(self.lo), float(self.hi)])

    def __getitem__(self, k):
        return FI(self.lo[k], self.hi[k])

    def __add__(self, o):
        o = _c(o)
        return FI(dn(self.lo + o.lo), up(self.hi + o.hi))

    __radd__ = __add__

    def __neg__(self):
        return FI(-self.hi, -self.lo)

    def __sub__(self, o):
        return self + (-_c(o))

    def __mul__(self, o):
        o = _c(o)
        p = [self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi]
        return FI(dn(np.minimum.reduce(p)), up(np.maximum.reduce(p)))

    __rmul__ = __mul__

    def recip(self):
        assert np.all(self.lo > 0) or np.all(self.hi < 0)
        return FI(dn(1 / self.hi), up(1 / self.lo))

    def __truediv__(self, o):
        return self * _c(o).recip()

    def sqrt(self):
        assert np.all(self.lo >= 0)
        return FI(dn(np.sqrt(self.lo)), up(np.sqrt(self.hi)))

    def sq(self):
        a, b = np.abs(self.lo), np.abs(self.hi)
        lo = np.where((self.lo <= 0) & (self.hi >= 0), 0.0, np.minimum(a, b) ** 2)
        return FI(dn(lo), up(np.maximum(a, b) ** 2))

    def mag(self):
        return np.maximum(np.abs(self.lo), np.abs(self.hi))

    def sum(self, axis=None):
        n = self.lo.size if axis is None else self.lo.shape[axis]
        e = up(gam(n + 1) * np.sum(self.mag(), axis=axis) * 1.01) + 1e-300
        return FI(dn(np.sum(self.lo, axis=axis) - e), up(np.sum(self.hi, axis=axis) + e))

    def mid_rad(self):
        mid = 0.5 * (self.lo + self.hi)
        rad = up(np.maximum(up(self.hi - mid), up(mid - self.lo))) + np.abs(mid) * U
        return mid, rad

    def width(self):
        return float(np.max(self.hi - self.lo))


def _c(o):
    return o if isinstance(o, FI) else FI(o)


def ivcoth(x):
    e = iv.exp(-2 * x)
    return (1 + e) / (1 - e)


def ivsinh(x):
    return (iv.exp(x) - iv.exp(-x)) / 2


def ivcosh(x):
    return (iv.exp(x) + iv.exp(-x)) / 2


def ivlog_abs(lo, hi):
    a, b = (lo, hi) if lo > 0 else (-hi, -lo)
    return iv.log(iv.mpf([a, b]))


# ----------------------------------------------------------------------- verified eigenvalues
def verified_eigs(mid, rad):
    """Enclosures [L_i, U_i] of the sorted eigenvalues of every symmetric A in [mid +/- rad]."""
    n = mid.shape[0]
    lam, V = np.linalg.eigh(mid)
    g = gam(n + 2)
    aV, aA = np.abs(V), np.abs(mid)
    AV = mid @ V
    eAV = g * (aA @ aV)
    B = V.T @ AV
    eB = g * (aV.T @ (np.abs(AV) + eAV)) + aV.T @ eAV
    e = 1.01 * np.sqrt(np.sum((np.abs(B - np.diag(lam)) + eB + g * np.abs(np.diag(lam))) ** 2))
    F = V.T @ V - np.eye(n)
    f = 1.01 * np.sqrt(np.sum((np.abs(F) + g * (aV.T @ aV) + U) ** 2))
    if f >= 0.5:
        raise RuntimeError("eigenvector basis not verifiably nonsingular")
    r = 1.01 * np.sqrt(np.sum(rad ** 2))
    a, b = dn(lam - e), up(lam + e)
    L = np.where(a > 0, a / (1 + f), a / (1 - f))
    Uu = np.where(b < 0, b / (1 + f), b / (1 - f))
    return dn(dn(L) - r), up(up(Uu) + r), dict(resid=e, orth=f, weyl=r)


# ----------------------------------------------------------------------- analytic orbit (iv)
class OrbitIV:
    """Cubic periodic orbit V = M w^2 x^2/2 - (M w^2/(3 xb)) x^3 at an exactly given energy E.
    x(tau) = x1 + (x2 - x1) cn^2(r tau | m) has the exact Fourier series
      x = X_0 + 2 sum_{n>=1} X_n cos(2 pi n tau / beta),
      X_0 = x1 + (x2-x1)(E(m)/K - k'^2)/m,  X_n = (x2-x1)/m (pi/K)^2 n q^n/(1-q^{2n}),
      q = exp(-pi K'/K),  beta = 2 K / r,  r = sqrt(c (x2 - e3) / (2M)).
    W = H - M w^2 = -(2 M w^2/xb) x  =>  C_j = -(2 M w^2/xb) X_j."""

    def __init__(self, E, M=1, w=1, Vb=6):
        self.M, self.w = iv.mpf(M), iv.mpf(w)
        self.xb = iv.sqrt(6 * iv.mpf(Vb) / (self.M * self.w ** 2))
        c = self.M * self.w ** 2 / (3 * self.xb)
        a2 = self.M * self.w ** 2 / 2
        self.E = iv.mpf(E)
        self.Emp = mp.mpf(E)
        with mp.workdps(120):
            cm, a2m = mp.mpf(M) * w ** 2 / (3 * mp.sqrt(6 * mp.mpf(Vb) / (M * w ** 2))), mp.mpf(M) * w ** 2 / 2
            rts = sorted(mp.re(z) for z in mp.polyroots([cm, -a2m, 0, self.Emp], maxsteps=500, extraprec=800))
            rts = [mp.findroot(lambda x: cm * x ** 3 - a2m * x ** 2 + self.Emp, z) for z in rts]
            ends = [(z - abs(z) * mp.mpf(10) ** -60, z + abs(z) * mp.mpf(10) ** -60) for z in rts]
        f = lambda x: c * x ** 3 - a2 * x ** 2 + self.E
        encl = []
        for lo_, hi_ in ends:
            fa, fb = f(iv.mpf(lo_)), f(iv.mpf(hi_))
            if not ((fa.b < 0 and fb.a > 0) or (fa.a > 0 and fb.b < 0)):
                raise RuntimeError("root enclosure failed")
            encl.append(iv.mpf([lo_, hi_]))
        self.e3, self.x1, self.x2 = encl
        assert self.e3.b < self.x1.a and self.x1.b < self.x2.a
        den = self.x2 - self.e3
        self.m = (self.x2 - self.x1) / den
        self.kp2 = (self.x1 - self.e3) / den
        self.K, self.Eell = self._KE(iv.sqrt(self.kp2), iv.sqrt(self.m))
        self.Kp, _ = self._KE(iv.sqrt(self.m), iv.sqrt(self.kp2))
        self.q = iv.exp(-iv.pi * self.Kp / self.K)
        self.r = iv.sqrt(c * den / (2 * self.M))
        self.beta = 2 * self.K / self.r
        self.A = (self.x2 - self.x1) / self.m * (iv.pi / self.K) ** 2
        self.X0 = self.x1 + (self.x2 - self.x1) * (self.Eell / self.K - self.kp2) / self.m
        self.Wfac = -2 * self.M * self.w ** 2 / self.xb

    @staticmethod
    def _KE(kp, k):
        """K, E for modulus k (complement kp) by AGM; AGM in [b_n, a_n]; E tail bounded."""
        a, b = iv.mpf(1), kp
        cs = [k]
        n = 0
        while True:
            a, b, cn = (a + b) / 2, iv.sqrt(a * b), (a - b) / 2
            n += 1
            cs.append(cn)
            if (a - b).b < iv.mpf(10) ** -58 * a.a or n >= 100:
                break
        agm = iv.mpf([b.a, a.b])
        K = iv.pi / (2 * agm)
        s = iv.mpf(0)
        for j, cj in enumerate(cs):
            s += iv.mpf(2) ** (j - 1) * cj ** 2
        tail = iv.mpf(2) ** (n + 1) * (cs[-1].b ** 2)
        s = s + iv.mpf([0, tail.b])
        return K, K * (1 - s)

    def coeffs(self, J):
        """C_0..C_J as FI, and tail model |C_n| <= B n q^n for n > J."""
        lo, hi = np.empty(J + 1), np.empty(J + 1)
        c0 = FI.iv(self.Wfac * self.X0)
        lo[0], hi[0] = c0.lo, c0.hi
        qn = iv.mpf(1)
        for n in range(1, J + 1):
            qn = qn * self.q
            v = FI.iv(self.Wfac * self.A * n * qn / (1 - qn * qn))
            lo[n], hi[n] = v.lo, v.hi
        B = abs(self.Wfac) * self.A / (1 - self.q ** 2)
        return FI(lo, hi), dict(B=B, p=1, x=self.q, Winf=abs(self.Wfac) * self.x2)


def tailpow(p, x, J):
    """sum_{n>J} n^p x^n  (iv upper bound, ratio test)."""
    rho = x * (1 + iv.mpf(1) / (J + 1)) ** p
    if rho.b >= 1:
        return iv.mpf([0, mp.inf])
    return (J + 1) ** p * x ** (J + 1) / (1 - rho)


# ----------------------------------------------------------------------- certificate
def certify(C, tail, beta, M=1.0, w=1.0, N=256, rank_one=True, scale=1.0, tol=np.inf, label="",
            hs_corrupt=1.0):
    """C: FI coefficients C_0..C_J (J >= 2N) of W (exponential Fourier, real even);
    tail: |C_n| <= B n^p x^n for n > J, ||W||_inf <= Winf.  Returns dict with verdict."""
    t0 = time.perf_counter()
    J = C.lo.size - 1
    assert J >= 2 * N
    C = C * scale
    B = tail["B"] * scale
    Winf = tail["Winf"] * scale
    Mi, wi = iv.mpf(M), iv.mpf(w)
    xb = iv.sqrt(6 * iv.mpf(6) / (Mi * wi ** 2))
    kf = FI.iv(2 * iv.pi / beta)
    n_all = np.arange(J + 1, dtype=float)
    kn = kf * n_all
    mu = FI(M) * kn.sq() + FI(M * w * w)
    ism = mu.sqrt().recip()
    sqrt2 = FI.iv(iv.sqrt(2))
    out = dict(label=label, N=N, J=J)
    refuse = []

    # even block n = 0..N
    ne = np.arange(N + 1)
    Dm, Sm = np.abs(ne[:, None] - ne[None, :]), ne[:, None] + ne[None, :]
    We = C[Dm] + C[Sm]
    We.lo[0, :], We.hi[0, :] = (sqrt2 * C[ne]).lo, (sqrt2 * C[ne]).hi
    We.lo[:, 0], We.hi[:, 0] = (sqrt2 * C[ne]).lo, (sqrt2 * C[ne]).hi
    We.lo[0, 0], We.hi[0, 0] = C[0].lo, C[0].hi
    Ge = We * ism[ne][:, None] * ism[ne][None, :]
    # odd block n = 1..N
    no = np.arange(1, N + 1)
    Dm, Sm = np.abs(no[:, None] - no[None, :]), no[:, None] + no[None, :]
    GoW = (C[Dm] - C[Sm]) * ism[no][:, None] * ism[no][None, :]
    Go = GoW
    hsW = FI(0.0)
    # ||T_W||_HS^2 = beta sum_j Ft_j C_j^2,  Ft_j = beta d_j0/(8M^2w^2 sinh^2) + coth/(M^2 w (4w^2 + k_j^2))
    bh = beta * wi / 2
    coth = FI.iv(ivcoth(bh))
    Ft = coth / (FI(M * M * w) * (FI(4 * w * w) + kn.sq()))
    Ft0 = FI.iv(beta / (8 * Mi ** 2 * wi ** 2 * ivsinh(bh) ** 2))
    betaF = FI.iv(beta)
    wgt = FI(np.where(n_all == 0, 1.0, 2.0))
    hsW = (betaF * wgt * Ft * C.sq()).sum() + betaF * Ft0 * C[0].sq()
    hs_tail = 2 * beta * Ft[J].toiv() * B ** 2 * tailpow(2 * tail["p"], tail["x"] ** 2, J)
    hsW = (hsW + FI.iv(iv.mpf([0, hs_tail.b]))) * hs_corrupt
    trTW = FI.iv(ivcoth(bh) / (2 * Mi * wi) * beta) * C[0]
    trT, hs2 = trTW, hsW
    cshift = FI(M * w * w)
    if rank_one:
        # psi0 = xdot: s_n = -k_n X_n sqrt(2 beta), X_n = C_n / Wfac (1D linear relation W ∝ x)
        Wfac = FI.iv(-2 * Mi * wi ** 2 / xb)
        sq2b = FI.iv(iv.sqrt(2 * beta))
        X = C[1:] / Wfac
        s = -(kn[1:] * X) * sq2b
        Bx = B / abs((-2 * Mi * wi ** 2 / xb))
        p, x = tail["p"], tail["x"]
        n0 = (s.sq()).sum() + FI.iv(iv.mpf([0, (2 * beta * (2 * iv.pi / beta) ** 2 * Bx ** 2
                                                   * tailpow(2 * p + 2, x ** 2, J)).b]))
        u = s * ism[1:]
        uN, ut = u[:N], u[N:]
        ut2 = ut.sq().sum() + FI.iv(iv.mpf([0, (2 * beta / Mi * Bx ** 2 * tailpow(2 * p, x ** 2, J)).b]))
        uN2 = uN.sq().sum()
        u2 = uN2 + ut2
        Go = GoW + cshift * uN[:, None] * uN[None, :] / n0
        uTu = (uN[:, None] * GoW * uN[None, :]).sum()
        TW = (Winf / (Mi * wi ** 2)).b
        cross = FI.iv(iv.mpf(TW) * (2 * iv.sqrt(iv.mpf(float(uN2.hi))) * iv.sqrt(iv.mpf(float(ut2.hi)))
                                    + iv.mpf(float(ut2.hi))))
        uTu = uTu + FI(-cross.hi, cross.hi)
        hs2 = hsW + FI(2.0) * cshift * uTu / n0 + (cshift * u2 / n0).sq()
        trT = trTW + cshift * u2 / n0
        out["n0"] = (float(n0.lo), float(n0.hi))
    trG = Ge[ne, ne].sum() + Go[np.arange(N), np.arange(N)].sum()
    G2 = Ge.sq().sum() + Go.sq().sum()
    # verified spectra of I + G
    ld = iv.mpf(0)
    nneg = 0
    minabs = np.inf
    eiginfo = []
    for blk in (Ge, Go):
        n = blk.lo.shape[0]
        IG = blk + FI(np.eye(n))
        mid, rad = IG.mid_rad()
        mid = 0.5 * (mid + mid.T)
        rad = np.maximum(rad, rad.T)
        L, Uu, info = verified_eigs(mid, rad)
        eiginfo.append(info)
        if np.any((L <= 0) & (Uu >= 0)):
            refuse.append("eigenvalue enclosure of I+G contains 0 (unremoved/near zero mode)")
            continue
        nneg += int(np.sum(Uu < 0))
        minabs = min(minabs, float(np.min(np.where(L > 0, L, -Uu))))
        for a, b in zip(L, Uu):
            ld += ivlog_abs(float(a), float(b))
    d2 = (hs2 - G2).toiv()
    out.update(trT=(float(trT.lo), float(trT.hi)), hs2=(float(hs2.lo), float(hs2.hi)),
               G2=(float(G2.lo), float(G2.hi)), d2=(float(d2.a), float(d2.b)), n_neg=nneg,
               eig=eiginfo, tail_hs=float(hs_tail.b))
    if d2.b < 0:
        refuse.append(f"sup(||T||_HS^2 - ||G||_F^2) = {float(d2.b):.3e} < 0: inconsistent enclosures")
    if refuse:
        out.update(verdict="REFUSE", reasons=refuse, t=time.perf_counter() - t0)
        return out
    d2hi = up(float(d2.b))
    delta_hi = up(float(iv.sqrt(iv.mpf([0, d2hi])).b))
    xx = up(up(max(1.0, up(1.0 / minabs))) * delta_hi)
    out.update(min_abs_eig=minabs, delta_hi=delta_hi, x=xx)
    if xx >= 1:
        out.update(verdict="REFUSE", reasons=[f"x = {xx:.3g} >= 1"], t=time.perf_counter() - t0)
        return out
    eta = up(float((iv.mpf(xx) ** 2 / (2 * (1 - iv.mpf(xx)))).b))
    det2 = ld - trG.toiv() + trT.toiv()
    if rank_one:
        det2 = det2 - iv.log(iv.mpf(M * w * w))
    lo2, hi2 = dn(float(det2.a)), up(float(det2.b))
    enc = (dn(lo2 - eta), up(hi2 + eta))
    d2lo = max(float(d2.a), 0.0)
    det3 = (lo2 - d2hi / 2, hi2 - d2lo / 2)
    det3_mid = 0.5 * (det3[0] + det3[1])
    det3_bound = up(eta + d2hi / 2 + 0.5 * (det3[1] - det3[0]))
    out.update(det2=(lo2, hi2), eta=eta, enclosure=enc, width=up(enc[1] - enc[0]), det3_mid=det3_mid,
               det3_bound=det3_bound, t=time.perf_counter() - t0)
    out["verdict"] = "CERTIFIED" if out["width"] <= tol else "REFUSE"
    if out["verdict"] == "REFUSE":
        out["reasons"] = [f"width {out['width']:.3g} > tol {tol:.3g}"]
    return out


# ----------------------------------------------------------------------- sampled-mode coefficients
def sampled_coeffs(samples, beta, Menv, a_env, delta_H, Jc, J):
    """Enclosures of C_0..C_J from Q uniform samples of an even W, under the declared envelope:
    W analytic in |Im tau| < a_env with |W| <= Menv there (=> |C_j| <= Menv e^{-alpha|j|},
    alpha = 2 pi a_env / beta).  DFT aliasing: |DFT_j - C_j| <= Menv (e^{-alpha(Q-j)} + e^{-alpha(Q+j)})/(1-e^{-alpha Q}).
    delta_H bounds each sample error.  Returns (FI, tail, consistency flags)."""
    Q = samples.size
    assert Q & (Q - 1) == 0 and Jc <= Q // 2
    alpha = 2 * iv.pi * iv.mpf(a_env) / beta
    i = np.arange(Q)
    j = np.arange(Jc + 1)
    cosm = np.cos(2 * np.pi * ((np.outer(j, i)) % Q) / Q)
    dft = (cosm @ samples) / Q
    comp = (gam(Q + 2) * (np.abs(cosm) @ np.abs(samples)) + 4 * U * np.sum(np.abs(samples))) / Q * 1.01
    lo, hi = np.empty(J + 1), np.empty(J + 1)
    viol = []
    eQ = iv.exp(-alpha * Q)
    for jj in range(J + 1):
        env = FI.iv(Menv * iv.exp(-alpha * jj)).hi
        if jj <= Jc:
            al = FI.iv(Menv * (iv.exp(-alpha * (Q - jj)) + iv.exp(-alpha * (Q + jj))) / (1 - eQ)).hi
            r = up(al + comp[jj] + delta_H)
            a, b = dn(dft[jj] - r), up(dft[jj] + r)
            a, b = max(a, -env), min(b, env)
            if a > b:
                viol.append(jj)
            lo[jj], hi[jj] = a, b
        else:
            lo[jj], hi[jj] = -env, env
    tail = dict(B=iv.mpf(Menv), p=0, x=iv.exp(-alpha), Winf=iv.mpf(Menv))
    return FI(lo, hi), tail, viol


def envelope_from_series(orb, a, J=20000):
    """Rigorous sup_{|Im tau|<=a} |W| <= |C_0| + 2 sum |C_n| cosh(k_n a) from the exact series."""
    kf = 2 * iv.pi / orb.beta
    s = abs(orb.Wfac * orb.X0)
    qn = iv.mpf(1)
    for n in range(1, J + 1):
        qn = qn * orb.q
        s += 2 * abs(orb.Wfac) * orb.A * n * qn / (1 - qn * qn) * ivcosh(kf * n * a)
    y = orb.q * iv.exp(kf * a)
    s += 2 * abs(orb.Wfac) * orb.A / (1 - orb.q ** 2) * tailpow(1, y, J)
    return float(s.b)
