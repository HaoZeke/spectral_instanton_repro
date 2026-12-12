#!/usr/bin/env python3
"""Chirped-cosine Hill fluctuation determinants for periodic imaginary-time instantons.

Operator (hbar = 1):  L = -M d^2/dtau^2 + H(x(tau)),  tau in [0, beta), periodic.
Reference (reactant): L_r = -M d^2/dtau^2 + M w_r^2.

Computational coordinate s in [0, 2pi):  tau = (beta/2pi) g(s), g an odd circle
diffeomorphism (g(s+2pi) = g(s)+2pi), so parity about tau = 0 is preserved and
    even sector  <->  span{cos(n s)},  n = 0..N-1   (Neumann on [0, beta/2])
    odd sector   <->  span{sin(n s)},  n = 1..N     (Dirichlet on [0, beta/2]).
Galerkin matrices are Toeplitz +/- Hankel in the Fourier coefficients of 1/g' and
H g' (see assemble()), i.e. Hill's method in the chirped variable.
"""
import time
import numpy as np
import mpmath as mp
import scipy.linalg as sla
from scipy.integrate import solve_ivp

TWO_PI = 2.0 * np.pi


# --------------------------------------------------------------------------- orbit
class CubicOrbit:
    """Periodic instanton of V(x) = M w^2 x^2/2 - (M w^2/(3 xb)) x^3.

    Reactant well at x=0 (frequency w), barrier top at xb (V_b = M w^2 xb^2/6,
    barrier frequency w).  Separable transverse mode with
    H_perp(x) = M wp^2 (1 - gamma (x/xb)^2).  tau = 0 is the product-side turning
    point x2; tau = beta/2 is the reactant-side turning point x1.
    """

    def __init__(self, beta, M=1.0, w=1.0, Vb=6.0, wp=1.5, gamma=0.3):
        mp.mp.dps = 30 + int(0.5 * beta * w)
        self.Mf, self.wf, self.wpf, self.gam, self.betaf = M, w, wp, gamma, beta
        self.M, self.w, self.beta = mp.mpf(M), mp.mpf(w), mp.mpf(beta)
        self.xb = mp.sqrt(6 * mp.mpf(Vb) / (self.M * self.w ** 2))
        self.Vb = mp.mpf(Vb)
        self.c = self.M * self.w ** 2 / (3 * self.xb)
        if beta <= 2 * np.pi / w:
            raise ValueError("beta must exceed crossover 2pi/w_b")
        t0 = time.perf_counter()
        f = lambda t: self.beta_of_E(mp.exp(t)) - self.beta
        lo = mp.log(self.Vb) - self.beta * self.w - 30
        hi = mp.log(self.Vb * (1 - mp.mpf(10) ** -12))
        for _ in range(400):  # bisection: robust, monotone beta(E)
            mid = (lo + hi) / 2
            if f(mid) > 0:
                lo = mid
            else:
                hi = mid
            if hi - lo < mp.mpf(10) ** (-mp.mp.dps + 8):
                break
        self.E = mp.exp((lo + hi) / 2)
        self.e3, self.x1, self.x2, self.m, self.rate = self._params(self.E)
        self.setup_time = time.perf_counter() - t0
        self.n_orbit_evals = 0

    def _params(self, E):
        a2 = self.M * self.w ** 2 / 2
        r = mp.polyroots([self.c, -a2, 0, E], maxsteps=400, extraprec=3 * mp.mp.prec)
        e3, x1, x2 = sorted(mp.re(z) for z in r)
        fp = lambda x: self.c * x ** 3 - a2 * x ** 2 + E
        x1 = mp.findroot(fp, x1)
        e3 = mp.findroot(fp, e3)
        x2 = a2 / self.c - x1 - e3
        m = (x2 - x1) / (x2 - e3)
        rate = mp.sqrt(self.c * (x2 - e3) / (2 * self.M))
        return e3, x1, x2, m, rate

    def beta_of_E(self, E):
        e3, x1, x2, m, rate = self._params(E)
        return 2 * mp.ellipk(m) / rate

    def V(self, x):
        return self.M * self.w ** 2 * x ** 2 / 2 - self.c * x ** 3

    def dV(self, x):
        return self.M * self.w ** 2 * x * (1 - x / self.xb)

    # ---- pointwise orbit (double output, mp internally)
    def x_xdot(self, tau):
        tau = np.atleast_1d(tau)
        x = np.empty(tau.shape)
        xd = np.empty(tau.shape)
        d = self.x2 - self.x1
        for i, t in enumerate(tau):
            u = self.rate * mp.mpf(float(t))
            sn = mp.ellipfun('sn', u, m=self.m)
            cn = mp.ellipfun('cn', u, m=self.m)
            dn = mp.ellipfun('dn', u, m=self.m)
            x[i] = float(self.x1 + d * cn ** 2)
            xd[i] = float(-2 * d * self.rate * sn * cn * dn)
        self.n_orbit_evals += tau.size
        return x, xd

    def H(self, x):
        return self.Mf * self.wf ** 2 * (1 - 2 * x / float(self.xb))

    def W(self, x):  # H - M w^2, evaluated without cancellation
        return -2 * self.Mf * self.wf ** 2 * x / float(self.xb)

    def Hperp(self, x):
        return self.Mf * self.wpf ** 2 * (1 - self.gam * (x / float(self.xb)) ** 2)

    def Wperp(self, x):
        return -self.Mf * self.wpf ** 2 * self.gam * (x / float(self.xb)) ** 2

    def w_bounds(self):
        xb, x1, x2 = float(self.xb), float(self.x1), float(self.x2)
        M, w, wp, g = self.Mf, self.wf, self.wpf, self.gam
        return dict(long=(-2 * M * w ** 2 * x2 / xb, -2 * M * w ** 2 * x1 / xb),
                    perp=(-M * wp ** 2 * g * (x2 / xb) ** 2, -M * wp ** 2 * g * (x1 / xb) ** 2))

    # ---- closed-form references
    def exact(self):
        T = self.beta / 2
        w, M = self.w, self.M
        dbdlogE = mp.diff(lambda t: self.beta_of_E(mp.exp(t)), mp.log(self.E))
        dbdE = dbdlogE / self.E
        e3, x1, x2 = self.e3, self.x1, self.x2
        f = lambda x: mp.sqrt(2 * self.c / M * (x - e3) * (x - x1) * (x2 - x))
        pts = [x1, x2] + [p for p in (x1 + 10 * (x1 - e3), self.xb) if x1 < p < x2]
        nrm_half = mp.quad(f, sorted(set(pts)))
        # even (Neumann) sector: y_e = d_E x / x2'(E)  =>  y_e'(T) = -(V'(x1)/M) V'(x2) beta'(E)/2
        ye_p = -(self.dV(x1) / M) * self.dV(x2) * dbdE / 2
        R_e = ye_p / (w * mp.sinh(w * T))
        # odd (Dirichlet) sector with zero mode psi0 = xdot (McKane-Tarlie / Kirsten-McKane form)
        R_o = -nrm_half / (M * (self.dV(x2) / M) * (self.dV(x1) / M) * mp.sinh(w * T) / w)
        S = 2 * M * nrm_half + self.E * self.beta
        return dict(R_e=R_e, R_o=R_o, nrm_full=2 * nrm_half, S=S, E=self.E, dbdE=dbdE)

    def gamma0(self):
        """T -> 0 Coleman bounce rate for the cubic (Caldeira-Leggett form)."""
        w, Vb = self.w, self.Vb
        return 6 * w * mp.sqrt(6 * Vb / (mp.pi * w)) * mp.exp(-36 * Vb / (5 * w))


def log_rate(nrm_full, S, logR_long, logR_perp):
    """k = (2/beta) Im Z/Z_r with one zero mode (tau shift) and one negative mode.

    Im Z/Z_r = (1/2) beta ||xdot|| / sqrt(2pi) * |det' L / det L_r|^{-1/2} e^{-S} * (perp ratio)^{-1/2}
    """
    return 0.5 * np.log(nrm_full / TWO_PI) - S - 0.5 * logR_long - 0.5 * logR_perp


# --------------------------------------------------------------------------- chirp maps
def chirp(s, kind="mobius", p=1.0):
    """Returns g, g', g''.  mobius: tan(g/2) = p tan(s/2) (p = eps <= 1 clusters at tau=0).
    sine: g = s - p sin s (0 <= p < 1)."""
    if kind == "mobius":
        e = p
        g = s - 2 * np.arctan((1 - e) * np.sin(s) / ((1 + e) + (1 - e) * np.cos(s)))
        D = 0.5 * (1 + e * e) + 0.5 * (1 - e * e) * np.cos(s)
        return g, e / D, e * 0.5 * (1 - e * e) * np.sin(s) / D ** 2
    if kind == "sine":
        return s - p * np.sin(s), 1 - p * np.cos(s), p * np.sin(s)
    raise ValueError(kind)


class Grid:
    """Trapezoid nodes in s with orbit data; exploits x(-tau) = x(tau)."""

    def __init__(self, orb, Q, kind="mobius", p=1.0):
        assert Q % 2 == 0
        self.Q, self.kind, self.p = Q, kind, p
        s = TWO_PI * np.arange(Q) / Q
        s[s > np.pi] -= TWO_PI
        g, gp, gpp = chirp(s, kind, p)
        self.s, self.gp, self.gpp = s, gp, gpp
        self.tau = orb.betaf / TWO_PI * g
        h = Q // 2
        xh, xdh = orb.x_xdot(np.abs(self.tau[:h + 1]))
        x = np.empty(Q)
        xd = np.empty(Q)
        x[:h + 1], xd[:h + 1] = xh, xdh
        x[h + 1:] = xh[1:h][::-1]
        xd[h + 1:] = -xdh[1:h][::-1]
        self.x, self.xd = x, xd
        self.J = orb.betaf / TWO_PI * gp
        self.dJ = orb.betaf / TWO_PI * gpp


def fcoef(f, kmax):
    c = np.fft.rfft(f).real / f.size
    if kmax >= c.size:
        raise ValueError("quadrature too coarse for requested bandwidth")
    return c[:kmax + 1]


def assemble(grid, beta, M, N, sector, w_fun, wr2, zero_mode=False, shift=None):
    """Chirped Hill matrices for one parity sector.

    K_mn = M (2pi/beta) pi m n (a_|m-n| -/+ a_{m+n}),  a = coeffs of 1/g'
    B_mn = (beta/2pi) pi (b_|m-n| +/- b_{m+n}),         b = coeffs of g'
    dV_mn= (beta/2pi) pi (d_|m-n| +/- d_{m+n}),         d = coeffs of (H - M wr^2) g'
    (upper sign: even/cos sector, lower: odd/sin sector).
    """
    n = np.arange(N) if sector == "even" else np.arange(1, N + 1)
    sk, sv = (-1, 1) if sector == "even" else (1, -1)
    Dm = np.abs(n[:, None] - n[None, :])
    Sm = n[:, None] + n[None, :]
    a = fcoef(1.0 / grid.gp, 2 * n[-1])
    b = fcoef(grid.gp, 2 * n[-1])
    d = fcoef(w_fun(grid.x) * grid.gp, 2 * n[-1])
    K = M * (TWO_PI / beta) * np.pi * np.outer(n, n) * (a[Dm] + sk * a[Sm])
    B = beta / TWO_PI * np.pi * (b[Dm] + sv * b[Sm])
    dV = beta / TWO_PI * np.pi * (d[Dm] + sv * d[Sm])
    Aref = K + M * wr2 * B
    if zero_mode:
        phi = np.sin(np.outer(grid.s, n))
        wq = TWO_PI / grid.Q * grid.J
        bvec = phi.T @ (wq * grid.xd)
        nrm = np.sum(wq * grid.xd ** 2)
        c = M * wr2 if shift is None else shift
        dV = dV + c * np.outer(bvec, bvec) / nrm
        return Aref, dV, B, c
    return Aref, dV, B, None


def congruent_logdet(Aref, dA, return_G=False):
    """log|det(Aref+dA)/det(Aref)| and inertia via the congruent Fredholm form
    I + Lr^{-1} dA Lr^{-T}, Lr = chol(D Aref D), D Jacobi scaling.  B never factored."""
    d = 1.0 / np.sqrt(np.diag(Aref))
    L = sla.cholesky(Aref * d[:, None] * d[None, :], lower=True)
    X = sla.solve_triangular(L, dA * d[:, None] * d[None, :], lower=True)
    G = sla.solve_triangular(L, X.T, lower=True).T
    G = 0.5 * (G + G.T)
    ev = np.linalg.eigvalsh(np.eye(len(d)) + G)
    if return_G:
        return float(np.sum(np.log(np.abs(ev)))), int(np.sum(ev < 0)), ev, G
    return float(np.sum(np.log(np.abs(ev)))), int(np.sum(ev < 0)), ev


def inv_chirp(g, kind, p):
    if kind == "mobius":
        return chirp(g, "mobius", 1.0 / p)[0]
    s = g.copy()
    for _ in range(60):
        s -= (s - p * np.sin(s) - g) / (1 - p * np.cos(s))
    return s


def spectral_resample(grid, f, s_new, chunk=1024):
    """Trigonometric interpolation in s of samples f on grid (no new Hessian calls)."""
    F = np.fft.rfft(f) / f.size
    k = np.arange(1, f.size // 2)
    out = np.empty(s_new.size)
    for i in range(0, s_new.size, chunk):
        E = np.exp(1j * np.outer(s_new[i:i + chunk], k))
        out[i:i + chunk] = F[0].real + 2 * (E @ F[1:f.size // 2]).real
    return out


def trace_hs_from_samples(orb, grid, Qu, which):
    """Quadrature approximation to the trace and squared HS norm of
    T = Lr^{-1/2}(W + c P0)Lr^{-1/2} on the full period, from uniform Fourier
    coefficients of W (spectrally resampled from the chirped nodes).
        tr Lr^{-1}W = G(0) beta c_0,  sector split uses sum_k c_{2k}/mu_k
        tr (Lr^{-1}W)^2 = beta sum_j |c_j|^2 Ft_j,
        Ft_j = beta d_{j0}/(8 M^2 w^2 sinh^2(w beta/2)) + coth(w beta/2)/(M^2 w (4w^2+w_j^2))."""
    beta, M = orb.betaf, orb.Mf
    w = orb.wf if which == "long" else orb.wpf
    wfun = orb.W if which == "long" else orb.Wperp
    tau_u = beta * np.arange(Qu) / Qu
    g_u = TWO_PI * tau_u / beta
    g_u[g_u > np.pi] -= TWO_PI
    s_u = inv_chirp(g_u, grid.kind, grid.p)
    Wu = spectral_resample(grid, wfun(grid.x), s_u)
    c = np.fft.fft(Wu).real / Qu
    j = np.fft.fftfreq(Qu, 1.0 / Qu)
    wj = TWO_PI * j / beta
    mu = M * wj ** 2 + M * w ** 2
    coth = 1.0 / np.tanh(w * beta / 2)
    G0 = coth / (2 * M * w)
    trW = G0 * beta * c[0]
    kk = np.arange(-Qu // 4, Qu // 4)
    S2 = np.sum(c[(2 * kk) % Qu] / (M * (TWO_PI * kk / beta) ** 2 + M * w ** 2))
    Ft = coth / (M * M * w * (4 * w * w + wj ** 2))
    Ft[0] += beta / (8 * M * M * w * w * np.sinh(w * beta / 2) ** 2) if w * beta < 1400 else 0.0
    hs2 = beta * np.sum(c ** 2 * Ft)
    out = dict(tr_even=0.5 * (trW + S2), tr_odd=0.5 * (trW - S2), hs2=hs2,
               alias=float(np.max(np.abs(c[Qu // 2 - Qu // 16:Qu // 2 + Qu // 16])) / abs(c[0])))
    if which == "long":
        psi = spectral_resample(grid, grid.xd, s_u)
        ph = np.fft.fft(psi) / Qu
        n0 = beta * np.sum(np.abs(ph) ** 2)
        a1 = beta * np.sum(np.abs(ph) ** 2 / mu)
        phi = np.fft.ifft(ph / mu).real * Qu
        b1 = beta / Qu * np.sum(Wu * phi ** 2)
        cs = M * w ** 2
        out["tr_odd"] += cs * a1 / n0
        out["hs2"] += 2 * cs * b1 / n0 + (cs * a1 / n0) ** 2
        out["Wu_psi"] = (tau_u, Wu, psi)
    else:
        out["Wu_psi"] = (tau_u, Wu, None)
    return out


def hill_tail_estimate(orb, N, Q, kind="mobius", p=1.0, Qu=None):
    """Trace-corrected chirped Hill determinants with a sampled tail indicator.

    log det(I+T) = log det_2(I+T) + tr T;  Galerkin G_N = P T P (A_r-orthonormal basis):
      estimate  = log|det(I+G_N)| - tr G_N + tr T
      X = (I+PTP)^{-1}(T-PTP),  ||X||_2 <= max(1, 1/min|eig(I+G_N)|) sqrt(||T||_2^2 - ||G_N||_F^2)
      |log det_2(I+X)| <= ||X||_2^2 / (2 (1 - ||X||_2))       (needs ||X||_2 < 1)
    (cross term tr(PTP (I+PTP)^{-1}(T-PTP)) vanishes because P(T-PTP)P = 0)."""
    t0 = time.perf_counter()
    grid = Grid(orb, Q, kind, p)
    t1 = time.perf_counter()
    Qu = Qu or int(2 ** np.ceil(np.log2(max(256, 48 * orb.betaf))))
    res = {}
    for which in ("long", "perp"):
        ex = trace_hs_from_samples(orb, grid, Qu, which)
        M = orb.Mf
        wr2 = orb.wf ** 2 if which == "long" else orb.wpf ** 2
        wfun = orb.W if which == "long" else orb.Wperp
        tot = dict(raw=0.0, corr=0.0, trG=0.0, G2=0.0, minev=np.inf)
        for sec in ("even", "odd"):
            zm = which == "long" and sec == "odd"
            Aref, dA, B, c = assemble(grid, orb.betaf, M, N, sec, wfun, wr2, zero_mode=zm)
            ld, neg, ev, G = congruent_logdet(Aref, dA, return_G=True)
            trG = float(np.trace(G))
            trT = ex["tr_" + sec]
            lc = -np.log(c) if zm else 0.0
            res[(which, sec)] = dict(raw=ld + lc, corr=ld - trG + trT + lc, neg=neg)
            tot["raw"] += ld + lc
            tot["corr"] += ld - trG + trT + lc
            tot["G2"] += float(np.sum(G * G))
            tot["minev"] = min(tot["minev"], float(np.min(np.abs(ev))))
        d2 = ex["hs2"] - tot["G2"]
        dN = np.sqrt(d2) if np.isfinite(d2) and d2 >= 0 else np.nan
        xn = max(1.0, 1.0 / tot["minev"]) * dN
        eta = xn ** 2 / (2 * (1 - xn)) if xn < 1 else np.inf
        res[which] = dict(raw=tot["raw"], corr=tot["corr"], corr3=tot["corr"] - 0.5 * d2 if np.isfinite(dN) else np.nan,
                          eta=eta, deltaHS=dN, d2=d2,
                          hs2=ex["hs2"], alias=ex["alias"], minev=tot["minev"], ex=ex)
    t2 = time.perf_counter()
    return res, dict(N=N, Q=Q, Qu=Qu, hess_evals=Q // 2 + 1, t_orbit=t1 - t0, t_linalg=t2 - t1)


def hill_sector(orb, grid, N, sector, which="long", zero_mode_method="shift"):
    M = orb.Mf
    wr2 = orb.wf ** 2 if which == "long" else orb.wpf ** 2
    wf = orb.W if which == "long" else orb.Wperp
    zm = which == "long" and sector == "odd"
    if zm and zero_mode_method == "drop":
        Aref, dA, B, _ = assemble(grid, orb.betaf, M, N, sector, wf, wr2)
        ld, neg, _ = congruent_logdet(Aref, dA)
        lam = sla.eigh(Aref + dA, B, eigvals_only=True)
        k = np.argmin(np.abs(lam))
        return ld - np.log(abs(lam[k])), neg
    Aref, dA, B, c = assemble(grid, orb.betaf, M, N, sector, wf, wr2, zero_mode=zm)
    ld, neg, _ = congruent_logdet(Aref, dA)
    if zm:
        ld -= np.log(c)
    return ld, neg


# --------------------------------------------------------------------------- baselines
def fd_ring_polymer(orb, P):
    """Physical-time uniform beads (standard ring-polymer Hessian), rank-one zero-mode shift."""
    t0 = time.perf_counter()
    beta, M = orb.betaf, orb.Mf
    tau = beta * np.arange(P) / P
    h = P // 2
    xh, xdh = orb.x_xdot(tau[:h + 1])
    x = np.concatenate([xh, xh[1:h][::-1]])
    xd = np.concatenate([xdh, -xdh[1:h][::-1]])
    dt = beta / P
    lap = (M / dt ** 2) * (2 * np.eye(P) - np.roll(np.eye(P), 1, 0) - np.roll(np.eye(P), -1, 0))
    res = {}
    for which, wf, wr2 in (("long", orb.W, orb.wf ** 2), ("perp", orb.Wperp, orb.wpf ** 2)):
        Aref = lap + M * wr2 * np.eye(P)
        dA = np.diag(wf(x))
        c = None
        if which == "long":
            c = M * wr2
            dA = dA + c * np.outer(xd, xd) / (xd @ xd)
        ld, neg, _ = congruent_logdet(Aref, dA)
        res[which] = (ld - (np.log(c) if c else 0.0), neg)
    return res, dict(P=P, hess_evals=h + 1, t=time.perf_counter() - t0)


def gy_shoot(orb, rtol=1e-12):
    """Physical-time Gelfand-Yaglom shooting on [0, beta/2] (DOP853, double).
    even: y(0)=1,y'(0)=0 -> y'(T);  odd: y(0)=0,y'(0)=1 plus lambda-derivative
    (M dy'' = H dy - y) -> det'_odd = -dy(T)/y_r(T)."""
    T = orb.betaf / 2
    M = orb.Mf
    cnt = [0]

    def Hs(t, f):
        cnt[0] += 1
        x, _ = orb.x_xdot(np.array([t]))
        return f(x[0])

    out = {}
    t0 = time.perf_counter()
    for which, f, wr in (("long", orb.H, orb.wf), ("perp", orb.Hperp, orb.wpf)):
        rhs = lambda t, y: (lambda h: [y[1], h * y[0] / M, y[3], (h * y[2] - y[0]) / M])(Hs(t, f))
        se = solve_ivp(rhs, (0, T), [1, 0, 0, 0], method="DOP853", rtol=rtol, atol=rtol * 1e-6)
        so = solve_ivp(rhs, (0, T), [0, 1, 0, 0], method="DOP853", rtol=rtol, atol=rtol * 1e-6)
        Re = se.y[1, -1] / (wr * np.sinh(wr * T))
        yr = np.sinh(wr * T) / wr
        if which == "long":
            Ro = -so.y[2, -1] / yr
        else:
            Ro = so.y[0, -1] / yr
        out[which] = (np.log(abs(Re)), np.log(abs(Ro)), so.y[0, -1] / yr)
    return out, dict(hess_evals=cnt[0], t=time.perf_counter() - t0)


# --------------------------------------------------------------------------- certification
def basis_on_grid(grid, N, sector):
    n = np.arange(N) if sector == "even" else np.arange(1, N + 1)
    A = np.outer(grid.s, n)
    if sector == "even":
        return np.cos(A), -n * np.sin(A), -n ** 2 * np.cos(A)
    return np.sin(A), n * np.cos(A), -n ** 2 * np.sin(A)


class Staircase:
    """Lower comparison operator L_c = -M d^2 + V_c <= L on [0, beta/2] (V_c piecewise
    constant, V_c = H(left node) because H(x(tau)) is increasing on [0, beta/2]:
    x decreases monotonically from x2 to x1 and dH/dx < 0 for both modes here).
    By min-max lambda_k(L) >= lambda_k(L_c); eigenvalue counts of L_c are exact Sturm
    counts from an analytic Prufer angle (2x2 transfer matrices, no ODE solver)."""

    def __init__(self, orb, which, nsteps=4000, eps=None):
        T = orb.betaf / 2
        e = eps if eps is not None else min(1.0, TWO_PI / orb.betaf)
        s = np.linspace(0, np.pi, nsteps + 1)
        t = orb.betaf / TWO_PI * chirp(s, "mobius", e)[0]
        t[-1] = T
        x, _ = orb.x_xdot(t)
        H = orb.H(x) if which == "long" else orb.Hperp(x)
        if np.any(np.diff(H) < -1e-12 * np.max(np.abs(H))):
            raise RuntimeError("H not monotone on [0, beta/2]; staircase invalid")
        self.h, self.V, self.M = np.diff(t), H[:-1], orb.Mf
        self.n_evals = nsteps + 1

    def theta_end(self, lam, start):
        M = self.M
        y, p = (1.0, 0.0) if start == "neumann" else (0.0, 1.0)
        th = np.pi / 2 if start == "neumann" else 0.0
        for h, V in zip(self.h, self.V):
            k2 = (V - lam) / M
            if k2 < 0:
                k = np.sqrt(-k2)
                ph0 = np.arctan2(y * M * k, p)
                ph1 = ph0 + k * h

                def Th(ph):
                    n = np.floor((ph + np.pi / 2) / np.pi)
                    return n * np.pi + np.arctan(np.tan(ph - n * np.pi) / (M * k))

                th += Th(ph1) - Th(ph0)
                c, s_ = np.cos(k * h), np.sin(k * h)
                y, p = c * y + s_ / (M * k) * p, -M * k * s_ * y + c * p
            else:
                k = np.sqrt(k2)
                if k * h > 30:  # renormalized hyperbolic step
                    e = 0.5
                    y, p = e * (y + p / (M * k)), e * (M * k * y + p)
                else:
                    c, s_ = np.cosh(k * h), np.sinh(k * h)
                    y, p = c * y + s_ / (M * k) * p, M * k * s_ * y + c * p
                a = np.arctan2(y, p)
                d = (a - th + np.pi) % TWO_PI - np.pi
                th += d
            r = np.hypot(y, p)
            y, p = y / r, p / r
        return th

    def count_below(self, lam, sector):
        if sector == "even":
            th = self.theta_end(lam, "neumann")
            return 0 if th <= np.pi / 2 else int(np.floor((th - np.pi / 2) / np.pi)) + 1
        th = self.theta_end(lam, "dirichlet")
        return int(np.floor(th / np.pi))

    def lower_bound(self, k, sector, lo=-50.0, hi=50.0, it=60):
        """Largest rho with count(rho) <= k-1, i.e. rho <= lambda_k(L_c) <= lambda_k(L)."""
        for _ in range(it):
            mid = 0.5 * (lo + hi)
            if self.count_below(mid, sector) <= k - 1:
                lo = mid
            else:
                hi = mid
        return lo


def lehmann_low(orb, grid, N, sector, which, nl, rho):
    """Lehmann lower bounds for lambda_1..lambda_nl given rho <= lambda_{nl+1}."""
    M = orb.Mf
    wr2 = orb.wf ** 2 if which == "long" else orb.wpf ** 2
    wf = orb.W if which == "long" else orb.Wperp
    Phi, Ps, Pss = basis_on_grid(grid, N, sector)
    J, dJ = grid.J, grid.dJ
    Hx = M * wr2 + wf(grid.x)
    wq = TWO_PI / grid.Q * J
    ut = Ps / J[:, None]
    M0 = Phi.T @ (wq[:, None] * Phi)
    M1 = M * ut.T @ (wq[:, None] * ut) + Phi.T @ ((wq * Hx)[:, None] * Phi)
    dsc = 1 / np.sqrt(np.diag(M0))
    lam, C = sla.eigh(M1 * dsc[:, None] * dsc[None, :], M0 * dsc[:, None] * dsc[None, :])
    C = C[:, :nl] * dsc[:, None]
    U, Us, Uss = Phi @ C, Ps @ C, Pss @ C
    LU = -M * (Uss - Us * (dJ / J)[:, None]) / (J ** 2)[:, None] + Hx[:, None] * U
    A0 = U.T @ (wq[:, None] * U)
    A1 = np.diag(lam[:nl])
    A2 = LU.T @ (wq[:, None] * LU)
    if lam[nl - 1] >= rho:
        return lam, None
    P0 = A1 - rho * A0
    P2 = A2 - 2 * rho * A1 + rho ** 2 * A0
    kap = np.sort(sla.eigh(0.5 * (P0 + P0.T), 0.5 * (P2 + P2.T), eigvals_only=True))
    low = np.full(nl, -np.inf)
    for i, kp in enumerate(kap):
        if kp < 0:
            low[nl - 1 - i] = rho + 1.0 / kp
    return lam, low
