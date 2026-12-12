#!/usr/bin/env python3
"""Runs the enclosed certificate, refusal demonstrations and the work comparison.
Usage: python3 rig_bench.py  -> prints log, writes rig_results.json"""
import json, time
import numpy as np
import mpmath as mp
from mpmath import iv
from rigorous import OrbitIV, certify, sampled_coeffs, envelope_from_series, FI, U, ivcosh
from chirp_hill import CubicOrbit, Grid, hill_certified, TWO_PI

RES = {}


def P(*a):
    print(*a, flush=True)


def show(r):
    if r["verdict"] == "REFUSE":
        return f"REFUSE: {'; '.join(r['reasons'])}"
    return (f"{r['verdict']}: logR in [{r['enclosure'][0]:.12f}, {r['enclosure'][1]:.12f}] width {r['width']:.2e} "
            f"(eta {r['eta']:.1e}, delta<= {r['delta_hi']:.1e}, x {r['x']:.2e}, min|eig| {r['min_abs_eig']:.3f}, "
            f"n_neg {r['n_neg']}) det3 {r['det3_mid']:.12f} +/- {r['det3_bound']:.1e}  t={r['t']:.1f}s")


for beta in (40.0, 160.0):
    R = RES.setdefault(str(beta), {})
    co = CubicOrbit(beta)
    ex = co.exact()
    lR = float(mp.log(abs(ex["R_e"])) + mp.log(ex["R_o"]))
    orb = OrbitIV(co.E)
    P(f"\n===== beta target {beta}: enclosed period beta = {mp.nstr(orb.beta.mid.a, 25)} (interval width "
      f"{float(orb.beta.delta.b):.1e}); nome q = {mp.nstr(orb.q.mid.a, 15)} (width {float(orb.q.delta.b):.1e})")
    P(f"  reference (non-rigorous closed-form GY, previous run): log R_long = {lR:.13f}")
    R["ref_logR"] = lR
    R["cert"] = []
    for N in (64, 128, 256, 512, 1024):
        J = max(2 * N, 1600 if beta > 100 else 600)
        C, tail = orb.coeffs(J)
        r = certify(C, tail, orb.beta, N=N, label=f"exact-series N={N}")
        inside = r["verdict"] != "REFUSE" and r["enclosure"][0] <= lR <= r["enclosure"][1]
        r["contains_ref"] = bool(inside)
        R["cert"].append(r)
        P(f"  exact-series N={N:5d} J={J}: {show(r)}  contains reference: {inside}")
        if N == 1024 or (beta < 100 and N == 512):
            n0 = iv.mpf(list(r["n0"]))
            S = n0 + orb.E * orb.beta
            lk = iv.log(n0 / (2 * iv.pi)) / 2 - S - iv.mpf(list(r["enclosure"])) / 2
            g0 = float(mp.log(6 * mp.sqrt(36 / mp.pi)) - mp.mpf(36) * 6 / 5)
            la, lb = float(lk.a.a), float(lk.b.b)
            P(f"    certified ||xdot||^2 in [{r['n0'][0]:.13f}, {r['n0'][1]:.13f}] (previous quad {float(ex['nrm_full']):.13f})")
            P(f"    certified log k_long in [{la:.12f}, {lb:.12f}];  k_long/Gamma0(T=0) in "
              f"[{np.exp(la - g0):.9f}, {np.exp(lb - g0):.9f}]")
            R["rate"] = dict(N=N, logk=(la, lb))

    # ---- sampled mode: Hessian samples + declared envelope
    a_env = float((orb.Kp / orb.r).a) * 0.8
    Menv = envelope_from_series(orb, a_env)
    P(f"  sampled mode: declared envelope a = {a_env:.4f} (0.8 x pole distance K'/r), M = {Menv:.4f} "
      f"(here derivable from the exact series; for a molecular Hessian it is an unverifiable assumption)")
    R["sampled"] = []
    Ns = 512 if beta > 100 else 256
    for Q in (128, 256, 512, 1024, 2048):
        t0 = time.perf_counter()
        tau = float(orb.beta.mid) * np.arange(Q // 2 + 1) / Q
        x, _ = co.x_xdot(tau)
        Wh = co.W(x)
        Ws = np.concatenate([Wh, Wh[1:Q // 2][::-1]])
        dtau = 4 * U * float(orb.beta.mid) + float(orb.beta.delta)
        dH = 4 * U * np.max(np.abs(Ws)) + Menv / a_env * dtau
        Jc = Q // 2
        J = max(2 * Ns, 1600)
        Cs, ts, viol = sampled_coeffs(Ws, orb.beta, Menv, a_env, dH, Jc, J)
        if viol:
            P(f"  sampled Q={Q}: REFUSE: samples contradict envelope at j={viol[:5]}")
            continue
        r = certify(Cs, ts, orb.beta, N=Ns, label=f"sampled Q={Q}", tol=1e-2)
        r["H_evals"] = Q // 2 + 1
        r["t_sample"] = time.perf_counter() - t0 - r["t"]
        r["contains_ref"] = bool(r["verdict"] != "REFUSE" and r["enclosure"][0] <= lR <= r["enclosure"][1])
        R["sampled"].append(r)
        P(f"  sampled Q={Q:5d} (H-evals {Q // 2 + 1:5d}) N={Ns}: {show(r)}  contains reference: {r['contains_ref']}")

    # ---- refusal demonstrations
    C, tail = orb.coeffs(max(2 * Ns, 1600))
    r = certify(C, tail, orb.beta, N=Ns, label="corrupted HS input", hs_corrupt=0.9)
    P(f"  corrupted ||T||_HS^2 (x0.9): {show(r)}")
    R["refuse_hs"] = r
    r = certify(C, tail, orb.beta, N=Ns, rank_one=False, label="zero mode not removed")
    P(f"  zero mode not removed (no rank-one shift): {show(r)}")
    R["refuse_zm"] = r
    r = certify(C, tail, orb.beta, N=Ns, rank_one=False, scale=1.5, label="W x 1.5 (no zero mode)")
    P(f"  W scaled x1.5 (two bound states below 0 expected): {show(r)}"
      + (f"  -> certified n_neg = {r['n_neg']} != 1: rate formula REFUSED (not a first-order saddle)"
         if r["verdict"] != "REFUSE" else ""))
    R["extra_neg"] = r
    Menv_bad = Menv * 1e-3
    tau = float(orb.beta.mid) * np.arange(513) / 1024
    x, _ = co.x_xdot(tau)
    Ws = np.concatenate([co.W(x), co.W(x)[1:512][::-1]])
    _, _, viol = sampled_coeffs(Ws, orb.beta, Menv_bad, a_env, 1e-15, 512, 1600)
    P(f"  declared envelope M/1000 (false assumption): samples contradict it at j = {viol[:6]} -> REFUSE")
    R["refuse_env"] = viol[:20]

# ---- adversarial chirped samples (the counterexample)
beta, Q = 160.0, 256
eps = TWO_PI / beta
rho = -(1 - eps) / (1 + eps)
true_int = beta * (1 - rho ** Q) / 2
co = CubicOrbit(beta)
g = Grid(co, Q, "mobius", eps)
fake = np.sin(Q * g.s / 2) ** 2
co.W = lambda x: fake
r_old, _ = hill_certified(co, 64, Q, "mobius", eps)
P(f"\n===== counterexample W(tau(s)) = sin^2(Q s/2), beta={beta}, Q={Q}, eps=2pi/beta: max|samples| = {np.max(fake):.1e}")
P(f"  previous pipeline: log R estimate {r_old['long']['corr3']:.3e}, 'eta' {r_old['long']['eta']:.1e}, "
  f"tr T {r_old['long']['ex']['tr_even'] + r_old['long']['ex']['tr_odd']:.3e}  (WRONG: true tr T_W = {true_int / 2 * np.tanh(beta / 2) ** -1:.4f})")
for a_s in (0.02, 0.05, 0.2):
    Ms = ivcosh(iv.mpf(Q) * a_s / 2) ** 2
    rad = iv.mpf(0)
    for j in range(-Q // 2, Q // 2 + 1):
        al = Ms * (iv.exp(-a_s * (Q - abs(j))) + iv.exp(-a_s * (Q + abs(j)))) / (1 - iv.exp(-a_s * Q))
        rad += al * iv.mpf(abs(rho)) ** abs(j)
    tailr = 2 * Ms * (iv.exp(-a_s) * abs(rho)) ** (Q // 2 + 1) / (1 - iv.exp(-a_s) * abs(rho))
    rad = beta * (rad + tailr)
    P(f"  honest s-strip envelope a_s={a_s}: M_s = cosh^2(Q a_s/2) = {float(Ms.b):.3e};  int W dtau in "
      f"[{-float(rad.b):.3e}, {float(rad.b):.3e}] (true {true_int:.6f} contained: {float(rad.b) >= true_int}) -> REFUSE")
RES["counterexample"] = dict(true_int=true_int, old_estimate=r_old["long"]["corr3"], old_eta=r_old["long"]["eta"])

json.dump(RES, open("rig_results.json", "w"), indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o))
