#!/usr/bin/env python3
"""Benchmark: chirped Hill vs uniform Hill vs ring-polymer FD vs Gelfand-Yaglom shooting.
Usage: python3 bench.py [betas...]   (writes results.json, prints tables)"""
import sys, json
import numpy as np
import mpmath as mp
from chirp_hill import *

betas = [float(b) for b in sys.argv[1:]] or [10.0, 20.0, 40.0, 80.0, 160.0]
OUT = {}


def P(*a):
    print(*a, flush=True)


for beta in betas:
    R = OUT.setdefault(str(beta), {})
    o = CubicOrbit(beta)
    ex = o.exact()
    lRe = float(mp.log(abs(ex["R_e"])))
    lRo = float(mp.log(ex["R_o"]))
    lR = lRe + lRo
    nrm, S = float(ex["nrm_full"]), float(ex["S"])
    eps = min(1.0, TWO_PI / (beta * o.wf))
    P(f"\n===== beta={beta}  E={mp.nstr(ex['E'], 6)}  x1={mp.nstr(o.x1, 4)}  x2={mp.nstr(o.x2, 6)}  "
      f"exact log|R_long|={lR:.12f} (even {lRe:.12f}, odd' {lRo:.12f})  S={S:.10f}  orbit setup {o.setup_time:.2f}s")
    R["exact"] = dict(lRe=lRe, lRo=lRo, lR=lR, nrm=nrm, S=S, E=float(ex["E"]))

    # ---- perp reference: GY shooting (tight) and chirped Hill det_3 at large N
    gy_ref, gyw = gy_shoot(o, rtol=1e-13)
    lP_gy = gy_ref["perp"][0] + gy_ref["perp"][1]
    rr, _ = hill_tail_estimate(o, 384, max(8 * 384, 2 * int(48 / eps)), "mobius", eps)
    lP_hill = rr["perp"]["corr3"]
    lP = lP_hill
    P(f"perp reference: Hill(N=384) det3 {lP_hill:.13f}  GY(rtol1e-13) {lP_gy:.13f}  diff {lP_hill - lP_gy:.1e}; "
      f"tail indicator {rr['perp']['eta']:.1e}")
    R["perp_ref"] = dict(hill=lP_hill, gy=lP_gy, eta=rr["perp"]["eta"])

    # ---- Hill sweeps
    P(f"{'basis':>8} {'N':>5} {'Q':>5} {'H-evals':>7} | {'err raw':>9} {'err det2':>9} {'err det3':>9} "
      f"{'indicator eta':>9} | {'perp det3':>9} {'perp eta':>9} | {'neg e/o':>7} | t_lin[s]")
    R["hill"] = []
    for label, kind, p in (("uniform", "mobius", 1.0), ("chirp", "mobius", eps)):
        if label == "chirp" and eps == 1.0:
            continue
        for N in (16, 32, 64, 128, 256):
            Q = max(8 * N, 2 * int(48 / p))
            r, w = hill_tail_estimate(o, N, Q, kind, p)
            L, Pp = r["long"], r["perp"]
            neg = (r[("long", "even")]["neg"], r[("long", "odd")]["neg"])
            row = dict(basis=label, eps=p, N=N, Q=Q, hess=w["hess_evals"], raw=L["raw"] - lR,
                       det2=L["corr"] - lR, det3=L["corr3"] - lR, eta=L["eta"],
                       perp3=Pp["corr3"] - lP, perp_eta=Pp["eta"], neg=neg, t=w["t_linalg"],
                       alias=L["alias"], d2=L["d2"])
            R["hill"].append(row)
            P(f"{label:>8} {N:5d} {Q:5d} {w['hess_evals']:7d} | {row['raw']:+.2e} {row['det2']:+.2e} "
              f"{row['det3']:+.2e} {L['eta']:9.1e} | {row['perp3']:+.2e} {Pp['eta']:9.1e} | {neg[0]}/{neg[1]:<5} | {w['t_linalg']:.3f}")

    # ---- physical-time uniform beads
    P(f"{'FD beads':>8} {'P':>5} {'H-evals':>7} | {'err long':>9} {'err perp':>9} | {'neg':>3} | t[s]")
    R["fd"] = []
    for Pb in (64, 128, 256, 512, 1024, 2048):
        r, w = fd_ring_polymer(o, Pb)
        row = dict(P=Pb, hess=w["hess_evals"], long=r["long"][0] - lR, perp=r["perp"][0] - lP,
                   neg=r["long"][1], t=w["t"])
        R["fd"].append(row)
        P(f"{'':>8} {Pb:5d} {w['hess_evals']:7d} | {row['long']:+.2e} {row['perp']:+.2e} | {row['neg']:3d} | {w['t']:.2f}")

    # ---- Gelfand-Yaglom shooting in physical time
    R["gy"] = []
    for rtol in (1e-6, 1e-9, 1e-12):
        g, w = gy_shoot(o, rtol=rtol)
        row = dict(rtol=rtol, even=g["long"][0] - lRe, odd=g["long"][1] - lRo,
                   perp=g["perp"][0] + g["perp"][1] - lP, y_odd_T=float(g["long"][2]),
                   hess=w["hess_evals"], t=w["t"])
        R["gy"].append(row)
        P(f"GY rtol={rtol:.0e}: err even {row['even']:+.2e} odd' {row['odd']:+.2e} perp {row['perp']:+.2e} "
          f"| y_odd(T)/y_r(T) (exact 0) = {row['y_odd_T']:+.2e} | H-evals {w['hess_evals']} t={w['t']:.1f}s")

    # ---- zero-mode handling: rank-one shift vs dropping the smallest Ritz value
    R["zm"] = []
    for N in (32, 128):
        Q = max(8 * N, 2 * int(48 / eps))
        g_ = Grid(o, Q, "mobius", eps)
        a, _ = hill_sector(o, g_, N, "odd", "long", "shift")
        b, _ = hill_sector(o, g_, N, "odd", "long", "drop")
        R["zm"].append(dict(N=N, shift=a - lRo, drop=b - lRo))
        P(f"zero mode N={N}: raw odd' err  shift {a - lRo:+.2e}   drop-smallest {b - lRo:+.2e}")

    # ---- spectral certification (counts + enclosures of low modes)
    R["cert"] = {}
    Nc = 96
    gc = Grid(o, max(8 * Nc, 2 * int(48 / eps)), "mobius", eps)
    for which in ("long", "perp"):
        st = Staircase(o, which, 3000)
        for sec in ("even", "odd"):
            cnt0 = st.count_below(0.0, sec)
            cntp = st.count_below(1e-8, sec)
            rho = st.lower_bound(3, sec, it=45)
            lam, low = lehmann_low(o, gc, Nc, sec, which, 2, rho)
            R["cert"][f"{which}_{sec}"] = dict(cnt0=cnt0, cnt_pos=cntp, rho3=rho,
                                               ritz=lam[:2].tolist(), lehmann=None if low is None else low.tolist())
            P(f"cert {which:4s} {sec:4s}: Sturm count(L_c<0)={cnt0} count(L_c<1e-8)={cntp} rho<=lam3: {rho:.6f} | "
              f"lam1 in [{low[0]:.12f}, {lam[0]:.12f}]  lam2 in [{low[1]:.12f}, {lam[1]:.12f}]")

    # ---- rate
    lk = log_rate(nrm, S, lR, lP)
    g0 = float(mp.log(o.gamma0()))
    best = [r for r in R["hill"] if r["basis"] == ("chirp" if eps < 1 else "uniform") and r["N"] == 64][0]
    dlk = -0.5 * (best["det3"] + best["perp3"])
    cert = 0.5 * (best["eta"] + best["perp_eta"])
    P(f"RATE: log k = {lk:.10f}  k = {np.exp(lk):.6e}  k/Gamma0(T=0 bounce) = {np.exp(lk - g0):.8f}; "
      f"N=64 chirp-Hill: rel. rate error {np.expm1(dlk):+.2e}, det2 rate-tail indicator = {cert:.1e}")
    R["rate"] = dict(logk=lk, k_over_gamma0=float(np.exp(lk - g0)), err64=float(np.expm1(dlk)), det2_tail_indicator64=cert)

json.dump(OUT, open("results.json", "w"), indent=1, default=float)
