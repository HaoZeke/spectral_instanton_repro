#!/usr/bin/env python3
"""Work-precision with Q = 4N (minimal quadrature accepted by the guard)."""
import time, numpy as np, mpmath as mp
from chirp_hill import *
for beta in (40.0, 160.0):
    o = CubicOrbit(beta); ex = o.exact()
    lR = float(mp.log(abs(ex["R_e"])) + mp.log(ex["R_o"]))
    lP = -1.5545734845944
    eps = TWO_PI / beta
    for N in (16, 24, 32, 48, 64, 96, 128):
        t = time.perf_counter()
        r, w = hill_tail_estimate(o, N, 4 * N, "mobius", eps)
        L, P = r["long"], r["perp"]
        print(f"beta={beta} chirp N={N:4d} Q={4*N:4d} H-evals={w['hess_evals']:4d} err det3 long={L['corr3']-lR:+.2e} "
              f"perp={P['corr3']-lP:+.2e} | indicator eta long={L['eta']:.1e} perp={P['eta']:.1e} | rel rate err={np.expm1(-0.5*(L['corr3']-lR+P['corr3']-lP)):+.1e} "
              f"det2 rate-tail indicator={0.5*(L['eta']+P['eta']):.1e} | linalg {w['t_linalg']:.3f}s")
