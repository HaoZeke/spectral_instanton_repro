#!/usr/bin/env python3
"""Sensitivity / failure-mode runs: quadrature size Q, chirp width eps, near-crossover beta."""
import mpmath as mp
from chirp_hill import *

beta = 160.0
o = CubicOrbit(beta)
ex = o.exact()
lR = float(mp.log(abs(ex["R_e"])) + mp.log(ex["R_o"]))
e0 = TWO_PI / beta
print(f"beta={beta}: Q sensitivity at N=64, eps=2pi/beta={e0:.4f}")
for Q in (160, 256, 384, 512, 768, 1024, 2444):
    try:
        r, w = hill_tail_estimate(o, 64, Q, "mobius", e0)
        L = r["long"]
        print(f"  Q={Q:5d} H-evals={w['hess_evals']:5d} err det3={L['corr3'] - lR:+.2e} eta={L['eta']:.1e} "
              f"d2={L['d2']:+.1e} neg={r[('long', 'even')]['neg']}/{r[('long', 'odd')]['neg']}")
    except Exception as exc:
        print(f"  Q={Q}: FAILED {type(exc).__name__}: {exc}")

print(f"beta={beta}: chirp width scan at N=64 (Q = max(512, 2*int(48/eps)))")
for kap in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
    eps = min(1.0, kap * e0)
    Q = max(512, 2 * int(48 / eps))
    try:
        r, w = hill_tail_estimate(o, 64, Q, "mobius", eps)
        L = r["long"]
        print(f"  eps={eps:.4f} ({kap}x2pi/beta) Q={Q:6d} err det3={L['corr3'] - lR:+.2e} det2={L['corr'] - lR:+.2e} "
              f"eta={L['eta']:.1e} cond-proxy 1/eps^2={1 / eps ** 2:.0e}")
    except Exception as exc:
        print(f"  eps={eps:.4f}: FAILED {type(exc).__name__}: {exc}")
print("sine map (g = s - a sin s) at N=64, Q=1024:")
for a in (0.5, 0.9, 0.99):
    r, w = hill_tail_estimate(o, 64, 1024, "sine", a)
    print(f"  a={a}: err det3={r['long']['corr3'] - lR:+.2e} eta={r['long']['eta']:.1e}")

print("near crossover (beta_c = 2pi = 6.2832): exact pieces and chirp-free Hill N=64")
for b in (6.30, 6.40, 6.6, 7.0, 8.0):
    ob = CubicOrbit(b)
    eb = ob.exact()
    lRb = float(mp.log(abs(eb["R_e"])) + mp.log(abs(eb["R_o"])))
    r, w = hill_tail_estimate(ob, 64, 512, "mobius", 1.0)
    st = Staircase(ob, "long", 1500, eps=1.0)
    lk = log_rate(float(eb["nrm_full"]), float(eb["S"]), lRb, 0.0)
    print(f"  beta={b}: x2-x1={float(ob.x2 - ob.x1):.3e} ||xdot||^2={float(eb['nrm_full']):.3e} R_e={float(eb['R_e']):+.3e} "
          f"R_o'={float(eb['R_o']):.3e} | Hill det3 err={r['long']['corr3'] - lRb:+.1e} eta={r['long']['eta']:.1e} "
          f"min|eig(I+G)|={r['long']['minev']:.1e} | Sturm lb lam2_even={st.lower_bound(2, 'even', it=40):+.4f} | log k_long={lk:.6f}")
