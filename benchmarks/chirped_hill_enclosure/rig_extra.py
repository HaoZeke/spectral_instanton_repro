#!/usr/bin/env python3
"""Sampled-mode certificate at beta=160, N=1024 (work comparison point)."""
import numpy as np, mpmath as mp
from rigorous import OrbitIV, certify, sampled_coeffs, envelope_from_series, U
from chirp_hill import CubicOrbit
beta = 160.0
co = CubicOrbit(beta); ex = co.exact()
lR = float(mp.log(abs(ex["R_e"])) + mp.log(ex["R_o"]))
orb = OrbitIV(co.E)
a_env = float((orb.Kp / orb.r).a) * 0.8
Menv = envelope_from_series(orb, a_env)
for Q in (512, 1024):
    tau = float(orb.beta.mid.a) * np.arange(Q // 2 + 1) / Q
    x, _ = co.x_xdot(tau)
    Wh = co.W(x); Ws = np.concatenate([Wh, Wh[1:Q // 2][::-1]])
    dH = 4 * U * np.max(np.abs(Ws)) + Menv / a_env * (4 * U * beta + float(orb.beta.delta.b))
    Cs, ts, viol = sampled_coeffs(Ws, orb.beta, Menv, a_env, dH, Q // 2, 2048)
    r = certify(Cs, ts, orb.beta, N=1024, tol=1e-2)
    print(f"beta=160 sampled Q={Q} (H-evals {Q//2+1}) N=1024: {r['verdict']} logR in [{r['enclosure'][0]:.12f}, {r['enclosure'][1]:.12f}] "
          f"width {r['width']:.2e} n_neg {r['n_neg']} contains reference {r['enclosure'][0] <= lR <= r['enclosure'][1]} t_linalg {r['t']:.2f}s viol={viol[:3]}")
