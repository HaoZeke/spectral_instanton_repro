"""Ring-polymer kappa on a bead orbit, the expression the bead ladders use.

The six Eckart modes and the phase mode are removed, and the phase mode is
replaced by the B_N factor of the ring.
"""
import math

import numpy as np

from spectral import _eckart_basis, ts_terms


def kappa_beads(pos, energy, hess, masses, beta, x_ts, e_ts, h_ts, molecular):
    """pos (N, d) full ring."""
    pos = np.asarray(pos, dtype=np.float64)
    n, d = pos.shape
    beta_n = beta / n
    spring = 1.0 / beta_n**2
    inv = 1.0 / np.sqrt(masses)
    dyn = np.zeros((n * d, n * d))
    bn = 0.0
    for j in range(n):
        sl = slice(j * d, (j + 1) * d)
        nxt = (j + 1) % n
        sn = slice(nxt * d, (nxt + 1) * d)
        hw = inv[:, None] * hess[j] * inv[None, :]
        eye = np.eye(d)
        dyn[sl, sl] = hw + 2 * spring * eye
        dyn[sl, sn] -= spring * eye
        dyn[sn, sl] -= spring * eye
        bn += float(np.sum(masses * (pos[nxt] - pos[j]) ** 2))
    big = np.tile(masses, n)
    if d % 3 == 0:
        q, log_i, _ = _eckart_basis(pos.reshape(-1), big)
    else:
        q, log_i = np.zeros((pos.size, 0)), 0.0
    if q.shape[1] == 0:
        ev = np.linalg.eigvalsh(dyn)
        rank = 0
    else:
        hd = dyn @ q
        proj = dyn - q @ hd.T - hd @ q.T + q @ (q.T @ hd) @ q.T
        proj = 0.5 * (proj + proj.T)
        ev = np.linalg.eigvalsh(proj)
        rank = q.shape[1]
    order = np.argsort(np.abs(ev))
    rest = np.delete(ev, order[:rank])
    phase_i = int(np.argmin(np.abs(rest)))
    kept = np.delete(rest, phase_i)
    n_remove = rank + 1
    raw = n_remove * math.log(n) - (n * d - n_remove) * math.log(beta_n) - 0.5 * float(np.sum(np.log(np.abs(kept))))
    phase_log = 0.5 * math.log(2.0 * math.pi * bn * n / beta)
    action = beta_n * float(np.sum(energy - e_ts)) + 0.5 * bn / beta_n
    log_rot = 0.0
    log_sinh = 0.0
    if molecular:
        st = ts_terms(x_ts, h_ts, masses, beta)
        log_sinh = st["log_2sinh"]
        log_rot = 0.5 * (math.log(8 * math.pi) + log_i - 3 * math.log(beta_n)) - 3 * math.log(n)
        log_rot -= 0.5 * (math.log(8 * math.pi) + st["log_det_I"] - 3 * math.log(beta))
        # The bead ladders remove 6 Eckart + the phase, i.e. 7, and the raw
        # prefactor is 7 log N even if the numerical rank matches.
        raw = 7 * math.log(n) - (n * d - 7) * math.log(beta_n) - 0.5 * float(np.sum(np.log(np.abs(kept))))
    log_k = raw + phase_log + log_rot + log_sinh - action
    return {
        "beads": n,
        "kappa": float(math.exp(log_k)),
        "log_kappa": float(log_k),
        "action": float(action),
        "raw": float(raw),
        "n_negative": int(np.sum(kept < 0)),
        "phase": float(rest[phase_i]),
        "gradient_measure": None,
    }
