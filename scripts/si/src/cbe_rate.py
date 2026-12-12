"""Harmonic TST rate for H + CH4 on the analytic CBE gradient.

The script writes every partition function, the symmetry numbers, the unit
conversion, k_TST, and k = kappa * k_TST. Kappa at 300 K is the spectral
factor in data/cbe-analytic.json. Kappa at 250 K is the bead-sequence
factor in the continuation record named on the command line.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cc_galerkin import bordered_jacobian, orthonormal_span  # noqa: E402
from hoststamp import begin, finish  # noqa: E402
from pes_cbe import AMU, MASSES, energies, gradients, hessians  # noqa: E402
from spectral import KB_DEFAULT  # noqa: E402

SI = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[3]
# Continuation record. The saddle frequency and Tc are read from this file.
CURVE = REPO / "data" / "cbe_curve_inf.json"
SPECTRAL = REPO / "data" / "cbe-analytic.json"
OUT = REPO / "data" / "cbe-rate.json"


def _repo_relative(path):
    path = path.resolve()
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else path.name

# Literature inputs, Beyer et al., J. Phys. Chem. Lett. 7, 4374 (2016), Table 3:
# the MCTDH column on the CBE surface (Schiffel, Manthe and Nyman, J. Phys. Chem. A
# 114, 9617 (2010)), their RCCSD(T)-F12 on-the-fly instanton rate, and the CBE
# barrier frequency they quote in the text.
# cm^3 molecule^-1 s^-1. The ratios below divide by these values.
BEYER_MCTDH = {300.0: 8.4e-20, 250.0: 3.1e-21}
BEYER_ON_THE_FLY_300 = 1.70e-19
BEYER_FREQUENCY_CM = 1480.0

# CODATA 2018. Recorded so the conversion is not a hidden constant.
BOHR_CM = 5.29177210903e-9
AU_TIME_S = 2.4188843265857e-17
HA_KCAL_MOL = 627.509474
# hartree to cm^-1, from the continuation omega and the signed frequency.
# Filled after the curve is read, so the printed wavenumber matches that file.

SIGMA_CH4 = 12
SIGMA_TS = 3


def _mw_eigh(hessian, masses):
    inv = 1.0 / np.sqrt(masses)
    hw = inv[:, None] * hessian * inv[None, :]
    hw = 0.5 * (hw + hw.T)
    return np.linalg.eigh(hw)


def _inertia_eigs(x, m_atom):
    xr = x.reshape(-1, 3)
    com = np.sum(m_atom[:, None] * xr, axis=0) / np.sum(m_atom)
    r = xr - com
    inertia = np.einsum("a,ai,aj->ij", m_atom, r, r)
    inertia = np.eye(3) * np.trace(inertia) - inertia
    return np.linalg.eigvalsh(0.5 * (inertia + inertia.T))


def q_rot(i_eigs, temperature, sigma):
    kt = KB_DEFAULT * temperature
    return math.sqrt(8.0 * math.pi) / sigma * (kt ** 1.5) * math.sqrt(float(np.prod(i_eigs)))


def q_vib_quantum(omega, temperature):
    """Quantum harmonic oscillator, zero of energy at the classical minimum."""
    beta = 1.0 / (KB_DEFAULT * temperature)
    q = 1.0
    for w in omega:
        q *= 1.0 / (2.0 * math.sinh(0.5 * beta * w))
    return q


def _rigid_span(x, m_atom):
    """Orthonormal translations and rotations of the atoms at x, in Cartesians."""
    nat = m_atom.size
    rel = x.reshape(nat, 3) - np.average(x.reshape(nat, 3), axis=0, weights=m_atom)
    gens = [np.tile(np.eye(3)[axis], nat) for axis in range(3)]
    gens += [np.cross(np.eye(3)[axis], rel).reshape(-1) for axis in range(3)]
    return orthonormal_span(np.column_stack(gens))


def reactant(x_ts):
    """CH4 at its minimum, with the incoming hydrogen where the surface no longer feels it.

    The hydrogen sits on the z axis through the carbon. Its distance starts at
    the saddle C-H distance and doubles until one more doubling changes the
    energy by no more than its rounding, eps |E|. BFGS with gtol = 0 runs
    until its line search can no longer lower the energy. Newton steps on the
    15 CH4 coordinates then run until a step no longer lowers the largest
    gradient component: that is the rounding floor of the gradient. Each
    step solves the Hessian bordered by the six rigid motions of CH4, as the
    orbit solver does. Away from the minimum the rigid eigenvalues of the
    Hessian are not zero to rounding, so no rank cut separates them.
    """
    eps = np.finfo(np.float64).eps
    m_atom = MASSES.reshape(6, 3)[:5, 0]
    x = np.array(x_ts, dtype=np.float64).copy()
    carbon = x[3:6].copy()
    dist = float(np.linalg.norm(x[15:18] - carbon))

    def placed(d):
        out = x.copy()
        out[15:18] = carbon + np.array([0.0, 0.0, d])
        return out

    e_now = float(energies(placed(dist)[None, :])[0])
    while True:
        e_far = float(energies(placed(2.0 * dist)[None, :])[0])
        dist *= 2.0
        if abs(e_far - e_now) <= eps * abs(e_now):
            break
        e_now = e_far
    x = placed(dist)

    def fun(v):
        y = x.copy()
        y[:15] = v
        return float(energies(y[None, :])[0])

    def jac(v):
        y = x.copy()
        y[:15] = v
        return gradients(y[None, :])[0, :15].copy()

    opt = minimize(fun, x[:15], jac=jac, method="BFGS", options={"gtol": 0.0})
    x[:15] = opt.x
    g = gradients(x[None, :])[0]
    steps = 0
    while True:
        h = hessians(x[None, :])[0][:15, :15]
        q = _rigid_span(x[:15], m_atom)
        rhs = np.concatenate([-g[:15], np.zeros(q.shape[1])])
        step = np.linalg.solve(bordered_jacobian(h, q), rhs)[:15]
        trial = x.copy()
        trial[:15] += step
        g_trial = gradients(trial[None, :])[0]
        if np.max(np.abs(g_trial[:15])) >= np.max(np.abs(g[:15])):
            break
        x, g = trial, g_trial
        steps += 1
    return {
        "x": x,
        "energy_ha": float(energies(x[None, :])[0]),
        "gradient_max": float(np.max(np.abs(g[:15]))),
        "hydrogen_distance_bohr": dist,
        "bfgs_iterations": int(opt.nit),
        "bfgs_message": str(opt.message),
        "newton_steps": steps,
        "hessian": hessians(x[None, :])[0],
    }


def real_frequencies(evals, n_external):
    """Drop the n_external modes of smallest magnitude, then any imaginary mode."""
    order = np.argsort(np.abs(evals))
    rest = np.asarray(evals, dtype=np.float64)[order[n_external:]]
    real = rest[rest > 0.0]
    imag = rest[rest <= 0.0]
    if real.size + imag.size != rest.size:
        raise RuntimeError("mode partition failed")
    return np.sqrt(real), imag


def rate_at(temperature, kappa, barrier, qrot_ratio, qvib_ratio, mu):
    kt = KB_DEFAULT * temperature
    beta = 1.0 / kt
    q_trans = (mu * kt / (2.0 * math.pi)) ** 1.5
    # h = 2 pi in atomic units.
    k_au = (kt / (2.0 * math.pi)) * qrot_ratio * qvib_ratio / q_trans * math.exp(-beta * barrier)
    k_cgs = k_au * (BOHR_CM ** 3) / AU_TIME_S
    return {
        "temperature_K": temperature,
        "kappa": kappa,
        "Q_trans_per_volume_au": q_trans,
        "k_TST_au": k_au,
        "k_TST": k_cgs,
        "k": kappa * k_cgs,
        "barrier_ha": barrier,
    }


def main():
    host = begin()
    curve_path = Path(sys.argv[1]) if len(sys.argv) > 1 else CURVE
    spectral_path = Path(sys.argv[2]) if len(sys.argv) > 2 else SPECTRAL
    curve = json.loads(curve_path.read_text())
    spectral = json.loads(spectral_path.read_text())
    freq_cm = abs(float(curve["saddle_frequency_cm"]))
    omega = float(curve["omega"])
    ha_to_cm = freq_cm / omega
    tc = float(curve["Tc"])
    tc_scaled = BEYER_FREQUENCY_CM / freq_cm * tc
    kappa_250 = None
    for point in curve["points"]:
        if point["T"] == 250.0:
            kappa_250 = float(point["kappa_inf"])
    if kappa_250 is None:
        raise RuntimeError("250 K is missing from the continuation record")
    kappa_300 = float(spectral["t300"]["score"]["kappa"])

    z = np.load(SI / "data" / "cbe_saddle.npz")
    x_ts = np.array(z["x"], dtype=np.float64)
    e_ts = float(z["e"])
    h_ts = hessians(x_ts[None, :])[0]
    ev_ts, _ = _mw_eigh(h_ts, MASSES)
    imag = float(ev_ts[0])
    freq_recomputed = math.sqrt(abs(imag)) * ha_to_cm

    rec = reactant(x_ts)
    m_atom = MASSES.reshape(6, 3)[:, 0]
    # Methane block: atoms 0..4. Drop three translations and three rotations.
    h_ch4 = rec["hessian"][:15, :15]
    m_ch4 = MASSES[:15]
    ev_ch4, _ = _mw_eigh(h_ch4, m_ch4)
    omega_ch4, imag_ch4 = real_frequencies(ev_ch4, 6)
    # Saddle: drop six external modes, then the imaginary mode.
    omega_ts, imag_ts = real_frequencies(ev_ts, 6)
    if imag_ts.size != 1:
        raise RuntimeError(f"expected one imaginary saddle mode, found {imag_ts.size}")
    if imag_ch4.size != 0:
        raise RuntimeError(f"methane has a non-positive mode: {imag_ch4}")

    i_ch4 = _inertia_eigs(rec["x"][:15], m_atom[:5])
    i_ts = _inertia_eigs(x_ts, m_atom)
    # q_rot scales as T^{1.5}, so the ratio is temperature-independent.
    qrot_ratio = q_rot(i_ts, 300.0, SIGMA_TS) / q_rot(i_ch4, 300.0, SIGMA_CH4)
    m_h = float(m_atom[5])
    m_methane = float(np.sum(m_atom[:5]))
    mu = m_h * m_methane / (m_h + m_methane)
    barrier = e_ts - rec["energy_ha"]

    rows = {}
    for temperature, kappa in ((300.0, kappa_300), (250.0, kappa_250)):
        qv_ch4 = q_vib_quantum(omega_ch4, temperature)
        qv_ts = q_vib_quantum(omega_ts, temperature)
        row = rate_at(temperature, kappa, barrier, qrot_ratio, qv_ts / qv_ch4, mu)
        row["Q_rot_CH4"] = q_rot(i_ch4, temperature, SIGMA_CH4)
        row["Q_rot_TS"] = q_rot(i_ts, temperature, SIGMA_TS)
        row["Q_vib_CH4"] = qv_ch4
        row["Q_vib_TS"] = qv_ts
        row["Q_vib_ratio"] = qv_ts / qv_ch4
        row["beyer_mctdh"] = BEYER_MCTDH[temperature]
        row["ratio_to_beyer_mctdh"] = row["k"] / BEYER_MCTDH[temperature]
        rows[str(int(temperature))] = row
    rows["300"]["beyer_on_the_fly"] = BEYER_ON_THE_FLY_300
    rows["300"]["ratio_to_beyer_on_the_fly"] = rows["300"]["k"] / BEYER_ON_THE_FLY_300

    def rounded(value, digits):
        return f"{value:.{digits}f}"

    payload = {
        "host": finish(host),
        "command": "python3 scripts/si/src/cbe_rate.py",
        "curve_record": _repo_relative(curve_path),
        "spectral_record": _repo_relative(spectral_path),
        "kB_ha_per_K": KB_DEFAULT,
        "amu_to_electron_mass": AMU,
        "bohr_cm": BOHR_CM,
        "au_time_s": AU_TIME_S,
        "hartree_to_cm": ha_to_cm,
        "h_atomic": 2.0 * math.pi,
        "sigma_CH4": SIGMA_CH4,
        "sigma_TS": SIGMA_TS,
        "sigma_ratio": SIGMA_CH4 / SIGMA_TS,
        "symmetry_note": "The rotational partition functions carry sigma. No extra factor of 4 is applied.",
        "vibration": "quantum harmonic, Q = prod 1/(2 sinh(beta omega/2)), real modes only",
        "reactant_energy_ha": rec["energy_ha"],
        "reactant_gradient_max": rec["gradient_max"],
        "reactant_optimizer": "Newton on the analytic gradient to its rounding floor",
        "reactant_newton_steps": rec["newton_steps"],
        "reactant_hydrogen_distance_bohr": rec["hydrogen_distance_bohr"],
        "saddle_energy_ha": e_ts,
        "barrier_ha": barrier,
        "barrier_kcal_mol": barrier * HA_KCAL_MOL,
        "mu_electron_mass": mu,
        "imaginary_eigenvalue": imag,
        "saddle_frequency_cm_record": freq_cm,
        "saddle_frequency_cm_recomputed": freq_recomputed,
        "Tc_record_K": tc,
        "beyer_frequency_cm": BEYER_FREQUENCY_CM,
        "Tc_scaled_K": tc_scaled,
        "Tc_scaled_K_printed": rounded(tc_scaled, 2),
        "omega_ch4": [float(v) for v in omega_ch4],
        "omega_ts": [float(v) for v in omega_ts],
        "inertia_ch4": [float(v) for v in i_ch4],
        "inertia_ts": [float(v) for v in i_ts],
        "qrot_ratio": qrot_ratio,
        "rates": rows,
        "ratio_300_printed": rounded(rows["300"]["ratio_to_beyer_mctdh"], 3),
        "ratio_250_printed": rounded(rows["250"]["ratio_to_beyer_mctdh"], 3),
        "ratio_onthefly_printed": rounded(rows["300"]["ratio_to_beyer_on_the_fly"], 3),
        "Tc_record_K_printed": rounded(tc, 3),
        "printed": {
            "k_300": f"{rows['300']['k']:.16e}",
            "k_250": f"{rows['250']['k']:.16e}",
            "k_TST_300": f"{rows['300']['k_TST']:.16e}",
            "k_TST_250": f"{rows['250']['k_TST']:.16e}",
            "kappa_300": f"{kappa_300:.16g}",
            "kappa_250": f"{kappa_250:.16g}",
            "ratio_300": rounded(rows["300"]["ratio_to_beyer_mctdh"], 3),
            "ratio_250": rounded(rows["250"]["ratio_to_beyer_mctdh"], 3),
            "ratio_on_the_fly_300": rounded(rows["300"]["ratio_to_beyer_on_the_fly"], 3),
            "Tc_scaled_K": rounded(tc_scaled, 2),
            "Tc_K": rounded(tc, 3),
            "saddle_frequency_cm": f"{freq_cm:.12f}",
            "beyer_mctdh_300": f"{BEYER_MCTDH[300.0]:.2e}",
            "beyer_mctdh_250": f"{BEYER_MCTDH[250.0]:.2e}",
            "beyer_on_the_fly_300": f"{BEYER_ON_THE_FLY_300:.3e}",
        },
    }
    payload["ha_to_kcal_mol"] = HA_KCAL_MOL
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", OUT)
    print("k300", rows["300"]["k"], "kTST", rows["300"]["k_TST"], "ratio", payload["ratio_300_printed"])
    print("k250", rows["250"]["k"], "ratio", payload["ratio_250_printed"], "Tc", payload["Tc_scaled_K_printed"])
    print("reactant g", rec["gradient_max"], "E", rec["energy_ha"], "barrier", barrier)


if __name__ == "__main__":
    main()
