"""Independent composite quadrature of the finite CBE energy-window model."""
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.special import expit

from audit import check, close, read

ROOT = Path("records/data/records/cbe-checks")
KB = 3.1668152e-6
SCALE = (.03812 * .52918)/.0201723


def branch(n, kind):
    prefix = ROOT / "energy"
    data = read(prefix / f"energy-orbits-{kind}-{n}.json")
    if kind == "real":
        # At low temperatures the multiprecision monodromy is essential.
        accurate = {r["T"]: r for file in sorted(prefix.glob(f"energy-orbits-real-mp-{n}*.json"))
                    for r in read(file)}
        data = [accurate.get(r["T"],r) for r in data]
    accepted = []
    for r in sorted(data,key=lambda d:d["T"],reverse=(kind=="real")):
        if (r["neutral"] >= min(.1,.2*min(r["floquet_growth"])) or
                r["maxFloquetAngle"] >= .01 or r["maxResidual"] >= 1e-8):
            break
        accepted.append(r)
    return accepted


def grids():
    with np.load(ROOT / "uniform/cbe-static-jet.npz") as saddle:
        h, b = saddle["H"]*SCALE, saddle["B"]
        unstable = math.sqrt(-saddle["e"] @ h @ saddle["e"])
        nu = np.sqrt(np.linalg.eigvalsh(b.T @ h @ b)[1:])[::-1]
    v = read(ROOT / "uniform/cbe-endpoint.json")["V"]
    period = 2*np.pi/unstable
    table = [[v,0,*nu,period]]
    def vector(r):
        return np.array([r["E"],r["W"],*r["omega"]])
    for kind in ("real","complex"):
        coarse = branch(64,kind)
        by_t = {r["T"]:vector(r) for r in coarse}
        if kind == "complex":
            interp = PchipInterpolator(list(by_t),list(by_t.values()),axis=0,extrapolate=False)
        for row in branch(128,kind):
            t = row["T"]
            if kind == "real":
                if t not in by_t:
                    continue
                low = by_t[t]
            else:
                if not min(by_t)<t<max(by_t):
                    continue
                low = interp(t)
            table.append([*((4*vector(row)-low)/3),row["tau"]])
    table = np.array(sorted(table))
    check(table.shape == (52,14), "matched orbit count")
    return table,nu,v


def thermal(t, order):
    """Integrate the direct and integrated-by-parts expressions on each interval."""
    data, nu, v = grids()
    beta = 1/(KB*t)
    e = data[:,0]
    w = CubicHermiteSpline(e,data[:,1], -data[:,-1])
    def logz(f):
        return -np.log(2*np.sinh(beta*f/2)).sum(axis=-1)
    ell = PchipInterpolator(e,logz(data[:,2:-1])-logz(nu))
    nodes, weights = np.polynomial.legendre.leggauss(order)
    half = .5*np.diff(e)[:,None]
    x = e[:-1,None]+half*(1+nodes)
    jac = -w(x,1)
    check(jac.min()>0, "monotone action")
    common = weights*half*np.exp(-beta*(x-v)+ell(x))*expit(-w(x))
    direct = float(np.sum(common*jac*expit(w(x))))
    ends = np.array([e[0], e[-1]])
    boundary = float(np.diff(np.exp(-beta*(ends-v)+ell(ends))*expit(-w(ends))).item())
    parts = float(np.sum(common*(beta-ell(x,1))))+boundary
    close(direct, parts, "finite-window boundary and derivative", rtol=2e-11)
    return direct, boundary


def verify(t, record):
    base, boundary = thermal(t,48)
    refined, _ = thermal(t,96)
    close(base, refined, "thermal quadrature refinement", rtol=2e-11)
    close(refined, record["kappa_thermal"], "archived energy integral", rtol=3e-10)
    close(boundary, record["signed_boundary"], "archived boundary", atol=1e-10)
    return refined
