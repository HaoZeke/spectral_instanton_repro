#!/usr/bin/env python3
"""Pure-mpmath referee for the order-hbar instanton estimates on Eckart barriers.

Units hbar = m = 1. The reference rate factor is

    kappa = beta * exp(beta * V_top) * Int_0^inf exp(-beta E) P(E) dE,

with P the exact transmission and V_top the barrier top above the reactant
asymptote (the same normalisation as `ln_kappa_instanton` in
`crates/spectral-instanton/src/twoloop.rs`). Nothing here imports numpy or any
code from the crate.

Transmissions:
  * symmetric Eckart V = V0 sech^2(x/a): closed form
        P = sinh^2(g sqrt(E/V0)) / (sinh^2(g sqrt(E/V0)) + cosh^2(sqrt(g^2 - pi^2/4)))
    with g = pi a sqrt(2 m V0);
  * asymmetric Eckart V = A s + B s (1-s), s = 1/(1+exp(-x/ell)), V(-inf)=0,
    V(+inf)=A: Eckart, Phys. Rev. 35, 1303 (1930), in the form
        P = 1 - [cosh 2pi(al-be) + cosh 2pi de] / [cosh 2pi(al+be) + cosh 2pi de],
        al = k1 ell, be = k2 ell, 2 pi de = pi sqrt(8 m B ell^2 - 1),
    k1 = sqrt(2mE), k2 = sqrt(2m(E-A)).

`selfcheck` integrates the Schroedinger equation directly with mp.odefun
(Taylor series in mpmath arithmetic) and compares both closed forms with the
numerical transmission, and checks flux conservation |R|^2 + (k2/k1)|T|^2 = 1.

Double wells (cases dw, adw): the crate's quartic DoubleWell, tilted by f for
adw, opened beyond its minima (`dw_surface`). There is no closed form; the
transmission is the mp.odefun integration above, on a composite Gauss-Legendre
grid in sqrt(E - E_threshold) whose 12- and 20-node rules give the referee bar.
`selfcheck` also checks flux conservation and dps 25 against dps 40 there.
Set ANHARM_CACHE to a JSON path to keep the transmission grid between runs.

`table` reports each estimate's gap to the referee as physics error (the
order-hbar estimate against the exact rate). That gap is not numerical error
and nothing certifies it. "Certified" means the crate's numerical bound on
ln kappa is inside 1e-4; the table compares the gaps with the crate's
heuristic physics scale, which is not a bound.

Usage:
    certify_anharm.py selfcheck
    certify_anharm.py table rust_eckart.jsonl rust_asym.jsonl ...
"""
import json
import sys

import mpmath as mp

mp.mp.dps = 40

# `crate::hill::LN_KAPPA_CERTIFICATION_BAR`: a numerical bound on ln kappa at
# most this is certified; a larger or NaN bound is not.
LN_KAPPA_CERTIFICATION_BAR = 1e-4


def p_sym(E, gamma, V0):
    E = mp.mpf(E)
    s = mp.sinh(gamma * mp.sqrt(E / V0)) ** 2
    c = mp.cosh(mp.sqrt(gamma**2 - mp.pi**2 / 4)) ** 2
    return s / (s + c)


def p_asym(E, A, B, ell, m=1):
    E = mp.mpf(E)
    k1 = mp.sqrt(2 * m * E)
    k2 = mp.sqrt(2 * m * (E - A))
    al = k1 * ell
    be = k2 * ell
    arg = 8 * m * B * ell**2 - 1
    ch = mp.cosh(mp.pi * mp.sqrt(arg)) if arg >= 0 else mp.cos(mp.pi * mp.sqrt(-arg))
    num = mp.cosh(2 * mp.pi * (al - be)) + ch
    den = mp.cosh(2 * mp.pi * (al + be)) + ch
    return 1 - num / den


def ln_kappa(beta, v_top, pfun, e_scale):
    beta = mp.mpf(beta)
    f = lambda E: mp.e ** (-beta * E) * pfun(E)
    pts = sorted(set([mp.mpf(0)] + [e_scale * t for t in (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 10, 40, 200)]))
    integral = mp.quad(f, pts)
    return mp.log(beta * mp.e ** (beta * v_top) * integral)


def exact_row(row):
    p = row["params"]
    beta = mp.mpf(row["beta"])
    if row["case"] == "eckart":
        g = mp.mpf(p["gamma"])
        V0 = g**2 / (2 * mp.pi**2)
        return ln_kappa(beta, V0, lambda E: p_sym(E, g, V0), V0 / mp.mpf(row["b"]) ** 2)
    A, B, ell = mp.mpf(p["a"]), mp.mpf(p["b"]), mp.mpf(p["ell"])
    v_top = (A + B) ** 2 / (4 * B)
    return ln_kappa(beta, v_top, lambda E: p_asym(E, A, B, ell), v_top / mp.mpf(row["b"]) ** 2)


def ode_transmission(vfun, E, A, ell, m=1, span=60):
    """|T|^2 and the flux sum from a direct integration of y'' = 2m(V-E)y.

    The wave is outgoing at +x with wavenumber k2 and is integrated leftward
    to -x, where it is split into incident and reflected plane waves.
    """
    E = mp.mpf(E)
    k1 = mp.sqrt(2 * m * E)
    k2 = mp.sqrt(2 * m * (E - A))
    xr = span * ell
    xl = -span * ell
    # u = xr - x runs forward; y(u), z = dy/du = -y'
    y0 = [mp.cos(k2 * xr), mp.sin(k2 * xr), k2 * mp.sin(k2 * xr), -k2 * mp.cos(k2 * xr)]

    def F(u, Y):
        x = xr - u
        q = 2 * m * (vfun(x) - E)
        return [Y[2], Y[3], q * Y[0], q * Y[1]]

    sol = mp.odefun(F, 0, y0)
    Y = sol(xr - xl)
    y = mp.mpc(Y[0], Y[1])
    yp = -mp.mpc(Y[2], Y[3])
    ex = mp.e ** (1j * k1 * xl)
    a = (y + yp / (1j * k1)) / (2 * ex)
    r = (y - yp / (1j * k1)) * ex / 2
    t2 = (k2 / k1) / abs(a) ** 2
    flux = abs(r / a) ** 2 + t2
    return t2, flux


def selfcheck():
    mp.mp.dps = 30
    worst = mp.mpf(0)
    g = mp.mpf(3)
    V0 = g**2 / (2 * mp.pi**2)
    a = 1
    vs = lambda x: V0 / mp.cosh(x / a) ** 2
    for E in (0.9 * V0,):
        t2, flux = ode_transmission(vs, E, 0, a / 2)
        ref = p_sym(E, g, V0)
        print("sym  E/V0=%.2f ode=%s closed=%s |diff|=%s flux-1=%s" % (E / V0, mp.nstr(t2, 18), mp.nstr(ref, 18), mp.nstr(abs(t2 - ref), 3), mp.nstr(flux - 1, 3)))
        worst = max(worst, abs(t2 - ref), abs(flux - 1))
    A, B, ell = mp.mpf(-0.4), mp.mpf(3.2), mp.mpf(0.5)
    vtop = (A + B) ** 2 / (4 * B)
    va = lambda x: A / (1 + mp.e ** (-x / ell)) + B / (1 + mp.e ** (-x / ell)) / (1 + mp.e ** (x / ell))
    for E in (0.3 * vtop, 1.7 * vtop):
        t2, flux = ode_transmission(va, E, A, ell)
        ref = p_asym(E, A, B, ell)
        print("asym E/Vtop=%.2f ode=%s closed=%s |diff|=%s flux-1=%s" % (E / vtop, mp.nstr(t2, 18), mp.nstr(ref, 18), mp.nstr(abs(t2 - ref), 3), mp.nstr(flux - 1, 3)))
        worst = max(worst, abs(t2 - ref), abs(flux - 1))
    print("selfcheck worst deviation:", mp.nstr(worst, 3))
    return worst


def dw_surface(p):
    """Quartic double well V0((x/x0)^2-1)^2 + f x, x0 = 5 sqrt(V0), opened beyond
    its two minima: V is held at V(x_left) for x < x_left and at V(x_right) for
    x > x_right. V and V' are continuous there, so the opened surface is C1 and
    its transmission is defined. Every orbit with energy above the higher
    minimum stays strictly between the minima, where the surface is the
    crate's DoubleWell (tilted by f)."""
    V0 = mp.mpf(p["v0"])
    x0 = 5 * mp.sqrt(V0)
    f = mp.mpf(p["tilt"])
    V = lambda x: V0 * ((x / x0) ** 2 - 1) ** 2 + f * x
    dV = lambda x: 4 * V0 * (x / x0) * ((x / x0) ** 2 - 1) / x0 + f
    d2V = lambda x: 4 * V0 * (3 * (x / x0) ** 2 - 1) / x0**2
    xl = mp.findroot(dV, -x0)
    xr = mp.findroot(dV, x0)
    xt = mp.findroot(dV, 0)
    return {"V": V, "xl": xl, "xr": xr, "xt": xt, "VL": V(xl), "VR": V(xr), "Vt": V(xt),
            "beta_c": 2 * mp.pi / mp.sqrt(-d2V(xt))}


def open_transmission(V, E, xl, xr, VL, VR, m=1):
    """|T|^2 (flux-normalised) and |R|^2 + |T|^2 - 1 for a surface that is
    constant VL left of xl and VR right of xr: outgoing plane wave at xr,
    mp.odefun leftward to xl, split there into incident and reflected waves."""
    E = mp.mpf(E)
    k1 = mp.sqrt(2 * m * (E - VL))
    k2 = mp.sqrt(2 * m * (E - VR))
    y0 = [mp.cos(k2 * xr), mp.sin(k2 * xr), k2 * mp.sin(k2 * xr), -k2 * mp.cos(k2 * xr)]

    def F(u, Y):
        q = 2 * m * (V(xr - u) - E)
        return [Y[2], Y[3], q * Y[0], q * Y[1]]

    Y = mp.odefun(F, 0, y0)(xr - xl)
    y = mp.mpc(Y[0], Y[1])
    yp = -mp.mpc(Y[2], Y[3])
    ex = mp.e ** (1j * k1 * xl)
    a = (y + yp / (1j * k1)) / (2 * ex)
    r = (y - yp / (1j * k1)) * ex / 2
    t2 = (k2 / k1) / abs(a) ** 2
    return t2, abs(r / a) ** 2 + t2 - 1


def gl_nodes(n):
    """Gauss-Legendre nodes by Newton on P_n from the Tricomi guesses; refuses
    unless the nodes are distinct and the rule integrates x^k exactly for
    every k < 2n."""
    out = []
    tol = mp.mpf(10) ** (-mp.mp.dps + 5)
    for i in range(1, n + 1):
        x = mp.cos(mp.pi * (i - mp.mpf(1) / 4) / (n + mp.mpf(1) / 2))
        for _ in range(100):
            dp = n * (x * mp.legendre(n, x) - mp.legendre(n - 1, x)) / (x * x - 1)
            step = mp.legendre(n, x) / dp
            x -= step
            if abs(step) < tol:
                break
        else:
            raise RuntimeError("Gauss-Legendre Newton did not converge")
        dp = n * (x * mp.legendre(n, x) - mp.legendre(n - 1, x)) / (x * x - 1)
        out.append((x, 2 / ((1 - x * x) * dp * dp)))
    gaps = [abs(a[0] - b[0]) for a, b in zip(out, out[1:])]
    worst = max(abs(sum(w * x**k for x, w in out) - (1 + (-1) ** k) / mp.mpf(k + 1)) for k in range(2 * n))
    if min(gaps) < mp.mpf("1e-3") / n or worst > tol * 100:
        raise RuntimeError("Gauss-Legendre rule of %d nodes is not exact: %s" % (n, mp.nstr(worst, 3)))
    return out


DW_PANELS = 40
DW_ORDERS = (12, 20)
DW_SURFACES = ({"v0": 6.0, "tilt": 0.0}, {"v0": 6.0, "tilt": -0.049},
               {"v0": 2.0, "tilt": 0.0}, {"v0": 2.0, "tilt": -0.028})
_DW_GRIDS = {}


def _dw_point(args):
    key, e = args
    mp.mp.dps = 25
    s = dw_surface(json.loads(key))
    t2, flux = open_transmission(s["V"], mp.mpf(e), s["xl"], s["xr"], s["VL"], s["VR"])
    return e, mp.nstr(t2, 22), mp.nstr(flux, 3)


def dw_grid(p, workers=4):
    """P(E) on two composite Gauss-Legendre rules in s = sqrt(E - E_thr) over
    [0, sqrt(V_top + 40/beta_c - E_thr)], cached on disk under ANHARM_CACHE."""
    import os
    from multiprocessing import Pool
    key = json.dumps({k: p[k] for k in ("v0", "tilt")}, sort_keys=True)
    if key in _DW_GRIDS:
        return _DW_GRIDS[key]
    cache = os.environ.get("ANHARM_CACHE")
    store = {}
    if cache and os.path.exists(cache):
        store = json.load(open(cache))
    s = dw_surface(json.loads(key))
    thr = max(s["VL"], s["VR"])
    smax = mp.sqrt(s["Vt"] + 40 / s["beta_c"] - thr)
    rules = {}
    todo = []
    for n in DW_ORDERS:
        nodes = gl_nodes(n)
        pts = []
        h = smax / DW_PANELS
        for k in range(DW_PANELS):
            mid = h * (k + mp.mpf(1) / 2)
            for x, w in nodes:
                sv = mid + h / 2 * x
                pts.append((sv, w * h / 2))
        rules[n] = pts
        todo += [mp.nstr(thr + sv * sv, 30) for sv, _ in pts]
    have = store.get(key, {})
    missing = [e for e in todo if e not in have]
    if missing:
        with Pool(workers) as pool:
            for e, t2, flux in pool.imap_unordered(_dw_point, [(key, e) for e in missing], chunksize=4):
                have[e] = [t2, flux]
        store[key] = have
        if cache:
            json.dump(store, open(cache, "w"))
    worst_flux = max(abs(mp.mpf(have[e][1])) for e in todo)
    _DW_GRIDS[key] = (s, thr, rules, have, worst_flux)
    return _DW_GRIDS[key]


def exact_dw(row):
    """ln kappa and its quadrature bar (the 12- against the 20-node rule)."""
    s, thr, rules, have, _ = dw_grid(row["params"])
    beta = mp.mpf(row["beta"])
    vals = []
    for n in DW_ORDERS:
        total = mp.mpf(0)
        for sv, w in rules[n]:
            e = thr + sv * sv
            total += w * 2 * sv * mp.e ** (-beta * (e - s["Vt"])) * mp.mpf(have[mp.nstr(e, 30)][0])
        total += mp.e ** (-beta * (40 / s["beta_c"])) / beta
        vals.append(mp.log(beta * total))
    return vals[-1], abs(vals[-1] - vals[0])


def dw_selfcheck():
    """Flux conservation, and the transmission at dps 25 against dps 40."""
    worst = mp.mpf(0)
    for p in DW_SURFACES:
        for frac in (mp.mpf("0.01"), mp.mpf("0.1"), mp.mpf("0.6"), mp.mpf("1.3")):
            vals = []
            for dps in (25, 40):
                mp.mp.dps = dps
                s = dw_surface(p)
                thr = max(s["VL"], s["VR"])
                e = thr + frac * (s["Vt"] - thr)
                t2, flux = open_transmission(s["V"], e, s["xl"], s["xr"], s["VL"], s["VR"])
                vals.append(t2)
            rel = abs(vals[0] / vals[1] - 1)
            print("dw v0=%g tilt=%g E-thr=%.2f(Vt-thr) P=%s rel(dps25,dps40)=%s flux-1=%s" % (
                p["v0"], p["tilt"], frac, mp.nstr(vals[1], 15), mp.nstr(rel, 3), mp.nstr(flux, 3)))
            worst = max(worst, rel, abs(flux))
    mp.mp.dps = 40
    print("dw selfcheck worst:", mp.nstr(worst, 3))
    return worst


def exact(row):
    if row["case"] in ("dw", "adw"):
        v, bar = exact_dw(row)
        return float(v), float(bar)
    return float(exact_row(row)), 0.0


def fmt(x, digits=4):
    return "%+.*f" % (digits, x)


def estimates(r, ex):
    """Per-estimator (referee gap, numerically certified), gap None when no
    value exists. The gap is physics error, whatever the certificate says."""
    out = {"inst": (r["ln_instanton"] - ex, r["bar_instanton"] <= LN_KAPPA_CERTIFICATION_BAR),
           "lin": (r["ln_linear"] - ex, not r["linear_refusal"]),
           "cum": (r["ln_cumulant"] - ex, not r["cumulant_refusal"])}
    u = r["uniform"]
    if "ln_kappa" in u:
        out["uni"] = (u["ln_kappa"] - ex, True)
    else:
        out["uni"] = (None, False)
    return out


def scale(v):
    """A physics scale from a row, or None when the crate refused it."""
    return v if isinstance(v, (int, float)) else None


NAMES = {"inst": "standard instanton", "lin": "RPI+PC linear", "cum": "cumulant", "uni": "uniform"}


def cell(e):
    err, ok = e
    if err is None:
        return "not returned"
    return fmt(err) if ok else "(%s) not certified" % fmt(err)


def summary(rows, keys, accepted_only=True):
    res = {}
    for k in keys:
        vals = [abs(e[k][0]) for _, e, _ in rows if e[k][0] is not None and (e[k][1] or not accepted_only)]
        res[k] = (max(vals) if vals else None, len(vals))
    return res


def table(paths):
    out = []
    report = {}
    keys = ("inst", "lin", "cum", "uni")
    for path in paths:
        rows = [json.loads(line) for line in open(path) if line.strip()]
        rows.sort(key=lambda r: r["b"])
        case = rows[0]["case"]
        out.append("### %s  %s" % (case, json.dumps(rows[0]["params"])))
        out.append("")
        out.append("| b | ln kappa exact | referee bar | standard instanton gap | RPI+PC linear gap | cumulant gap | uniform gap | numeric bound lin/cum | physics scale lin/cum | of which c~ variation | uniform numeric bound | uniform physics scale | note |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        good = []
        cover = {"lin": [0, 0], "cum": [0, 0], "uni": [0, 0]}
        for r in rows:
            b = r["b"]
            if "refusal" in r:
                out.append("| %g | - | - | - | - | - | - | - | - | - | - | - | all refused: `%s` |" % (b, r["refusal"]))
                continue
            ex, rbar = exact(r)
            e = estimates(r, ex)
            slope = r.get("spatial_slope", {})
            var = slope.get("bar_variation")
            num_c = max(r["numeric_bound_linear"], r["numeric_bound_cumulant"])
            phys_c = scale(r["physics_scale"])
            u = r["uniform"]
            num_u = u.get("bar_numeric")
            phys_u = u.get("physics_scale")
            notes = []
            if r["linear_refusal"]:
                notes.append("linear: `%s`" % r["linear_refusal"])
            if r["cumulant_refusal"]:
                notes.append("cumulant: `%s`" % r["cumulant_refusal"])
            if "refusal" in u:
                notes.append("uniform: `%s`" % u["refusal"])
            if phys_c is None:
                notes.append("physics scale: `%s`" % r["physics_scale"]["refusal"])
            for k in ("lin", "cum"):
                if e[k][1] and phys_c is not None:
                    cover[k][1] += 1
                    cover[k][0] += abs(e[k][0]) <= phys_c
            if e["uni"][1]:
                cover["uni"][1] += 1
                cover["uni"][0] += abs(e["uni"][0]) <= phys_u
            good.append((b, e, ex))
            if "refusal" in slope:
                notes.append("slope: `%s`" % slope["refusal"])
            opt = lambda v: "-" if v is None else "%.1e" % v
            out.append("| %g | %.6f | %.0e | %s | %s | %s | %s | %.1e | %s | %s | %s | %s | %s |" % (
                b, ex, rbar, cell(e["inst"]), cell(e["lin"]), cell(e["cum"]), cell(e["uni"]), num_c,
                opt(phys_c), opt(var), opt(num_u), opt(phys_u), "; ".join(notes)))
        out.append("")
        common = [g for g in good if all(g[1][k][1] for k in keys)]
        near = [g for g in good if g[0] < 2]
        deep = [g for g in good if g[0] >= 2]
        def line(label, sub, accepted_only=True):
            sm = summary(sub, keys, accepted_only)
            cells = ", ".join("%s %s (%d rows)" % (NAMES[k], "n/a" if sm[k][0] is None else "%.4f" % sm[k][0], sm[k][1]) for k in keys)
            out.append("* %s, b = %s: %s." % (label, ",".join("%g" % g[0] for g in sub) or "none", cells))
            return {k: sm[k][0] for k in keys}
        rep = {}
        rep["common"] = line("Max |referee gap| (physics error) on the common rows (all four numerically certified)", common)
        rep["near_accepted"] = line("Near crossover, max |referee gap| of numerically certified values", near)
        rep["near_all"] = line("Near crossover, max |referee gap| of every returned value, certified or not", near, False)
        rep["deep_accepted"] = line("b >= 2, max |referee gap| of numerically certified values", deep)
        rep["deep_all"] = line("b >= 2, max |referee gap| of every returned value, certified or not", deep, False)
        wins = []
        for b, e, _ in good:
            if e["uni"][0] is not None:
                wins.append("%g:%s" % (b, "uniform" if abs(e["uni"][0]) < abs(e["lin"][0]) else "linear"))
        out.append("* Closer of uniform and RPI+PC linear, per row, certified or not: %s." % (", ".join(wins) or "none"))
        out.append("* Referee gap inside the heuristic physics scale (numerically certified rows; a scale, not a bound): linear %d/%d, cumulant %d/%d, uniform %d/%d." % (
            cover["lin"][0], cover["lin"][1], cover["cum"][0], cover["cum"][1], cover["uni"][0], cover["uni"][1]))
        out.append("* Certified means a numerical bound <= 1e-4 on ln kappa; the referee gaps are physics error and none of them is certified.")
        if case in ("dw", "adw"):
            _, _, _, _, wf = dw_grid(rows[0]["params"])
            out.append("* Referee: worst |R|^2+|T|^2-1 on the grid %s; %d panels, %s-node rules." % (mp.nstr(wf, 3), DW_PANELS, "/".join(map(str, DW_ORDERS))))
        out.append("")
        report[path] = rep
    print("\n".join(out))
    return report


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "selfcheck":
        sys.exit(0 if max(selfcheck(), dw_selfcheck()) < mp.mpf("1e-15") else 1)
    if len(sys.argv) >= 3 and sys.argv[1] == "table":
        table(sys.argv[2:])
        sys.exit(0)
    print(__doc__)
    sys.exit(2)
