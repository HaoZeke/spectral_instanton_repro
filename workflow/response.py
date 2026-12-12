"""Re-evaluate the six CBE diagnostics while keeping their normalizations separate."""
from pathlib import Path
import csv
import json
import math

import numpy as np
from scipy.integrate import simpson
from scipy.special import erfcx, ndtr

from audit import check, close, read
import energy

INPUT = Path("records/data/records/cbe-checks")
CHECKS = Path("results/checks")
RATES = read("records/data/cbe-rate.json")["rates"]
MACROS = {}


def record(path):
    return read(INPUT / (path + ".json"))


def publish(name, values):
    with (Path("results/csv") / f"cbe-{name}.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=values[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(values)
    return values


def parity():
    rows = []
    for suffix, base in (("", "endpoint"), ("-coarse", "fdcheck")):
        old = record("parity/cbe-half-shift-" + base)
        new = read(CHECKS / f"half-shift{suffix}.json")
        for r, ref in zip(new, old, strict=True):
            tag = (r["temperature"], r["n"])
            check(tag == (ref["temperature"], ref["n"]), "mismatched paths")
            check(r["phase_pair_removed"] and r["linear"] == 0, "fixed projection")
            check(r["even_low"][0] < 0 < r["even_low"][1] and r["odd_low"][0] > 0
                  and r["full_low"][0] < 0 < r["full_low"][1], "projected inertia")
            check(r["max_eigen"] < 1 and r["envelope"][0] <= r["direct"] <= r["envelope"][1],
                  "signed log determinant remainder")
            for key in ("schur_opposite", "signed_schur"):
                close(r["direct"], r[key], "Schur elimination", atol=1e-9)
            close(r["direct"], ref["direct"], "full prefactor", atol=2e-8)
            row = dict(T=tag[0], N=tag[1], h=2e-5 if suffix else 1e-5,
                       quadratic=r["quadratic"], log_change=r["direct"],
                       fraction=math.expm1(r["direct"]), lower=r["envelope"][0],
                       upper=r["envelope"][1])
            for point, expected in zip(r["full_sparse"], ref["full_sparse"], strict=True):
                m = point["samples"]
                check(point["negatives"] == 1 and point["oracle_gradient_count"] == 36*m,
                      "sparse Hessian counts")
                close(point["relative_prefactor_error"], expected["relative_prefactor_error"],
                      "cosine interpolation", atol=2e-8)
                row[f"error_{m}"] = point["relative_prefactor_error"]
            rows.append(row)
    baseline = {(r["T"], r["N"]): r for r in rows if r["h"] == 1e-5}
    check(len(baseline) == 4, "four half-shift paths")
    MACROS["fivePPM"] = f"{1e6*max(abs(r['error_5']) for r in baseline.values()):.2f}"
    MACROS["threePct"] = f"{100*max(abs(r['error_3']) for r in baseline.values()):.3f}"
    delta = max(abs(r["log_change"]-baseline[r["T"],r["N"]]["log_change"])
                for r in rows if r["h"] == 2e-5)
    MACROS["stepDiff"] = rf"\num{{{delta:.2e}}}"
    for (t,n), row in baseline.items():
        MACROS[f"odd{t}.{n}"] = f"{100*row['fraction']:.3f}"
    return publish("half-period", rows)


def disk_integral(exponent, radius):
    na, nr = exponent.shape
    r = np.linspace(0, radius, nr)
    angle = np.linspace(0, np.pi/3, na)
    return float(simpson(simpson(r * np.exp(exponent), x=r, axis=1), x=angle) * 3 / np.pi)


def soft():
    rows = []
    for t, n, radius, nr in ((250,64,4,33), (250,128,4,33), (250,64,6,49),
                             (300,64,4,33), (300,128,4,33)):
        rec = record(f"temperature/{t}-disk-{n}-{nr}-5-{radius}.0")
        check(rec["hard_negative"] < 0 < rec["hard_smallest_stable"], "hard inertia")
        def field(name):
            return np.array([[p[name] for p in ray] for ray in rec["truth"]])
        check(field("action").shape == (5,nr) and (field("idx") == 1).all(), "node inertia")
        np.testing.assert_allclose(field("s"), np.tile(np.linspace(0,radius,nr),(5,1)))
        np.testing.assert_allclose(field("phi"), np.tile(np.linspace(0,np.pi/3,5),(nr,1)).T)
        np.testing.assert_allclose(field("logamp"), field("loggauge") - .5*field("hard_logdet"),
                                   atol=1e-12, rtol=0)
        action = disk_integral(-field("action"), radius)
        total = disk_integral(-field("action")+field("logamp"), radius)
        close(action, rec["action"], "radial action integral")
        close(total, rec["combined"], "hard amplitude integral")
        MACROS[f"disk{t}.{n}.{radius}"] = f"{total:.5f}"
        rows.append(dict(T=t,N=n,R=radius,nr=nr,angles=5,action=action,combined=total))
    for t in (150,250,300):
        item = record(f"temperature/a1-overlap-{t}-64")
        ov = item["action_curvature_to_temperature_mode_overlap"]
        check(0 <= ov <= 1, "temperature mode overlap")
        MACROS[f"overlap{t}"] = f"{ov:.3f}"
    return publish("soft", rows)


def anchors():
    rows = []
    for stride in (1,4,8,16):
        rec = record(f"adjoint/cbe-sparse-hermite-{stride}")
        y = np.asarray(rec["rows"])
        check(y.shape == (5,33,3), "five radial cuts")
        factor = disk_integral(y[:,:,1] - y[:,:,0], 4)
        close(factor, rec["rate"], "Hermite replay")
        cost = rec["path_EF"] + 36*rec["fd_Hessians"] + 31*rec["goal_cubic_trace"]
        check(cost == rec["equiv_bead_grad_batches"], "operation count")
        if stride == 1:
            dense = factor
        error = factor/dense - 1
        MACROS[f"anchor{stride}"] = f"{factor:.6f}"
        MACROS[f"cost{stride}"] = str(cost)
        MACROS[f"shift{stride}"] = f"{error*100:+.4f}"
        rows.append(dict(stride=stride, factor=factor, relative_to_dense=error, cost=cost,
                         force=rec["path_EF"], hessian=rec["fd_Hessians"],
                         cubic=rec["goal_cubic_trace"], held_out=rec["heldout_ef"]))
    return publish("anchors", rows)


def by_temperature(path, prefix):
    rows = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith(prefix):
            d = dict(v.split("=", 1) for v in line.split() if "=" in v)
            rows[float(d["T"])] = d
    return rows


def rates():
    """Reconstruct finite sums from individual actions, curvatures and mode products."""
    rows = []
    orbits = record("uniform/cbe-orbit-prefactor-256")
    totals = record("repeats/cbe-repeat-totals")
    primitive = record("uniform/cbe-lawrence-refinement")
    for j in record("uniform/cbe-endpoint")["jets"]:
        close(j["bare"]-(j["n0"]+.5*j["n2"])/8, j["kappa"], "signed inverse")
    check(j["kappa_abs"] < 0 < j["kappa"], "unstable mode sign")
    MACROS["signed"] = rf"\num{{{j['kappa']:.4e}}}"
    MACROS["unsigned"] = rf"\num{{{j['kappa_abs']:.4e}}}"
    for t, quantum in (("250",3.1e-21), ("300",8.4e-20)):
        r, o, sums = RATES[t], orbits["rows"][t], totals[t]
        tst = r["k_TST"]
        close(r["beyer_mctdh"], quantum, "same-surface quantum benchmark")
        close(tst*r["kappa"], r["k"], "isolated orbit")
        z = np.pi*o["tau"]/orbits["header"]["tcN"]
        d = o["delta"]
        k = o["kappa"]*(math.exp(-d)/math.sqrt(4*math.pi*d)+ndtr(math.sqrt(2*d)))
        current = tst * (z/math.sin(z) + k)
        close(current, primitive[t]["N256"], "primitive uniform term", rtol=2e-11)
        close(current, sums["one_repeat"], "primitive comparator", rtol=2e-11)
        row = dict(T=int(t), kTST=tst, quantum=quantum, conventional=r["k"]/quantum,
                   first=current/quantum)
        g = by_temperature("records/benchmarks/goswami_factor_multisystem.txt", "cbe.row ")
        m = by_temperature("records/data/records/cbe-matched/cbe-matched.txt", "row ")
        row["flux"] = math.exp(float(g[float(t)]["ln_g"]))*row["conventional"]
        row["matched"] = math.exp(float(m[float(t)]["ln_kappa_u"]))*tst/quantum
        for n in (2,3,4):
            temp = int(t)*n
            if n == 4:
                p = record(f"repeats/complex-sparse-repeat-256-{temp}-n4")
                expected = sums["n4_exploratory"]["rate_if_used"]
            else:
                p = record(f"repeats/complex-repeat-128-n{n}")[str(temp)]
                expected = sums["additions"][n-2]["rate"]
            check(p["n"] == n and p["N"] == n*(256 if n == 4 else 128), "repeat mesh")
            check(p["B_n"] > 0 and p["Zratio"] > 0 and p["delta"] > 0, "real response")
            check(abs(p["phase_relative_imag"]) < 1e-7 and p["phase_relative_real"] > .999,
                  "complex phase")
            check(p["next_growth"] < .01 and max(map(abs,p["floquet_args"])) < .01,
                  "independent Floquet diagnostic")
            u = math.sqrt(p["delta"])
            diff = (1/(math.sqrt(math.pi)*u)-erfcx(u)) / 2
            addition = (-1)**n*p["tau"]*math.sqrt(2*math.pi*p["B_n"])*p["Zratio"]*diff
            close(addition, p["kappa_signed"], "signed contribution", rtol=1e-11)
            current += tst*addition
            close(current, expected, "repeat partial sum", rtol=1e-11)
            row[f"n{n}"] = current/quantum
        e = record("energy/cbe-energy-convergence")[t]
        integral = energy.verify(int(t), e)
        close(integral*tst/quantum, e["ratio_quantum"], "thermal integral",
              rtol=2e-10)
        check(abs(e["identity_residual"]) < 1e-9, "integration by parts")
        row["energy"] = integral*tst/quantum
        for key in ("first","n2","n3","n4","energy","conventional"):
            MACROS[f"{key}{t}"] = f"{row[key]:.4f}"
        rows.append(row)
    coarse = record("repeats/complex-repeat-128-n4")["1200"]["next_growth"]
    check(coarse > .01, "coarse fourth repeat should fail the Floquet diagnostic")
    MACROS["coarseGrowth"] = f"{coarse:.3f}"
    MACROS["refinedGrowth"] = rf"\num{{{p['next_growth']:.3e}}}"
    return publish("rate-ratios",rows)


def resonances():
    """Check the small projected matrices and both signs of each frequency crossing."""
    for r in record("energy/cbe-12-resonance"):
        g = np.array(r["matrix"])
        full = np.diag(r["unperturbed"])
        full[:3,3:] = g
        full[3:,:3] = g.T
        close(float(np.mean(r["omega_b"])-sum(r["omega_a"])), r["detuning"],
              "one-to-two detuning", atol=1e-16)
        np.testing.assert_allclose(np.linalg.svd(g,compute_uv=False), r["singular_values"],
                                   rtol=1e-11)
        np.testing.assert_allclose(np.linalg.eigvalsh(full), r["eigenvalues"], rtol=1e-12)
    MACROS["coupling"] = rf"\num{{{r['singular_values'][0]:.4e}}}"
    MACROS["detuning"] = rf"\num{{{r['detuning']:.4e}}}"
    modes = record("energy/cbe-orbit-resonant-cubic")
    roots = []
    for n in (128,256):
        found = record(f"energy/cbe-12-crossings-{n}")
        check(len(found) == 2, "two frequency crossings")
        for i, root in enumerate(found):
            a,b = root["initial_bracket"]
            check(a["detune"]*b["detune"] < 0 and a["T"] < root["root"] < b["T"],
                  "bracketed crossing")
            check(abs(root["best"]["detune"]) < 1e-10, "root residual")
            item = dict(N=n, orbit_temperature=root["root"], detuning=root["best"]["detune"],
                        singular=None)
            MACROS[f"root{n}.{i}"] = f"{root['root']:.2f}"
            if n == 256:
                close(modes[i]["T"], root["root"], "projected cubic point")
                coeff = modes[i]["coeff"][-1]
                values = np.linalg.svd(coeff["block"],compute_uv=False)
                np.testing.assert_allclose(values, coeff["singular"], rtol=1e-12)
                item["singular"] = float(values[0])
                MACROS[f"cubic{i}"] = rf"\num{{{values[0]:.3e}}}"
            roots.append(item)
    return publish("resonance",roots)


def main():
    report = dict(parity=parity(), soft=soft(), anchors=anchors(), rates=rates(),
                  crossings=resonances())
    convention = read(CHECKS / "cbe.json")
    for t, d in convention["temperatures"].items():
        MACROS[f"force{t}"] = rf"\num{{{d['log_change']:+.3e}}}"
    MACROS["gradientRatio"] = f"{convention['directional_scale']:.10f}"
    (CHECKS / "response.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    lines = [r"\defV{response.%s}{%s}" % pair for pair in sorted(MACROS.items())]
    Path("results/response.tex").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
