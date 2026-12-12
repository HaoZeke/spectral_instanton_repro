"""Build the head to head table, the CSV, and the macros from the raw logs.

The H + CH4 and malonaldehyde rows are scored here against the references of
scripts/si/src/references.py, the bracketed bead limits that the main text uses,
from the factor each raw row stores. The run-time `rel` of those rows was
taken against an even-power extrapolation; that extrapolation is reported as
a separate check (mh.ext*).
"""
import csv
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "si" / "src"))
from stats import type7_summary  # noqa: E402
from references import (  # noqa: E402
    cbe_extrapolation_check,
    cbe_reference,
    malo_reference,
    meets_bar,
)

RAWS = (
    REPO / "records" / "logs" / "raw" / "runs.jsonl",
    REPO / "records" / "logs" / "raw" / "polyrate-cbe.jsonl",
    REPO / "records" / "logs" / "raw" / "malo.jsonl",
)
CSV_PATH = REPO / "results" / "csv" / "h2h-matched.csv"
TEX_PATH = REPO / "results" / "tables" / "si-matched.tex"
NUM_PATH = REPO / "results" / "matched-nums.tex"
RATE = REPO / "records" / "data" / "cbe-rate.json"

# Zhang et al., J. Chem. Theory Comput. 21, 7517 (2025), doi 10.1021/acs.jctc.5c00673,
# Table 1: the tunneling factor kappa of the rows trained on the analytic potential.
ZHANG = {
    300: {40: 11.80, 160: 10.01, 320: 9.93},
    150: {40: 4.63e5, 160: 9.54e4, 320: 8.82e4},
}

NAMES = {
    "spectral": "spectral",
    "ipi-doc": "i-PI example",
    "ipi-ms": "i-PI ladder",
    "eckart": "spectral",
    "doublewell": "spectral",
    "ipi-eck": "i-PI",
    "ipi-dw": "i-PI",
    "polyrate": "Polyrate 2023",
}
ORDER = {
    ("spectral", "300"): 0,
    ("ipi-doc", "300"): 1,
    ("ipi-ms", "300"): 2,
    ("spectral", "150"): 3,
    ("ipi-doc", "150"): 4,
    ("ipi-ms", "150"): 5,
    ("eckart", "2"): 6,
    ("eckart", "4"): 7,
    ("eckart", "8"): 8,
    ("doublewell", "2.0"): 9,
    ("doublewell", "1.0"): 10,
    ("doublewell", "0.5"): 11,
    ("doublewell", "0.25"): 12,
    ("ipi-eck", "2"): 13,
    ("ipi-eck", "4"): 14,
    ("ipi-eck", "8"): 15,
    ("ipi-dw", "2.0"): 16,
    ("ipi-dw", "1.0"): 17,
    ("ipi-dw", "0.5"): 18,
    ("ipi-dw", "0.25"): 19,
    ("polyrate", "cbe300"): 20,
    ("spectral", "100"): 21,
}


def load_rows():
    rows = []
    for path in RAWS:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit("raw logs are empty")
    return rows


def is_methane_rate_run(row):
    return row["family"] in ("spectral", "ipi-doc", "ipi-ms") and not (
        row["family"] == "spectral" and str(row["key"]) == "100"
    )


def reference_of(row, cbe, malo):
    """The reference that scores this row, or None for a closed-form arm."""
    family, key = row["family"], str(row["key"])
    if family == "spectral" and key == "100":
        return malo
    if is_methane_rate_run(row):
        return cbe[key]
    if family == "polyrate":
        return cbe["300"]
    return None


def rescore(rows):
    """Relative error and bar of each row against its bracketed reference."""
    cbe = cbe_reference()
    malo = malo_reference()
    out = []
    for row in rows:
        ref = reference_of(row, cbe, malo)
        if ref is not None:
            kappa = row.get("kappa")
            rel = None if kappa is None else kappa / ref["kappa"] - 1.0
            ok = meets_bar(rel, ref["half_width"])
            row = dict(row, kappa_ref=ref["kappa"], rel=rel, meets_bar=ok, success=ok)
        out.append(row)
    return out


def k_tst(temperature, rate):
    key = str(int(temperature))
    if key in rate["rates"] and float(temperature) in (250.0, 300.0):
        return rate["rates"][key]["k_TST"]
    kB = rate["kB_ha_per_K"]
    beta = 1.0 / (kB * temperature)

    def q_vib(omega):
        q = 1.0
        for w in omega:
            q *= 1.0 / (2.0 * math.sinh(0.5 * beta * w))
        return q

    qvib = q_vib(rate["omega_ts"]) / q_vib(rate["omega_ch4"])
    kt = kB * temperature
    mu = rate["mu_electron_mass"]
    q_trans = (mu * kt / (2.0 * math.pi)) ** 1.5
    k_au = (kt / (2.0 * math.pi)) * rate["qrot_ratio"] * qvib / q_trans
    k_au *= math.exp(-beta * rate["barrier_ha"])
    return k_au * (rate["bohr_cm"] ** 3) / rate["au_time_s"]


def system_of(row):
    if row["family"] == "spectral" and str(row["key"]) == "100":
        return "malonaldehyde, 100 K"
    if is_methane_rate_run(row):
        return f"H + CH4, {row['key']} K"
    if row["family"] in ("eckart", "ipi-eck"):
        return f"Eckart, beta/beta_c={row['key']}"
    if row["family"] in ("doublewell", "ipi-dw"):
        return f"double well, V0={row['key']}"
    return "H + CH4, CBE"


def median_of(values):
    clean = [v for v in values if v is not None]
    if len(clean) < 6:
        return None
    return type7_summary(clean)


def cell(value, digits=6):
    if value is None:
        return "none"
    if isinstance(value, float) and abs(value) < 1e6 and value.is_integer():
        return str(int(value))
    return f"{value:.{digits}g}"


def tex_escape(text):
    return (text.replace("\\", "\\textbackslash{}")
            .replace("&", "\\&")
            .replace("%", "\\%")
            .replace("_", "\\_"))


def macro(name, value):
    return f"\\defV{{{name}}}{{{value}}}"


def num_macro(name, value, spec):
    if value is None:
        return macro(name, "none")
    return macro(name, spec.format(value))


def main():
    rows = rescore(load_rows())
    rate = json.loads(RATE.read_text())
    groups = {}
    for row in rows:
        groups.setdefault((row["family"], str(row["key"])), []).append(row)
    out_rows = []
    for key, samples in groups.items():
        family, arm = key
        # A failed optimizer still spent force calls. Use that count.
        gradients = []
        for sample in samples:
            if sample.get("gradient") is not None:
                gradients.append(sample["gradient"])
            elif sample.get("force_calls") is not None:
                gradients.append(sample["force_calls"])
        wall = median_of([r["seconds"] for r in samples])
        energy = median_of([r["energy"] for r in samples])
        gradient = median_of(gradients)
        hessian = median_of([r["hessian"] for r in samples])
        action = median_of([r["action"] for r in samples])
        kappa = median_of([r["kappa"] for r in samples])
        rel = median_of([r["rel"] for r in samples])
        n = len(samples)
        n_ok = sum(bool(r.get("meets_bar", r.get("success"))) for r in samples)
        n_conv = sum(bool(r.get("converged")) for r in samples)
        k_med = None
        if kappa is not None and is_methane_rate_run(samples[0]):
            k_med = kappa["median"] * k_tst(float(arm), rate)
        out_rows.append({
            "system": system_of(samples[0]),
            "code": NAMES.get(family, family),
            "family": family,
            "key": arm,
            "n": n,
            "n_converged": n_conv,
            "n_bar": n_ok,
            "n_success": n_ok,
            "wall_median_s": None if wall is None else wall["median"],
            "wall_q1_s": None if wall is None else wall["q1_type7"],
            "wall_q3_s": None if wall is None else wall["q3_type7"],
            "energy_median": None if energy is None else energy["median"],
            "gradient_median": None if gradient is None else gradient["median"],
            "hessian_median": None if hessian is None else hessian["median"],
            "action_median": None if action is None else action["median"],
            "kappa_median": None if kappa is None else kappa["median"],
            "rel_median": None if rel is None else rel["median"],
            "k_median": k_med,
        })
    out_rows.sort(key=lambda r: ORDER.get((r["family"], r["key"]), 99))
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(out_rows[0].keys()), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(out_rows)
    lines = ["% Generated by scripts/make_h2h_tables.py from logs/raw. Do not edit."]
    for row in out_rows:
        rel = "none" if row["rel_median"] is None else f"{row['rel_median']:.3e}"
        q1 = "none" if row["wall_q1_s"] is None else f"{row['wall_q1_s']:.4g}"
        q3 = "none" if row["wall_q3_s"] is None else f"{row['wall_q3_s']:.4g}"
        lines.append(
            f"{tex_escape(row['system'])} & {tex_escape(row['code'])} & "
            f"{row['n_converged']}/{row['n']} & {row['n_bar']}/{row['n']} & "
            f"{cell(row['wall_median_s'], 4)} & "
            f"{cell(row['energy_median'])} & {cell(row['gradient_median'])} & "
            f"{cell(row['hessian_median'])} & {cell(row['kappa_median'])} & {rel} \\\\"
        )
    TEX_PATH.write_text("\n".join(lines) + "\n")

    by = {(r["family"], r["key"]): r for r in out_rows}
    spec300 = by[("spectral", "300")]
    spec150 = by[("spectral", "150")]
    doc300 = by[("ipi-doc", "300")]
    k300 = rate["rates"]["300"]["k"]
    k250 = rate["rates"]["250"]["k"]
    z40 = ZHANG[300][40]
    z320 = ZHANG[300][320]
    z150 = ZHANG[150][320]
    defs = [
        "% Generated by scripts/make_h2h_tables.py from logs/raw. Do not edit.",
        macro("mh.s300.t", f"\\qty{{{spec300['wall_median_s']:.4g}}}{{\\second}}"),
        macro("mh.s150.t", f"\\qty{{{spec150['wall_median_s']:.4g}}}{{\\second}}"),
        macro("mh.m300.t", f"\\qty{{{by[('ipi-ms','300')]['wall_median_s']:.4g}}}{{\\second}}"),
        macro("mh.m150.t", f"\\qty{{{by[('ipi-ms','150')]['wall_median_s']:.4g}}}{{\\second}}"),
        macro("mh.d300.k", f"\\num{{{doc300['kappa_median']:.8g}}}"),
        macro("mh.d300.rel", f"\\num{{{doc300['rel_median']:.3e}}}"),
        macro("mh.m300.rel", f"\\num{{{by[('ipi-ms','300')]['rel_median']:.3e}}}"),
        macro("mh.m150.rel", f"\\num{{{by[('ipi-ms','150')]['rel_median']:.3e}}}"),
        macro("mh.s300.rel", f"\\num{{{spec300['rel_median']:.3e}}}"),
        macro("mh.s150.rel", f"\\num{{{spec150['rel_median']:.3e}}}"),
        macro("mh.zdrop", f"\\num{{{(z40 - z320) / z40:.3e}}}"),
        macro("mh.zrel", f"\\num{{{doc300['kappa_median'] / z40 - 1:.3e}}}"),
        macro("mh.s300.zrel", f"\\num{{{spec300['kappa_median'] / z320 - 1:.3e}}}"),
        macro("mh.s150.zrel", f"\\num{{{spec150['kappa_median'] / z150 - 1:.3e}}}"),
        macro("mh.k300", f"\\num{{{k300:.4e}}}"),
        macro("mh.k250", f"\\num{{{k250:.4e}}}"),
        macro("mh.vsSci300", f"\\num{{{k300 / 1.8e-19:.3f}}}"),
        macro("mh.vsSci250", f"\\num{{{k250 / 4.2e-21:.3f}}}"),
        macro("mh.vsFly300", f"\\num{{{k300 / 1.70e-19:.3f}}}"),
        macro("mh.vsFly250", f"\\num{{{k250 / 4.80e-21:.3f}}}"),
        macro("mh.poly.t", f"\\qty{{{by[('polyrate','cbe300')]['wall_median_s']:.4g}}}{{\\second}}"),
        macro("mh.poly.calls", f"\\num{{{int(by[('polyrate','cbe300')]['energy_median'])}}}"),
        macro("mh.poly.h", f"\\num{{{int(by[('polyrate','cbe300')]['hessian_median'])}}}"),
        macro("mh.poly.k", f"\\num{{{by[('polyrate','cbe300')]['kappa_median']:.6g}}}"),
        macro("mh.poly.rel", f"\\num{{{by[('polyrate','cbe300')]['rel_median']:.3e}}}"),
        macro("mh.s300.e", f"\\num{{{int(spec300['energy_median'])}}}"),
        macro("mh.s300.g", f"\\num{{{int(spec300['gradient_median'])}}}"),
        macro("mh.s300.h", f"\\num{{{int(spec300['hessian_median'])}}}"),
        macro("mh.m300.e", f"\\num{{{int(by[('ipi-ms','300')]['energy_median'])}}}"),
        macro("mh.m300.g", f"\\num{{{int(by[('ipi-ms','300')]['gradient_median'])}}}"),
        macro("mh.m300.h", f"\\num{{{int(by[('ipi-ms','300')]['hessian_median'])}}}"),
    ]
    cbe = cbe_reference()
    check = cbe_extrapolation_check()
    for T in ("300", "150"):
        ref = cbe[T]
        ext = check[T]["kappa"]
        dev = ext / ref["kappa"] - 1.0
        defs.extend([
            macro(f"mh.ref{T}.k", f"\\num{{{ref['kappa']:.10g}}}"),
            macro(f"mh.ref{T}.hw", f"\\num{{{ref['half_width']:.2e}}}"),
            macro(f"mh.ext{T}.k", f"\\num{{{ext:.10g}}}"),
            macro(f"mh.ext{T}.dev", f"\\num{{{dev:.2e}}}"),
            macro(f"mh.ext{T}.hws", f"\\num{{{abs(dev) / ref['half_width']:.2g}}}"),
        ])
    if ("spectral", "100") in by:
        malo = by[("spectral", "100")]
        defs.extend([
            macro("mh.malo.t", f"\\qty{{{malo['wall_median_s']:.4g}}}{{\\second}}"),
            num_macro("mh.malo.rel", malo["rel_median"], "\\num{{{:.3e}}}"),
            macro("mh.malo.e", f"\\num{{{int(malo['energy_median'])}}}"),
            macro("mh.malo.h", f"\\num{{{int(malo['hessian_median'])}}}"),
            macro("mh.malo.k", f"\\num{{{malo['kappa_median']:.8g}}}"),
        ])
        main_malo = json.loads((REPO / "records" / "data" / "malo-spectral.json").read_text())
        main_kappa = main_malo["score"]["kappa"]
        # The SI states that the two runs agree inside the reference width.
        assert abs(malo["kappa_median"] / main_kappa - 1.0) < malo_reference()["half_width"]
        defs.append(macro(
            "mh.malo.vsMain", f"\\num{{{malo['kappa_median'] / main_kappa - 1.0:.2e}}}"
        ))
    NUM_PATH.write_text("\n".join(defs) + "\n")
    print(f"rows {len(out_rows)}")


if __name__ == "__main__":
    main()
