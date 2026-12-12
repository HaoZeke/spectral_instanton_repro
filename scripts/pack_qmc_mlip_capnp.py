"""Pack MLIP convergence tests and DMC-corrected WKB rates.

The packed level identifiers match the published record schema.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import capnp

REPO = Path(__file__).resolve().parents[1]
SCHEMA_DIR = REPO / "workflow" / "schema"
SCHEMA = capnp.load(str(SCHEMA_DIR / "SpectralBench.capnp"), imports=[str(SCHEMA_DIR)])


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: pack_qmc_mlip_capnp.py <h3_full_analysis.json> <mlip_instanton_v2_results.json> [out.capnp]")
    qmc_json = Path(sys.argv[1])
    mlip_json = Path(sys.argv[2])
    out_capnp = Path(sys.argv[3]) if len(sys.argv) > 3 else REPO / "results" / "qmc_mlip_benchmarks.capnp"

    qmc = json.loads(qmc_json.read_text())
    mlip = json.loads(mlip_json.read_text())

    msg = SCHEMA.QmcMlipBenchmarkReport.new_message()
    msg.schemaVersion = 1
    prov = msg.provenance
    prov.hostname = "cluster-gpu"
    prov.gitSha = "qmcpackc-v0.2.1"
    prov.slurmPartition = "gpu_mig / gpu / rome"
    prov.slurmNodes = 1
    prov.slurmNtasks = 1
    prov.slurmCpusPerTask = 9
    prov.slurmGpusPerNode = 1
    prov.timestampUtc = "2026-12-06T22:00:00Z"

    # 1) MLIP rows
    mlip_flat = []
    for mname, mdata in mlip.get("models", {}).items():
        if "H+H2_V_barrier_kcal" in mdata:
            mlip_flat.append({
                "model": mname,
                "system": "H+H2",
                "method": "barrier_check",
                "temperature_k": 300.0,
                "barrier_kcal": float(mdata["H+H2_V_barrier_kcal"]),
                "nu_b_cm1": 0.0,
                "tc_k": 0.0,
                "action_s": 0.0,
                "ln_kappa": 0.0,
                "kappa": 0.0,
                "h_calls": 0,
                "g_calls": 0,
                "wall_s": 0.0,
                "n_neg": -1,
            })
        for sys_name in ("Malonaldehyde", "H+CH4"):
            sdata = mdata.get(sys_name)
            if not sdata:
                continue
            vb = float(sdata["V_barrier_kcal"])
            nub = float(sdata["nu_b_cm1"])
            tc = float(sdata["Tc_K"])
            runs = sdata.get("runs", [])
            if not runs:
                mlip_flat.append({
                    "model": mname,
                    "system": sys_name,
                    "method": "saddle_only",
                    "temperature_k": 0.0,
                    "barrier_kcal": vb,
                    "nu_b_cm1": nub,
                    "tc_k": tc,
                    "action_s": 0.0,
                    "ln_kappa": 0.0,
                    "kappa": 0.0,
                    "h_calls": 0,
                    "g_calls": 0,
                    "wall_s": float(sdata.get("setup_s", 0.0)),
                    "n_neg": int(sdata.get("n_neg_ts", -1)),
                })
            for r in runs:
                mlip_flat.append({
                    "model": mname,
                    "system": sys_name,
                    "method": f"spectral_K{r.get('K', 0)}",
                    "temperature_k": float(r["T_K"]),
                    "barrier_kcal": vb,
                    "nu_b_cm1": nub,
                    "tc_k": tc,
                    "action_s": float(r["S_tot"]),
                    "ln_kappa": float(r["ln_kappa"]),
                    "kappa": float(r["kappa"]),
                    "h_calls": int(r["h_calls"]),
                    "g_calls": int(r["g_calls"]),
                    "wall_s": float(r["wall_s"]),
                    "n_neg": int(r["n_neg"]),
                })
                for bd in r.get("beads", []):
                    mlip_flat.append({
                        "model": mname,
                        "system": sys_name,
                        "method": f"bead_N{bd['N']}",
                        "temperature_k": float(bd["T_K"]),
                        "barrier_kcal": vb,
                        "nu_b_cm1": nub,
                        "tc_k": tc,
                        "action_s": float(bd["S_N"]),
                        "ln_kappa": float(bd["ln_kappa"]),
                        "kappa": float(bd["kappa"]),
                        "h_calls": int(bd["h_calls"]),
                        "g_calls": int(bd["g_calls"]),
                        "wall_s": float(bd["wall_s"]),
                        "n_neg": int(bd["n_neg"]),
                    })

    mlist = msg.init("mlipRows", len(mlip_flat))
    for dst, src in zip(mlist, mlip_flat):
        dst.model = src["model"]
        dst.system = src["system"]
        dst.method = src["method"]
        dst.temperatureK = src["temperature_k"]
        dst.barrierKcal = src["barrier_kcal"]
        dst.nuBarrierCm1 = src["nu_b_cm1"]
        dst.tcK = src["tc_k"]
        dst.actionS = src["action_s"]
        dst.lnKappa = src["ln_kappa"]
        dst.kappa = src["kappa"]
        dst.hessianCalls = src["h_calls"]
        dst.gradientCalls = src["g_calls"]
        dst.wallSeconds = src["wall_s"]
        dst.nNeg = src["n_neg"]

    # 2) QMC DMC point rows
    recs = qmc["records"]
    dlist = msg.init("dmcPoints", len(recs))
    for dst, r in zip(dlist, recs):
        dst.idx = int(r["idx"])
        dst.label = str(r["label"])
        dst.r1Bohr = float(r["r1_bohr"])
        dst.r2Bohr = float(r["r2_bohr"])
        dst.thetaDeg = float(r["theta_deg"])
        dst.eUhfHa = float(r["e_uhf_ha"])
        dst.ePbe0Ha = float(r["e_pbe0_ha"])
        dst.eCcsdtHa = float(r["e_ccsdt_ha"])
        dst.eDmcHa = float(r["e_dmc_ha"])
        dst.sigmaDmcHa = float(r["sigma_dmc_ha"])
        dst.samplesEff = int(r["samples_eff"])
        dst.blocks = int(r["blocks"])
        dst.discardedMser = int(r["discarded"])
        dst.sections = int(r["sections"])
        dst.plateau = bool(r["plateau"])
        dst.plateauLevel = int(r["plateau_level"])
        dst.qmcWallSeconds = float(r["qmc_wall_s"])
        dst.gpDeltaMeanHa = float(r["gp_delta_mean_ha"])
        dst.gpDeltaStdHa = float(r["gp_delta_std_ha"])

    # 3) QMC + baseline + literature rate rows
    rate_rows = []
    temps = [200.0, 250.0, 300.0, 350.0, 400.0]
    for level, key, n_qmc, wall_s in (
        ("PBE0/aug-cc-pVTZ", "pbe0", 0, 0.0),
        ("CCSD(T)/aug-cc-pVTZ", "ccsdt", 0, 0.0),
        ("qmcpackc-DMC+GPRidge", "dmc_gp", int(qmc["dmc_evals"]), float(qmc["dmc_total_wall_s"])),
    ):
        props = qmc[key]
        b_err = float(qmc["barrier_post_std_kcal"]) if key == "dmc_gp" else 0.0
        for T in temps:
            tk = str(T) if str(T) in props["rates"] else str(int(T))
            rt = props["rates"][tk]
            if key == "dmc_gp":
                r_lo, r_hi = qmc["rates_post_ci95"][str(int(T))]
                lk_lo, lk_hi = qmc["ln_kappa_post_ci95"][str(int(T))]
            else:
                r_lo = r_hi = float(rt["k_total_cm3_s"])
                lk_lo = lk_hi = float(rt["ln_kappa"])
            rate_rows.append({
                "system": "H+H2",
                "level": level,
                "T": T,
                "barrier": float(props["barrier_kcal"]),
                "barrier_err": b_err,
                "tc": float(props["Tc_K"]),
                "ln_kappa": float(rt["ln_kappa"]),
                "ln_kappa_lo": float(lk_lo),
                "ln_kappa_hi": float(lk_hi),
                "rate": float(rt["k_total_cm3_s"]),
                "rate_lo": float(r_lo),
                "rate_hi": float(r_hi),
                "n_qmc": n_qmc,
                "wall_s": wall_s,
            })
    for T in temps:
        rate_rows.append({
            "system": "H+H2",
            "level": "Exact-QD (BKMP2)",
            "T": T,
            # Only thermal rates are tabulated by the scattering calculation.
            "barrier": float("nan"),
            "barrier_err": float("nan"),
            "tc": float("nan"),
            "ln_kappa": float("nan"),
            "ln_kappa_lo": float("nan"),
            "ln_kappa_hi": float("nan"),
            "rate": float(qmc["lit_exact_qd"][str(int(T))]),
            "rate_lo": float(qmc["lit_exact_qd"][str(int(T))]),
            "rate_hi": float(qmc["lit_exact_qd"][str(int(T))]),
            "n_qmc": 0,
            "wall_s": 0.0,
        })

    rlist = msg.init("qmcRates", len(rate_rows))
    for dst, src in zip(rlist, rate_rows):
        dst.system = src["system"]
        dst.levelOfTheory = src["level"]
        dst.temperatureK = src["T"]
        dst.barrierKcal = src["barrier"]
        dst.barrierErrKcal = src["barrier_err"]
        dst.tcK = src["tc"]
        dst.lnKappa = src["ln_kappa"]
        dst.lnKappaLo95 = src["ln_kappa_lo"]
        dst.lnKappaHi95 = src["ln_kappa_hi"]
        dst.rateCm3MolS = src["rate"]
        dst.rateLo95 = src["rate_lo"]
        dst.rateHi95 = src["rate_hi"]
        dst.qmcEvaluations = src["n_qmc"]
        dst.wallSeconds = src["wall_s"]

    out_capnp.parent.mkdir(parents=True, exist_ok=True)
    out_capnp.write_bytes(msg.to_bytes_packed())
    print(f"Packed {len(mlip_flat)} MLIP rows, {len(recs)} DMC points, {len(rate_rows)} rate rows -> {out_capnp} ({out_capnp.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
