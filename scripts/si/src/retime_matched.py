#!/usr/bin/env python3
"""Interleaved spectral and i-PI timings on one core.

Six fresh processes of each arm. The arms are the spectral factor and the
i-PI 3.3.1 ring-polymer instanton on H + CH4 at 150 K and at 300 K, and the
Eckart and double-well checks. The schedule shuffles the arms inside each
cycle. The median of six sorted times is the mean of the 3rd and the 4th.
The interval is the Hyndman-Fan type-7 interquartile range.

i-PI climbs half-polymers of 32, 64 and 128 beads, the same rungs as the
stored comparison, and extrapolates ln kappa in even powers of 1/N.
Each CBE force request is counted in the driver. A final physical Hessian
is a central difference over 18 coordinates, two force requests each.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SRC = Path(__file__).resolve().parent
N = 6
SEED = 20261104
CORE = 7
# Central-difference pairs in one i-PI physical Hessian of CH4+H.
HESS_PAIRS = 18 * 2
# One direct energy plus a two-sided difference on 18 coordinates.
ENERGIES_PER_FORCE = 1 + HESS_PAIRS
PIN = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
# Documented i-PI 3.3.1 CH4+H instanton example:
# examples/features/ring_polymer_instanton/rates_multiD_CH4_H/instanton/Vanilla_optimization/input.xml
# Half-polymer of 20 beads, nichols, powell, poly, delta 0.1, biggest_step 0.3,
# energy 5e-6, force 5e-6, position 1e-3, at most 20 steps, Hessian from file.
# The manuscript protocol is the separate arm ipi-ms: half-polymers 32, 64, 128
# and the tolerances recorded in scripts/si/src/run_ipi_cbe.py.
DOC_HALF = 20
DOC_STEPS = 20
DOC_TOL = (5e-6, 5e-6, 1e-3)
ARMS = (
    ("spectral", "300"),
    ("spectral", "150"),
    ("ipi-doc", "300"),
    ("ipi-doc", "150"),
    ("ipi-ms", "300"),
    ("ipi-ms", "150"),
    ("eckart", "2"),
    ("eckart", "4"),
    ("eckart", "8"),
    ("doublewell", "2.0"),
    ("doublewell", "1.0"),
    ("doublewell", "0.5"),
    ("doublewell", "0.25"),
    ("ipi-eck", "2"),
    ("ipi-eck", "4"),
    ("ipi-eck", "8"),
    ("ipi-dw", "2.0"),
    ("ipi-dw", "1.0"),
    ("ipi-dw", "0.5"),
    ("ipi-dw", "0.25"),
)
# One relative-error threshold for every code and every system.
from references import BAR, meets_bar  # noqa: E402
COMMAND = "python3 scripts/si/src/retime_matched.py"


def pin():
    os.sched_setaffinity(0, {CORE})
    for name in PIN:
        os.environ[name] = "1"


def write_result(path, payload):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload) + "\n")


def once_spectral(temperature):
    import bench_cbe_fast as bench

    _coeff, _path, rec = bench.run(float(temperature))
    calls = rec["calls"]
    return {
        "seconds": rec["wall_seconds"],
        "kappa": rec["score"]["kappa"],
        "action": rec["score"]["action"],
        "gradient": calls["gradient"],
        "hessian": calls["hessian"],
        "energy": calls["energy"],
        "cosine_modes": rec["cosine_modes"],
        "nq": rec["nq"],
        "converged": True,
    }


def once_eckart(ratio):
    import run_eckart as eck

    rec = eck.spectral_once(int(ratio), eck.ALPHA_H)
    exact = eck.analytic_kappa(eck.ALPHA_H, int(ratio))
    calls = rec["calls"]
    return {
        "seconds": rec["seconds"],
        "kappa": rec["kappa"],
        "action": rec["action_rel"],
        "kappa_ref": exact["kappa"],
        "cosine_modes": rec["cosine_modes"],
        "hill_modes": rec["hill_modes"],
        "gradient": calls["gradient"],
        "hessian": calls["hessian"],
        "energy": calls["energy"],
        "converged": True,
    }


def once_doublewell(v0):
    import run_doublewell as dw

    info = dw.well(float(v0))
    rec = dw.spectral_phi2(info)
    phi_exact = (1.0 / (12.0 * info["omega2"])) ** 0.5
    split = dw.splitting(rec["phi"], info["action"])
    split_ref = dw.splitting(phi_exact, info["action"])
    return {
        "seconds": rec["seconds"],
        "phi2": rec["phi2"],
        "kappa": split,
        "action": info["action"],
        "kappa_ref": split_ref,
        "nq": rec["nq"],
        "hill_modes": rec["hill_modes"],
        "gradient": 0,
        "hessian": 0,
        "energy": 0,
        "converged": True,
    }


def _read_count(path):
    if not path.exists():
        return 0
    return int(path.read_text().strip())


def doc_input_xml(temperature, nbeads, prefix):
    """i-PI input taken from the documented Vanilla_optimization example."""
    end_tag = "<" + "/" + "opt>"
    energy, force, position = DOC_TOL
    return f"""<simulation verbosity='low'>
  <output prefix='{prefix}'>
    <properties stride='1' filename='out'> [ step, potential ] </properties>
  </output>
  <total_steps> {DOC_STEPS} </total_steps>
  <ffsocket name='cbe' mode='unix'>
    <address> {prefix} </address>
  </ffsocket>
  <system>
    <initialize nbeads='{nbeads}'>
      <file mode='xyz'> ts.xyz </file>
      <cell mode='abc'> [200.0, 200.0, 200.0] </cell>
      <velocities mode='thermal' units='kelvin'> 0.0 </velocities>
    </initialize>
    <forces>
      <force forcefield='cbe'> </force>
    </forces>
    <ensemble>
      <temperature units='kelvin'> {temperature} </temperature>
    </ensemble>
    <motion mode='instanton'>
      <instanton mode='rate'>
        <alt_out> 10 </alt_out>
        <tolerances>
          <energy> {energy} </energy>
          <force> {force} </force>
          <position> {position} </position>
        </tolerances>
        <delta> 0.1 </delta>
        <opt> nichols {end_tag}
        <hessian_update> powell </hessian_update>
        <hessian_asr> poly </hessian_asr>
        <hessian_final> True </hessian_final>
        <biggest_step> 0.3 </biggest_step>
        <hessian mode='file' shape='(18, 18)'> hessian.dat </hessian>
      </instanton>
    </motion>
  </system>
</simulation>
"""


def once_ipi(temperature, protocol):
    os.environ.setdefault("IPI_WORK", "var/matched/ipi")
    os.environ["IPI_FORCE_COUNT"] = "force.count"
    import run_ipi_cbe as r

    temperature = float(temperature)
    z = np.load(r.SADDLE)
    if protocol == "doc":
        rungs_half = (DOC_HALF,)
        steps = DOC_STEPS
    else:
        rungs_half = (32, 64, 128)
        steps = 100
    base = r.WORK / "matched" / protocol / f"t{int(temperature)}"
    t0 = time.perf_counter()
    ladder = []
    force_calls = 0
    hessian_builds = 0
    rungs = []
    for n_half in rungs_half:
        work = base / f"n{n_half}"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        r.write_ts(work, z["x"], z["h"])
        tag = f"m{protocol}{int(temperature)}n{n_half}{os.getpid()}"
        if protocol == "doc":
            xml = doc_input_xml(temperature, n_half, tag)
        else:
            xml = r.input_xml(temperature, n_half, steps, tag)
        (work / "input.xml").write_text(xml)
        info = r.run_one(work, temperature, n_half, steps, tag)
        nforce = _read_count(work / "force.count")
        text = (work / "ipi.out").read_text(errors="replace") if (work / "ipi.out").exists() else ""
        builds = text.count("We are going to compute the final hessian")
        force_calls += nforce
        hessian_builds += builds
        rungs.append({
            "half_beads": n_half,
            "force_calls": nforce,
            "hessian_builds": builds,
            "opt_seconds": info["seconds"],
            "converged_marker": info["converged_marker"],
            "returncode": info["returncode"],
        })
        if not info["converged_marker"]:
            return {
                "seconds": time.perf_counter() - t0,
                "kappa": None,
                "gradient": None,
                "hessian": hessian_builds,
                "energy": ENERGIES_PER_FORCE * force_calls,
                "force_calls": force_calls,
                "hessian_builds": hessian_builds,
                "rungs": rungs,
                "converged": False,
                "failed_half": n_half,
            }
        kap = r.score(work, temperature)
        ladder.append(kap)
    if len(ladder) == 1:
        ext = {"kappa_inf": ladder[0]["kappa"], "log_kappa_inf": ladder[0]["log_kappa"]}
    else:
        ext = r.extrapolate(ladder)
    hess_force = HESS_PAIRS * hessian_builds
    return {
        "seconds": time.perf_counter() - t0,
        "kappa": ext["kappa_inf"],
        "log_kappa": ext["log_kappa_inf"],
        "action": ladder[-1]["action"],
        "gradient": force_calls - hess_force,
        "hessian": hessian_builds,
        "energy": ENERGIES_PER_FORCE * force_calls,
        "force_calls": force_calls,
        "hessian_force_calls": hess_force,
        "full_beads": [row["full_beads"] for row in ladder],
        "kappa_n": [row["kappa"] for row in ladder],
        "rungs": rungs,
        "protocol": protocol,
        "converged": True,
    }


def _cbe_ref(temperature):
    from references import cbe_reference

    return cbe_reference()[str(int(float(temperature)))]


def _judge(payload):
    """Relative error against the independent reference. Convergence stays separate."""
    kappa = payload.get("kappa")
    ref = payload.get("kappa_ref")
    if kappa is None or ref is None or ref == 0:
        payload["rel"] = None
        payload["meets_bar"] = False
    else:
        payload["rel"] = kappa / ref - 1.0
        payload["meets_bar"] = meets_bar(payload["rel"], payload.get("ref_half_width", 0.0))
    payload["success"] = bool(payload["meets_bar"])
    return payload


def once(family, key):
    pin()
    if family == "spectral":
        payload = once_spectral(key)
        ref = _cbe_ref(key)
        payload["kappa_ref"] = ref["kappa"]
        payload["ref_half_width"] = ref["half_width"]
    elif family == "ipi-doc":
        payload = once_ipi(key, "doc")
        ref = _cbe_ref(key)
        payload["kappa_ref"] = ref["kappa"]
        payload["ref_half_width"] = ref["half_width"]
    elif family == "ipi-ms":
        payload = once_ipi(key, "ms")
        ref = _cbe_ref(key)
        payload["kappa_ref"] = ref["kappa"]
        payload["ref_half_width"] = ref["half_width"]
    elif family == "eckart":
        payload = once_eckart(key)
    elif family == "doublewell":
        payload = once_doublewell(key)
    elif family in ("ipi-eck", "ipi-dw"):
        import run_ipi_1d as one

        payload = one.once(family, key)
        if family == "ipi-eck":
            from references import eckart_reference

            payload["kappa_ref"] = eckart_reference(key)["kappa"]
        else:
            from references import doublewell_reference

            payload["kappa_ref"] = doublewell_reference(key)["kappa"]
    else:
        raise SystemExit(f"unknown arm {family}")
    payload["family"] = family
    payload["key"] = key
    return _judge(payload)


def spawn(family, key, result):
    env = os.environ.copy()
    for name in PIN:
        env[name] = "1"
    env["TMPDIR"] = "var/scratch"
    env["NUMBA_CACHE_DIR"] = "var/numba"
    env["IPI_WORK"] = "var/matched/ipi"
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    Path("var/scratch").mkdir(parents=True, exist_ok=True)
    Path("var/numba").mkdir(parents=True, exist_ok=True)
    cmd = [
        "taskset", "-c", str(CORE),
        sys.executable, str(Path(__file__).resolve()),
        "--once", family, key,
        "--result", str(result),
    ]
    proc = subprocess.run(cmd, cwd=REPO, env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"run failed: {family} {key} code {proc.returncode}")
    return json.loads(Path(result).read_text())


def summarize(samples):
    sys.path.insert(0, str(SRC))
    from stats import type7_summary

    return type7_summary(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", nargs=2)
    parser.add_argument("--result")
    args = parser.parse_args()
    if args.once:
        payload = once(args.once[0], args.once[1])
        write_result(args.result, payload)
        return 0

    os.chdir(REPO)
    os.environ["TMPDIR"] = "var/scratch"
    Path("var/scratch").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRC))
    from runlog import close_log, open_log, utc_now

    log_path = Path("logs/matched-h2h.log")
    code = 1
    handle, fields = open_log(log_path, COMMAND)
    try:
        pin()
        rng = np.random.default_rng(SEED)
        schedule = []
        for cycle in range(1, N + 1):
            order = list(ARMS)
            rng.shuffle(order)
            for family, key in order:
                schedule.append({"cycle": cycle, "family": family, "key": key})
        groups = {(family, key): [] for family, key in ARMS}
        raw = Path("logs/raw/runs.jsonl")
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_text("")
        scratch = Path("var/matched/results")
        scratch.mkdir(parents=True, exist_ok=True)
        for i, step in enumerate(schedule):
            result = scratch / f"{i:03d}.json"
            start = utc_now()
            payload = spawn(step["family"], step["key"], result)
            end = utc_now()
            step["utc_start"] = start
            step["utc_end"] = end
            step["seconds"] = payload["seconds"]
            step["converged"] = payload.get("converged")
            groups[(step["family"], step["key"])].append(payload)
            raw = Path("logs/raw/runs.jsonl")
            raw.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "cycle": step["cycle"],
                "family": step["family"],
                "key": step["key"],
                "seconds": payload["seconds"],
                "success": bool(payload.get("meets_bar")),
                "meets_bar": bool(payload.get("meets_bar")),
                "converged": bool(payload.get("converged")),
                "energy": payload.get("energy"),
                "gradient": payload.get("gradient"),
                "hessian": payload.get("hessian"),
                "force_calls": payload.get("force_calls"),
                "action": payload.get("action"),
                "kappa": payload.get("kappa"),
                "kappa_ref": payload.get("kappa_ref"),
                "rel": payload.get("rel"),
                "utc_start": start,
                "utc_end": end,
            }
            with raw.open("a", encoding="utf-8") as raw_handle:
                raw_handle.write(json.dumps(record) + "\n")
            line = (
                f"cycle {step['cycle']} {step['family']} {step['key']} "
                f"{payload['seconds']:.6f} s converged {int(bool(payload.get('converged')))} "
                f"bar {int(bool(payload.get('meets_bar')))} "
                f"{start} {end}\n"
            )
            sys.stdout.write(line)
            sys.stdout.flush()
            handle.write(line)
            handle.flush()
        summary = {}
        for (family, key), rows in groups.items():
            walls = summarize([r["seconds"] for r in rows])
            entry = {
                "wall_s": walls,
                "n": len(rows),
                "n_converged": sum(bool(r.get("converged")) for r in rows),
                "n_bar": sum(bool(r.get("meets_bar")) for r in rows),
                "n_success": sum(bool(r.get("meets_bar")) for r in rows),
            }
            for count_name in ("gradient", "hessian", "energy", "force_calls", "kappa", "action", "rel"):
                values = [r[count_name] for r in rows if r.get(count_name) is not None]
                if len(values) >= N:
                    entry[count_name] = summarize(values)
                elif values:
                    entry[count_name] = {"n": len(values), "samples": values}
            summary[f"{family}:{key}"] = entry
            wall = walls
            handle.write(
                f"{family}:{key} median {wall['median']:.6g} "
                f"q1 {wall['q1_type7']:.6g} q3 {wall['q3_type7']:.6g}\n"
            )
        from references import cbe_extrapolation_check, cbe_reference

        reference = cbe_reference()
        extrapolation = cbe_extrapolation_check()
        block = {
            "command": COMMAND,
            "seed": SEED,
            "n": N,
            "median": "mean of the 3rd and 4th sorted samples",
            "iqr": "Hyndman-Fan type 7",
            "fresh_process": True,
            "core": CORE,
            "thread_pinning": {name: "1" for name in PIN},
            "header": fields,
            "ipi_rungs_half": [32, 64, 128],
            "energies_per_force": ENERGIES_PER_FORCE,
            "hessian_force_pairs": HESS_PAIRS,
            "bar": BAR,
            "reference": reference,
            "extrapolation_check": extrapolation,
            "arm_order_before_shuffle": [list(a) for a in ARMS],
            "schedule": schedule,
            "summary": summary,
            "samples": {
                f"{family}:{key}": rows for (family, key), rows in groups.items()
            },
        }
        out = REPO / "data" / "matched-h2h.json"
        out.write_text(json.dumps(block, indent=2) + "\n")
        handle.write("wrote data/matched-h2h.json\n")
        code = 0
    finally:
        close_log(handle, code)
    return code


if __name__ == "__main__":
    sys.exit(main())
