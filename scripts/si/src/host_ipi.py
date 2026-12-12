"""Head-to-head of si-gpridge-cpmd against i-PI.

The host is the Rust binary. i-PI uses the documented Vanilla instanton input
and, on CBE, the ch4hcbe driver. Each competitor stops at its own convergence
or at ten times the host's force count. Six samples is the serial repeat.
DL-FIND is a column only when ``libdlfind`` imports.
"""

import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
REPO = SRC.parents[2]
sys.path.insert(0, str(SRC))

from ipi_documented import (  # noqa: E402
    FORCE_BUDGET_MULTIPLE,
    PROTON_U,
    REACTANT,
    VANILLA,
    WELL_V0,
    cbe_at_temperature,
    continued_input,
    double_rung,
    force_count,
    ipi_root,
    latest_geometry,
    load_simulation,
    optimize,
    prepare_run,
    saddle_reference,
    score_cbe,
    _example_text,
)
from pes_cbe import AMU, ANGSTROM_TO_BOHR  # noqa: E402
from stats import type7_summary  # noqa: E402

X0_OVER_SQRT_V0 = 5.0
TEMPERATURES = (150.0, 100.0, 50.0)


def _threads(env):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    return env


def host_row(surface, temperature, saddle, minima, pes):
    binary_dir = REPO / "Software" / "spectral-instanton" / "crates" / "spectral-instanton"
    cmd = [
        "rustup",
        "run",
        "1.89.0",
        "cargo",
        "run",
        "--offline",
        "--release",
        "--manifest-path",
        str(binary_dir / "Cargo.toml"),
        "--features",
        "gpridge",
        "--bin",
        "si-gpridge-cpmd",
        "--",
        "--rate",
        "--surface",
        surface,
        "--temperature",
        str(temperature),
        "--saddle",
        str(saddle),
        "--minima",
        str(minima),
    ]
    if surface == "cbe":
        cmd.extend(["--pes", str(pes)])
    proc = subprocess.run(cmd, cwd=REPO, text=True, capture_output=True, check=False, env=_threads(os.environ.copy()))
    if proc.returncode != 0:
        tail = proc.stderr.strip().splitlines()
        detail = tail[-1] if tail else proc.stdout.strip()
        raise RuntimeError(f"host exit {proc.returncode}: {detail}")
    lines = [item for item in proc.stdout.splitlines() if item.startswith("{") and "ln_kappa" in item]
    if not lines:
        raise RuntimeError("the host did not print a rate")
    line = lines[-1]
    row = json.loads(line)
    for key in ("ln_kappa", "bar", "forces", "hvps", "wall_s"):
        if key not in row:
            raise RuntimeError(f"the host row has no {key}")
    return row


def write_f64(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = np.asarray(values, dtype=np.float64).tobytes()
    path.write_bytes(raw)


def xyz_bohr(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0].isalpha():
            rows.extend(float(parts[k]) * ANGSTROM_TO_BOHR for k in (1, 2, 3))
    if not rows:
        raise RuntimeError(f"{path.name} has no atoms")
    return rows


def cbe_inputs(work):
    root = ipi_root()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    saddle = REPO / "Software" / "spectral-instanton" / "crates" / "spectral-instanton" / "testdata" / "cbe_saddle_x.f64"
    if not saddle.is_file():
        raise RuntimeError("the CBE saddle file is missing")
    frames = []
    for name in (root / REACTANT / "init.xyz", root / "examples/features/ring_polymer_instanton/rates_multiD_CH4_H/reactant/phonons/init.xyz"):
        frames.extend(xyz_bohr(name))
    minima = work / "cbe-minima.f64"
    write_f64(minima, frames)
    pes = REPO / "scripts" / "si" / "src" / "libcbe.so"
    if not pes.is_file():
        raise RuntimeError("libcbe.so is not built")
    return saddle, minima, pes


def well_geometry():
    x0 = X0_OVER_SQRT_V0 * math.sqrt(WELL_V0)
    alpha = 1.0 / x0
    saddle = [0.0, 0.0]
    left = [-x0, alpha * x0 * x0]
    right = [x0, alpha * x0 * x0]
    return saddle, left, right, x0


def proton_inputs(work):
    work = Path(work)
    saddle, left, right, _x0 = well_geometry()
    saddle_path = work / "proton-saddle.f64"
    minima_path = work / "proton-minima.f64"
    write_f64(saddle_path, saddle)
    write_f64(minima_path, left + right)
    return saddle_path, minima_path, None


def log_two_sinh(value):
    if not value > 0.0:
        raise RuntimeError("a stable mode did not give a positive sinh argument")
    return value + math.log(-math.expm1(-2.0 * value))


def score_proton(restart, temperature):
    """2D ln kappa from i-PI's Hessian, plus the stable saddle sinh."""
    from ipi.utils.units import unit_to_internal
    from bead import kappa_beads

    sim = load_simulation(restart)
    q = np.array(sim.syslist[0].motion.beads.q, dtype=np.float64)
    pots = np.array(sim.syslist[0].motion.optarrays["old_u"], dtype=np.float64)
    hess = np.array(sim.syslist[0].motion.optarrays["hessian"], dtype=np.float64)
    n_half, width = q.shape
    if width != 3 or hess.shape != (3, 3 * n_half):
        raise RuntimeError("the proton Hessian does not have one 3 by 3 block per bead")
    blocks = np.stack([hess[:, i * 3 : (i + 1) * 3] for i in range(n_half)], axis=0)
    xy = blocks[:, :2, :2]
    xy_full = np.concatenate([xy, xy[::-1]], axis=0)
    q_xy = q[:, :2]
    q_full = np.concatenate([q_xy, q_xy[::-1]], axis=0)
    energy = np.concatenate([pots, pots[::-1]])
    _saddle, _left, _right, x0 = well_geometry()
    spring = 8.0 * WELL_V0 / (x0 * x0)
    masses = np.array([AMU * PROTON_U, AMU * PROTON_U])
    beta = 1.0 / (unit_to_internal("temperature", "kelvin", 1.0) * temperature)
    omega = math.sqrt(spring / masses[0])
    h_ts = np.array([[-spring, 0.0], [0.0, spring]])
    # The saddle of V0 (x^2/x0^2 - 1)^2 sits at energy V0.
    scored = kappa_beads(q_full, energy, xy_full, masses, beta, np.zeros(2), WELL_V0, h_ts, False)
    scored["log_kappa"] = float(scored["log_kappa"] + log_two_sinh(0.5 * beta * omega))
    return {
        "beads": int(q_full.shape[0]),
        "ln_kappa": float(scored["log_kappa"]),
        "negatives": int(scored["n_negative"]),
    }


class ProtonDriver:
    def __init__(self):
        self.calls = 0

    def compute_structure(self, cell, pos):
        self.calls += pos.shape[0]
        _saddle, _left, _right, x0 = well_geometry()
        alpha = 1.0 / x0
        spring = 8.0 * WELL_V0 / (x0 * x0)
        energy = 0.0
        force = np.zeros_like(pos)
        for atom in range(pos.shape[0]):
            x, y, z = (float(pos[atom, k]) for k in (0, 1, 2))
            u = x / x0
            u2 = u * u
            energy_x = WELL_V0 * (u2 - 1.0) * (u2 - 1.0)
            grad_x = 4.0 * WELL_V0 * u * (u2 - 1.0) / x0
            transverse = y - alpha * x * x
            dp_dx = -2.0 * alpha * x
            energy += energy_x + 0.5 * spring * transverse * transverse + 0.5 * spring * z * z
            force[atom, 0] = -(grad_x + spring * transverse * dp_dx)
            force[atom, 1] = -(spring * transverse)
            force[atom, 2] = -(spring * z)
        vir = np.zeros_like(cell)
        return energy, force, vir, ""


def proton_seed(path, nbeads, temperature):
    from ipi.utils.units import unit_to_internal

    _saddle, _left, _right, x0 = well_geometry()
    alpha = 1.0 / x0
    spring = 8.0 * WELL_V0 / (x0 * x0)
    mass = AMU * PROTON_U
    omega = math.sqrt(spring / mass)
    beta = 1.0 / (unit_to_internal("temperature", "kelvin", 1.0) * temperature)
    bohr_to_angstrom = 1.0 / ANGSTROM_TO_BOHR
    lines = []
    for i in range(nbeads):
        fraction = (i + 0.5) / nbeads - 0.5
        x = x0 * math.tanh(0.5 * omega * beta * fraction)
        y = alpha * x * x
        lines.append("1")
        lines.append("positions{angstrom}")
        lines.append(
            f"H  {x * bohr_to_angstrom:.12e}  {y * bohr_to_angstrom:.12e}  0.000000000000e+00"
        )
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def proton_input(xml, nbeads, temperature, address):
    text = continued_input(xml, nbeads, int(temperature), address)
    masses = f"<masses mode='manual' units='dalton'> [ {PROTON_U:.8f} ] </masses>\n"
    needle = "<file mode='xyz' >  init.xyz </file>"
    if needle not in text:
        raise RuntimeError("the Vanilla input has no geometry file")
    return text.replace(needle, needle + "\n" + masses, 1)


def serve(address, prefix, driver):
    root = ipi_root()
    path = root / "drivers" / "py" / "driver.py"
    spec = importlib.util.spec_from_file_location("ipi_py_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.run_driver(unix=True, address=address, driver=driver, sockets_prefix=prefix)


def proton_rung(work, temperature, nbeads, geometry, timeout_s):
    root = ipi_root()
    xml = _example_text(root)
    dest = Path(work)
    address = f"p{nbeads}"
    prepare_run(dest, proton_input(xml, nbeads, temperature, address), geometry)
    client = ProtonDriver()
    prefix = str(dest / "ipc") + os.sep
    ran = optimize_with_client(dest, address, prefix, client, timeout_s)
    return ran, client.calls


def optimize_with_client(dest, address, prefix, client, timeout_s):
    """Server plus the in-process proton client. ``optimize`` shells out to driver.x."""
    import time

    root = ipi_root()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    (dest / "ipc").mkdir(parents=True, exist_ok=True)
    log_handle = open(dest / "ipi.out", "w", encoding="utf-8")
    started = time.perf_counter()
    server = subprocess.Popen(
        ["python3", str(root / "bin" / "i-pi"), "-S", prefix, "input.xml"],
        cwd=dest,
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
    )
    socket_path = Path(prefix + address)
    deadline = time.perf_counter() + 60
    while server.poll() is None and not socket_path.exists():
        if time.perf_counter() > deadline:
            server.kill()
            raise RuntimeError("i-PI did not open its socket")
        time.sleep(0.05)
    client_thread = threading.Thread(target=serve, args=(address, prefix, client))
    client_thread.start()
    code = server.wait(timeout=timeout_s)
    client_thread.join()
    wall = time.perf_counter() - started
    log_handle.close()
    text = (dest / "ipi.out").read_text(encoding="utf-8", errors="replace")
    if code != 0 or "Geometry optimization converged" not in text:
        tail = "\n".join(text.splitlines()[-8:])
        raise RuntimeError(f"proton i-PI did not converge\n{tail}")
    return {"wall_s": wall, "log": text, "forces": force_count(text, nbeads_of(dest), 3)}


def nbeads_of(dest):
    from ipi_documented import bead_count

    return bead_count(dest)


def match_cbe(work, temperature, bar, budget, timeout_s):
    saddle = saddle_reference(work / "saddle")
    half = 32
    first = cbe_at_temperature(work / "climb", temperature, half, saddle, timeout_s, budget)
    if first.get("capped"):
        return {
            "code": "i-pi",
            "status": "force-budget",
            "matched": False,
            "beads": None,
            "ln_kappa": None,
            "change": None,
            "bar": bar,
            "forces": first["forces"],
            "hvps": None,
            "wall_s": first["wall_s"],
            "ladder": [],
        }
    rows = [first]
    spent = first["forces"]
    geometry = first["geometry"]
    previous = first["ln_kappa"]
    matched = False
    while spent <= budget:
        change = None if len(rows) == 1 else rows[-1].get("ln_change")
        if change is not None and change <= bar:
            matched = True
            break
        half *= 2
        if spent > budget:
            break
        nxt = double_rung(work / "climb", temperature, half, geometry, saddle, timeout_s, budget - spent)
        if nxt.get("capped"):
            spent += nxt["forces"]
            break
        spent += nxt["forces"]
        nxt["ln_change"] = abs(nxt["ln_kappa"] - previous)
        rows.append(nxt)
        previous = nxt["ln_kappa"]
        geometry = nxt["geometry"]
        if nxt["ln_change"] <= bar:
            matched = True
            break
        if spent > budget:
            break
    last = rows[-1]
    return {
        "code": "i-pi",
        "status": "matched" if matched else "force-budget",
        "matched": matched,
        "beads": last["beads"],
        "ln_kappa": last["ln_kappa"],
        "change": last.get("ln_change"),
        "bar": bar,
        "forces": spent,
        "hvps": None,
        "wall_s": sum(row["wall_s"] for row in rows),
        "ladder": [
            {"beads": row["beads"], "ln_kappa": row["ln_kappa"], "forces": row["forces"], "wall_s": row["wall_s"]}
            for row in rows
        ],
    }


def match_proton(work, temperature, bar, budget, timeout_s):
    root_xml = _example_text(ipi_root())
    half = 32
    seed = Path(work) / "seed.xyz"
    proton_seed(seed, half, temperature)
    ran, calls = proton_rung(Path(work) / f"n{half}", temperature, half, seed, timeout_s)
    scored = score_proton(Path(work) / f"n{half}" / "RESTART", temperature)
    rows = [{**scored, "forces": calls, "wall_s": ran["wall_s"], "ln_change": None}]
    spent = calls
    previous = scored["ln_kappa"]
    geometry = latest_geometry(Path(work) / f"n{half}")
    matched = False
    while spent <= budget:
        if rows[-1]["ln_change"] is not None and rows[-1]["ln_change"] <= bar:
            matched = True
            break
        half *= 2
        from ipi_documented import interpolate

        produced = interpolate(geometry, Path(work) / f"seed-n{half}", half)
        ran, calls = proton_rung(Path(work) / f"n{half}", temperature, half, produced, timeout_s)
        scored = score_proton(Path(work) / f"n{half}" / "RESTART", temperature)
        change = abs(scored["ln_kappa"] - previous)
        spent += calls
        rows.append({**scored, "forces": calls, "wall_s": ran["wall_s"], "ln_change": change})
        previous = scored["ln_kappa"]
        geometry = latest_geometry(Path(work) / f"n{half}")
        if change <= bar or spent > budget:
            matched = change <= bar
            break
    last = rows[-1]
    return {
        "code": "i-pi",
        "status": "matched" if matched else "force-budget",
        "matched": matched,
        "beads": last["beads"],
        "ln_kappa": last["ln_kappa"],
        "change": last["ln_change"],
        "bar": bar,
        "forces": spent,
        "hvps": None,
        "wall_s": sum(row["wall_s"] for row in rows),
        "ladder": rows,
    }


def dlfind_column():
    """DL-FIND is a column only when the importable package is present.

    libdlfind 0.0.3 does not link: scikit-build's compiler probe stops at
    ``ld: cannot find -lstdc++`` and never produces the Fortran library.
    A CMake build of the current sources does link ``libdlfind.so`` against
    libblas and liblapack. That library's instanton entry (iopt 12) only
    post-processes a finished path, and the path optimizer finite-differences
    an image Hessian. This column does not invent that Hessian.
    """
    try:
        import libdlfind  # noqa: F401
    except ImportError as exc:
        return {
            "code": "dl-find",
            "status": "not-linked",
            "matched": False,
            "ln_kappa": None,
            "reason": (
                "libdlfind 0.0.3 does not link "
                "(ld: cannot find -lstdc++ during the scikit-build probe). "
                f"Import failed: {exc}"
            ),
        }
    return {
        "code": "dl-find",
        "status": "built",
        "matched": False,
        "ln_kappa": None,
        "reason": (
            "libdlfind imports. Its instanton rate mode does not optimize the "
            "path, and the path optimizer finite-differences an image Hessian, "
            "which this comparison does not supply."
        ),
    }


def one_sample(work, temperature, surface, timeout_s):
    work = Path(work)
    if surface == "cbe":
        saddle, minima, pes = cbe_inputs(work)
    elif surface == "proton":
        saddle, minima, pes = proton_inputs(work)
    else:
        raise RuntimeError(f"unknown surface {surface}")
    ours = host_row(surface, temperature, saddle, minima, pes)
    budget = FORCE_BUDGET_MULTIPLE * int(ours["forces"])
    if surface == "cbe":
        competitor = match_cbe(work / f"cbe-{int(temperature)}", temperature, ours["bar"], budget, timeout_s)
    else:
        competitor = match_proton(work / f"proton-{int(temperature)}", temperature, ours["bar"], budget, timeout_s)
    if competitor.get("ln_kappa") is None:
        raise RuntimeError("the competitor did not return ln kappa")
    gap = abs(competitor["ln_kappa"] - ours["ln_kappa"])
    competitor["gap"] = gap
    return {"ours": ours, "i-pi": competitor, "dl-find": dlfind_column()}


def summarise(samples, key):
    values = [sample[key] for sample in samples]
    if len(values) >= 6:
        return type7_summary(values)
    return {"n": len(values), "samples": values, "interval": "fewer than six repeats"}


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--timeout", type=int, required=True)
    parser.add_argument("--temperatures", type=float, nargs="+", required=True)
    parser.add_argument("--surfaces", nargs="+", required=True)
    args = parser.parse_args()
    if args.samples < 1:
        raise SystemExit("the head-to-head needs at least one sample")
    out = Path(args.output)
    work = out.parent / "work"
    report = {"temperatures": args.temperatures, "surfaces": {}}
    for surface in args.surfaces:
        report["surfaces"][surface] = {}
        for temperature in args.temperatures:
            samples = []
            slot = {"samples": samples}
            report["surfaces"][surface][str(int(temperature))] = slot
            for index in range(args.samples):
                print(f"{surface} {temperature} K sample {index + 1}", flush=True)
                samples.append(one_sample(work / surface / f"t{int(temperature)}" / f"s{index}", temperature, surface, args.timeout))
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(report, default=_json) + "\n", encoding="utf-8")
            slot.update({
                "samples": samples,
                "host_wall_s": summarise([sample["ours"] for sample in samples], "wall_s"),
                "host_ln_kappa": summarise([sample["ours"] for sample in samples], "ln_kappa"),
                "ipi_wall_s": summarise([sample["i-pi"] for sample in samples], "wall_s"),
                "ipi_ln_kappa": summarise([sample["i-pi"] for sample in samples], "ln_kappa"),
            })
            out.write_text(json.dumps(report, default=_json) + "\n", encoding="utf-8")
    print(out, flush=True)


def _json(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot write {type(value)}")


if __name__ == "__main__":
    main()
