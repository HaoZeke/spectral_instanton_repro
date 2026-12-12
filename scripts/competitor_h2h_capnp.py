#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy>=2.1,<2.3", "scipy>=1.14,<1.16", "numba>=0.61", "pycapnp==2.2.3"]
# ///
"""Canonical single-core comparison across:
  1. Spectral instanton (Rust si-same-host / si-quantum-eckart + Python cosine Galerkin)
  2. i-PI 3.3.1 (documented Vanilla & converged bead ladder: Eckart, Double Well, H+CH4 CBE)
  3. DL-FIND (libdlfind 4167998d: Eckart, H+CH4 CBE 32 & 64 beads)
  4. LI-instanton (si-lineb-2018 / rginstanton: H+CH4 CBE 300K/150K, 2D coupled well 150K)

Writes packed Cap'n Proto (SpectralBench.capnp::CompetitorBenchmarkReport) and
readcon-compatible CON v4 orbit trajectories (no JSON output).
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import capnp
import numpy as np

REPO = Path(__file__).resolve().parents[1]
SI_SRC = REPO / "scripts" / "si" / "src"
sys.path.insert(0, str(SI_SRC))

SCHEMA_DIR = REPO / "workflow" / "schema"
BENCH_SCHEMA = capnp.load(str(SCHEMA_DIR / "SpectralBench.capnp"), imports=[str(SCHEMA_DIR)])

BOHR_TO_ANG = 0.529177210903
AMU_IN_ME = 1822.8885
KB_IPI = 3.1668152e-6
# si_h2h_host forms beta with the crate default (CODATA 2018); the references use KB_IPI.
KB_CODATA_2018 = 3.1668115634556e-6


def write_packed_atomic(path: Path, msg) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    with part.open("wb") as fh:
        msg.write_packed(fh)
    part.replace(path)


def write_con_orbit(path: Path, symbols: list[str], masses_amu: list[float], frames_bohr: np.ndarray, box_a=(20.0, 20.0, 20.0)) -> str:
    """Write a multi-frame CON v4 file (Angstrom) and return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Group atoms by element symbol in order of first appearance (CON spec requirement)
    order_syms: list[str] = []
    groups: dict[str, list[int]] = {}
    for idx, sym in enumerate(symbols):
        if sym not in groups:
            order_syms.append(sym)
            groups[sym] = []
        groups[sym].append(idx)

    chunks: list[str] = []
    con_v4_meta = (
        '{"con_spec_minor":0,"con_spec_patch":4,"con_spec_version":4,'
        '"units":{"energy":"eV","length":"angstrom","mass":"amu"}}'
    )
    for f_idx, frame in enumerate(frames_bohr):
        coords_a = np.asarray(frame, dtype=np.float64).reshape(-1, 3) * BOHR_TO_ANG
        lines = [
            f"spectral-instanton orbit frame {f_idx}",
            con_v4_meta,
            f"{box_a[0]:.12e} {box_a[1]:.12e} {box_a[2]:.12e}",
            "9.000000000000e+01 9.000000000000e+01 9.000000000000e+01",
            "0 0",
            "0 0 0",
            str(len(order_syms)),
            " ".join(str(len(groups[s])) for s in order_syms),
            " ".join(f"{masses_amu[groups[s][0]]:.12e}" for s in order_syms),
        ]
        for comp_idx, sym in enumerate(order_syms, start=1):
            lines.append(sym)
            lines.append(f"Coordinates of Component {comp_idx}")
            for atom_i in groups[sym]:
                x, y, z = coords_a[atom_i]
                lines.append(f"{x:.15e} {y:.15e} {z:.15e} 0 {atom_i}")
        chunks.append("\n".join(lines) + "\n")
    raw = "".join(chunks).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def type7_stats(vals: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return math.nan, math.nan, math.nan
    return (
        float(np.median(arr)),
        float(np.percentile(arr, 25, method="linear")),
        float(np.percentile(arr, 75, method="linear")),
    )


def build_provenance(prov):
    prov.hostname = socket.gethostname()
    try:
        sha = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            text=True, capture_output=True, check=False,
        ).stdout.strip()
    except OSError:
        sha = ""
    prov.gitSha = sha or os.environ.get("SI_COMMIT", "unknown")
    prov.slurmJobId = os.environ.get("SLURM_JOB_ID", "")
    prov.slurmPartition = os.environ.get("SLURM_JOB_PARTITION", "")
    prov.slurmNodelist = os.environ.get("SLURM_JOB_NODELIST", "")
    prov.slurmNodes = int(os.environ.get("SLURM_JOB_NUM_NODES", "0") or 0)
    prov.slurmNtasks = int(os.environ.get("SLURM_NTASKS", "0") or 0)
    prov.slurmCpusPerTask = int(os.environ.get("SLURM_CPUS_PER_TASK", "0") or 0)
    prov.slurmGpusPerNode = int(os.environ.get("SLURM_GPUS_ON_NODE", "0") or 0)
    prov.mpiBackend = "serial"
    prov.mpiWorldSize = 1
    prov.ompMaxThreads = 1
    prov.stackhandsModules = os.environ.get("LOADEDMODULES", "")
    prov.timestampUtc = str(int(time.time()))


def _parse_qts_coords(path: Path, half_images: int, n_dof: int) -> np.ndarray | None:
    """Parse DL-FIND qts_coords.txt written by write_qts_coords in dlf_qts.f90:
       Line 1: header text
       Tokens before 'Delta Tau': nat, nimage, varperimage, temp, S_0, S_pot, S_ins, ene(nimage), xcoords(3*nat, nimage)
    """
    if not path.is_file():
        return None
    text = path.read_text(errors="replace")
    before = text.split("Delta Tau", 1)[0]
    lines = before.splitlines()
    if len(lines) < 2:
        return None
    nums: list[float] = []
    for line in lines[1:]:
        for tok in line.split():
            try:
                nums.append(float(tok))
            except ValueError:
                pass
    need = half_images * n_dof
    # Header has 3 ints + 4 scalars + half_images energies = 7 + half_images entries before xcoords
    if len(nums) >= 7 + half_images + need:
        arr = np.asarray(nums[-need:], dtype=np.float64)
        return arr.reshape(half_images, n_dof)
    return None


def _dlfind_worker_cbe(temperature: float, half_images: int, saddle_bohr_list: list[float], work_str: str, q_out) -> None:
    from libdlfind import dl_find
    from libdlfind.callback import dlf_get_gradient_wrapper, dlf_get_hessian_wrapper, make_dlf_get_params
    import pes_cbe

    work = Path(work_str)
    work.mkdir(parents=True, exist_ok=True)
    saddle_bohr = np.asarray(saddle_bohr_list, dtype=np.float64)
    masses_amu = np.array([1.00794, 12.0107, 1.00794, 1.00794, 1.00794, 1.00794], dtype=np.float64)
    atmnrs = np.array([1, 6, 1, 1, 1, 1], dtype=np.int32)
    flags = np.zeros(6, dtype=np.int32)
    spec = np.concatenate((flags, atmnrs, flags))
    coords = saddle_bohr.reshape(6, 3).copy()
    coords2 = np.concatenate((coords.ravel(), masses_amu))

    counts = {"grad": 0, "hess": 0}
    last_images: dict[int, np.ndarray] = {}

    @dlf_get_gradient_wrapper
    def gradient(c_arr, image, iteration):
        counts["grad"] += 1
        flat = np.asarray(c_arr, dtype=np.float64).reshape(1, 18)
        last_images[int(image)] = flat[0].copy()
        e, g = pes_cbe._eval(flat, 1)
        return float(e[0]), np.asarray(g[0], dtype=np.float64).reshape(-1)

    @dlf_get_hessian_wrapper
    def hessian(c_arr):
        counts["hess"] += 1
        x = np.asarray(c_arr, dtype=np.float64).reshape(18)
        h = pes_cbe.hessians(x[None, :], step=pes_cbe.HESS_STEP, force="analytic")[0]
        return 0.5 * (h + h.T)

    os.chdir(work)
    # Step 1: Saddle thermal analysis (iopt=11) writes qts_hessian_ts.txt
    t0 = time.perf_counter()
    dl_find(
        nvarin=18,
        nvarin2=len(masses_amu),
        nspec=len(spec),
        dlf_get_params=make_dlf_get_params(
            coords=coords, coords2=masses_amu, spec=spec,
            nz=6, nmass=6, tatoms=1, nzero=6,
            iopt=11, icoord=0, inithessian=0, printl=2,
        ),
        dlf_get_gradient=gradient,
        dlf_get_hessian=hessian,
    )
    if (work / "qts_hessian_ts.txt").is_file():
        (work / "qts_hessian.txt").write_bytes((work / "qts_hessian_ts.txt").read_bytes())
    # Step 2: Instanton orbit optimization (icoord=190, iopt=20)
    counts["grad"] = 0
    counts["hess"] = 0
    last_images.clear()
    dl_find(
        nvarin=18,
        nvarin2=coords2.size,
        nspec=len(spec),
        dlf_get_params=make_dlf_get_params(
            coords=coords, coords2=coords2, spec=spec, nframe=1,
            nz=6, nmass=6, tatoms=1, nzero=6, nimage=half_images,
            icoord=190, iopt=20, distort=0.4,
            temperature=temperature, tolerance=1e-7, maxcycle=400, printl=2,
        ),
        dlf_get_gradient=gradient,
        dlf_get_hessian=hessian,
    )
    wall = time.perf_counter() - t0
    half_ring = _parse_qts_coords(work / "qts_coords.txt", half_images, 18)
    if half_ring is None and len(last_images) >= half_images:
        keys = sorted(last_images.keys())[:half_images]
        half_ring = np.asarray([last_images[k] for k in keys], dtype=np.float64)
    q_out.put({
        "wall": wall,
        "grad": counts["grad"],
        "hess": counts["hess"],
        "half_ring": half_ring.tolist() if half_ring is not None else None,
    })


def run_dlfind_cbe(temperature: float, half_images: int, saddle_bohr: np.ndarray, work: Path, orbit_dir: Path | None) -> tuple[dict, dict | None]:
    """Run libdlfind instanton orbit optimization on H+CH4 (CBE) in an isolated subprocess."""
    import multiprocessing as mp
    import pes_cbe
    from bead import kappa_beads

    masses_amu = np.array([1.00794, 12.0107, 1.00794, 1.00794, 1.00794, 1.00794], dtype=np.float64)
    ctx = mp.get_context("fork")
    q_out = ctx.Queue()
    proc = ctx.Process(
        target=_dlfind_worker_cbe,
        args=(temperature, half_images, saddle_bohr.tolist(), str(work), q_out),
    )
    t0 = time.perf_counter()
    proc.start()
    proc.join(timeout=300)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
    wall = time.perf_counter() - t0
    payload = q_out.get_nowait() if not q_out.empty() else None

    converged = proc.exitcode == 0 and payload is not None and payload["half_ring"] is not None
    status = "ok" if converged else f"exit-{proc.exitcode}"
    notes = "" if converged else f"dlfind subprocess exit={proc.exitcode}"
    grad_calls = int(payload["grad"]) if payload else 0
    hess_calls = int(payload["hess"]) if payload else 0
    if payload:
        wall = float(payload["wall"])

    ln_kappa = math.nan
    rel_err = math.nan
    orbit_ref = None
    if converged:
        try:
            half_ring = np.asarray(payload["half_ring"], dtype=np.float64)
            full_ring = np.concatenate([half_ring, np.flipud(half_ring)], axis=0)
            beta = 1.0 / (KB_IPI * temperature)
            e_ts = float(pes_cbe.energies(saddle_bohr[None, :])[0])
            h_ts = pes_cbe.hessians(saddle_bohr[None, :], step=pes_cbe.HESS_STEP, force="analytic")[0]
            e_beads = pes_cbe.energies(full_ring)
            h_beads = pes_cbe.hessians(full_ring, step=pes_cbe.HESS_STEP, force="analytic")
            scored = kappa_beads(full_ring, e_beads, h_beads, pes_cbe.MASSES, beta, saddle_bohr, e_ts, h_ts, True)
            ln_kappa = float(scored["log_kappa"])
            if orbit_dir is not None:
                con_path = orbit_dir / f"dlfind_cbe_{int(temperature)}K_n{2 * half_images}.con"
                sha = write_con_orbit(con_path, ["H", "C", "H", "H", "H", "H"], masses_amu.tolist(), full_ring)
                orbit_ref = {
                    "system": f"H + CH4 CBE (DL-FIND {2 * half_images} beads)",
                    "temperatureK": temperature,
                    "nFrames": int(full_ring.shape[0]),
                    "nAtoms": 6,
                    "conSpecVersion": 4,
                    "conPath": str(con_path),
                    "conSha256": sha,
                    "readconDbPath": "",
                }
        except Exception as exc:  # noqa: BLE001
            converged = False
            status = "score-error"
            notes = f"{type(exc).__name__}: {exc}"

    return (
        {
            "system": f"H + CH4, {int(temperature)} K",
            "code": "dl-find",
            "variant": f"libdlfind-{2 * half_images}b",
            "temperatureK": float(temperature),
            "beadsOrModes": int(2 * half_images),
            "status": status,
            "converged": bool(converged and math.isfinite(ln_kappa)),
            "log10RatePerS": math.nan,
            "lnKappa": ln_kappa,
            "relError": rel_err,
            "wallSeconds": wall,
            "wallIqrLo": wall,
            "wallIqrHi": wall,
            "samples": 1,
            "energyCalls": grad_calls,
            "gradientCalls": grad_calls,
            "hessianCalls": hess_calls,
            "hvpCalls": 0,
            "maxResidualEvPerAng": math.nan,
            "sourceSha256": "dl-find",
            "notes": notes,
        },
        orbit_ref,
    )


def _dlfind_worker_eckart(ratio: int, half_images: int, work_str: str, q_out) -> None:
    from libdlfind import dl_find
    from libdlfind.callback import dlf_get_gradient_wrapper, dlf_get_hessian_wrapper, make_dlf_get_params
    from run_eckart import ALPHA_H, V0 as ECK_V0, WIDTH, mass_of, pes_factory

    work = Path(work_str)
    work.mkdir(parents=True, exist_ok=True)
    mass_au = float(mass_of(ALPHA_H))
    mass_amu = mass_au / AMU_IN_ME
    beta = ratio * ALPHA_H / ECK_V0
    temperature = 1.0 / (KB_IPI * beta)
    pes = pes_factory(ECK_V0, WIDTH)

    spec = np.array([0, 1, 0], dtype=np.int32)
    coords = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    masses_arr = np.array([mass_amu], dtype=np.float64)
    coords2 = np.array([0.0, 0.0, 0.0, mass_amu], dtype=np.float64)
    counts = {"grad": 0, "hess": 0}
    last_images: dict[int, np.ndarray] = {}

    @dlf_get_gradient_wrapper
    def gradient(c_arr, image, iteration):
        counts["grad"] += 1
        xyz = np.asarray(c_arr, dtype=np.float64).reshape(3)
        last_images[int(image)] = xyz.copy()
        ev_e, ev_g, _ = pes(np.array([[xyz[0]]]), 1)
        e = float(ev_e[0]) + 10.0 * (xyz[1] ** 2 + xyz[2] ** 2)
        g = np.array([float(ev_g[0, 0]), 20.0 * xyz[1], 20.0 * xyz[2]], dtype=np.float64)
        return e, g

    @dlf_get_hessian_wrapper
    def hessian(c_arr):
        counts["hess"] += 1
        xyz = np.asarray(c_arr, dtype=np.float64).reshape(3)
        _, _, ev_h = pes(np.array([[xyz[0]]]), 2)
        return np.diag([float(ev_h[0, 0, 0]), 20.0, 20.0])

    os.chdir(work)
    t0 = time.perf_counter()
    dl_find(
        nvarin=3, nvarin2=1, nspec=3,
        dlf_get_params=make_dlf_get_params(
            coords=coords, coords2=masses_arr, spec=spec,
            nz=1, nmass=1, tatoms=1, nzero=0,
            iopt=11, icoord=0, inithessian=0, printl=2,
        ),
        dlf_get_gradient=gradient, dlf_get_hessian=hessian,
    )
    if (work / "qts_hessian_ts.txt").is_file():
        (work / "qts_hessian.txt").write_bytes((work / "qts_hessian_ts.txt").read_bytes())
    counts["grad"] = 0
    counts["hess"] = 0
    last_images.clear()
    dl_find(
        nvarin=3, nvarin2=4, nspec=3,
        dlf_get_params=make_dlf_get_params(
            coords=coords, coords2=coords2, spec=spec, nframe=1,
            nz=1, nmass=1, tatoms=1, nzero=0, nimage=half_images,
            icoord=190, iopt=20, distort=0.4,
            temperature=temperature, tolerance=1e-7, maxcycle=400, printl=2,
        ),
        dlf_get_gradient=gradient, dlf_get_hessian=hessian,
    )
    wall = time.perf_counter() - t0
    half_ring = _parse_qts_coords(work / "qts_coords.txt", half_images, 3)
    if half_ring is None and len(last_images) >= half_images:
        keys = sorted(last_images.keys())[:half_images]
        half_ring = np.asarray([last_images[k] for k in keys], dtype=np.float64)
    q_out.put({
        "wall": wall,
        "grad": counts["grad"],
        "hess": counts["hess"],
        "half_x": [[float(r[0])] for r in half_ring] if half_ring is not None else None,
    })


def run_dlfind_eckart(ratio: int, half_images: int, work: Path) -> dict:
    """Run libdlfind on the canonical 1D Eckart barrier in an isolated subprocess."""
    import multiprocessing as mp
    from run_eckart import ALPHA_H, V0 as ECK_V0, WIDTH, mass_of, pes_factory, analytic_kappa
    from bead import kappa_beads

    mass_au = float(mass_of(ALPHA_H))
    beta = ratio * ALPHA_H / ECK_V0
    temperature = 1.0 / (KB_IPI * beta)
    pes = pes_factory(ECK_V0, WIDTH)
    exact_ln = math.log(float(analytic_kappa(ALPHA_H, ratio)["kappa"]))

    ctx = mp.get_context("fork")
    q_out = ctx.Queue()
    proc = ctx.Process(target=_dlfind_worker_eckart, args=(ratio, half_images, str(work), q_out))
    t0 = time.perf_counter()
    proc.start()
    proc.join(timeout=180)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
    wall = time.perf_counter() - t0
    payload = q_out.get_nowait() if not q_out.empty() else None

    converged = proc.exitcode == 0 and payload is not None and payload["half_x"] is not None
    grad_calls = int(payload["grad"]) if payload else 0
    hess_calls = int(payload["hess"]) if payload else 0
    if payload:
        wall = float(payload["wall"])

    ln_kappa = math.nan
    rel_err = math.nan
    if converged:
        half_x = np.asarray(payload["half_x"], dtype=np.float64)
        full_x = np.concatenate([half_x, np.flipud(half_x)], axis=0)
        ev_be, _, ev_bh = pes(full_x, 2)
        ev_tse, _, ev_tsh = pes(np.array([[0.0]]), 2)
        scored = kappa_beads(
            full_x, ev_be, ev_bh, np.array([mass_au]), beta,
            np.array([0.0]), float(ev_tse[0]), ev_tsh[0], False,
        )
        ln_kappa = float(scored["log_kappa"])
        rel_err = math.expm1(ln_kappa - exact_ln)

    return {
        "system": f"Eckart, beta/beta_c={ratio}",
        "code": "dl-find",
        "variant": f"libdlfind-{2 * half_images}b",
        "temperatureK": float(temperature),
        "beadsOrModes": int(2 * half_images),
        "status": "ok" if (converged and math.isfinite(ln_kappa)) else f"exit-{proc.exitcode}",
        "converged": bool(converged and math.isfinite(ln_kappa)),
        "log10RatePerS": math.nan,
        "lnKappa": ln_kappa,
        "relError": rel_err,
        "wallSeconds": wall,
        "wallIqrLo": wall,
        "wallIqrHi": wall,
        "samples": 1,
        "energyCalls": grad_calls,
        "gradientCalls": grad_calls,
        "hessianCalls": hess_calls,
        "hvpCalls": 0,
        "maxResidualEvPerAng": math.nan,
        "sourceSha256": "dl-find",
        "notes": "" if converged else f"dlfind subprocess exit={proc.exitcode}",
    }


def run_lineb_rust(lineb_bin: Path, cbe_lib: Path, saddle_f64: Path, surface: str, temperature: float, ref_ln: float) -> dict:
    """Run Rust si-lineb-2018 (rgsaddle/rginstanton fixed-energy LI-NEB)."""
    cmd = [str(lineb_bin), surface, "--budget", "200000"]
    if surface == "cbe":
        cmd.extend(["--cbe", str(cbe_lib), "--saddle", str(saddle_f64)])
    cmd.extend(["--target", f"{temperature}:{ref_ln:.8f}:1e-3"])
    env = os.environ.copy()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, text=True, capture_output=True, env=env, check=False, timeout=900)
    wall = time.perf_counter() - t0
    ln_k = math.nan
    rel_err = math.nan
    forces = 0
    hess = 0
    converged = False
    notes = ""
    import json as _json
    if proc.returncode == 0:
        json_lines = [l for l in proc.stdout.splitlines() if l.strip().startswith("{")]
        if json_lines:
            obj = _json.loads(json_lines[-1])
            if obj.get("ln_kappa") is not None:
                ln_k = float(obj["ln_kappa"])
                converged = True
            forces = int(obj.get("force_calls", 0) or 0)
            if obj.get("wall_seconds") is not None:
                wall = float(obj["wall_seconds"])
            notes = str(obj.get("outcome") or obj.get("error") or "")
        if math.isfinite(ln_k):
            rel_err = math.expm1(ln_k - ref_ln)
    else:
        tail = (proc.stderr or proc.stdout).strip().splitlines()
        notes = tail[-1] if tail else f"exit {proc.returncode}"

    return {
        "system": f"H + CH4, {int(temperature)} K" if surface == "cbe" else f"Coupled well, {int(temperature)} K",
        "code": "li-instanton",
        "variant": "rginstanton/si-lineb-2018",
        "temperatureK": float(temperature),
        "beadsOrModes": 10,
        "status": "ok" if converged else "failed",
        "converged": converged,
        "log10RatePerS": math.nan,
        "lnKappa": ln_k,
        "relError": rel_err,
        "wallSeconds": wall,
        "wallIqrLo": wall,
        "wallIqrHi": wall,
        "samples": 1,
        "energyCalls": forces,
        "gradientCalls": forces,
        "hessianCalls": hess,
        "hvpCalls": 0,
        "maxResidualEvPerAng": math.nan,
        "sourceSha256": hashlib.sha256(lineb_bin.read_bytes()).hexdigest()[:16],
        "notes": notes,
    }


def write_report(out_capnp: Path, entries: list[dict], orbits: list[dict]) -> None:
    unsigned_fields = {
        "beadsOrModes",
        "samples",
        "energyCalls",
        "gradientCalls",
        "hessianCalls",
        "hvpCalls",
    }
    msg = BENCH_SCHEMA.CompetitorBenchmarkReport.new_message()
    msg.schemaVersion = 1
    build_provenance(msg.provenance)
    e_list = msg.init("entries", len(entries))
    for i, e in enumerate(entries):
        for k, v in e.items():
            if k in unsigned_fields:
                v = max(0, int(v or 0))
            setattr(e_list[i], k, v)
    o_list = msg.init("orbits", len(orbits))
    for i, o in enumerate(orbits):
        for k, v in o.items():
            setattr(o_list[i], k, v)
    write_packed_atomic(out_capnp, msg)
    print(
        f"Wrote packed Cap'n Proto report ({len(entries)} entries, {len(orbits)} CON orbits) -> {out_capnp}",
        flush=True,
    )


def merge_reports(inputs: list[Path], out_capnp: Path) -> None:
    msg = BENCH_SCHEMA.CompetitorBenchmarkReport.new_message()
    msg.schemaVersion = 1
    all_entries = []
    all_orbits = []
    first_prov = None
    for p in inputs:
        with p.open("rb") as fh:
            rep = BENCH_SCHEMA.CompetitorBenchmarkReport.read_packed(fh)
        if first_prov is None:
            first_prov = rep.provenance.as_builder()
        for e in rep.entries:
            all_entries.append(e.as_builder())
        for o in rep.orbits:
            all_orbits.append(o.as_builder())
    if first_prov is not None:
        msg.provenance = first_prov
    else:
        build_provenance(msg.provenance)
    e_list = msg.init("entries", len(all_entries))
    for i, eb in enumerate(all_entries):
        e_list[i] = eb
    o_list = msg.init("orbits", len(all_orbits))
    for i, ob in enumerate(all_orbits):
        o_list[i] = ob
    write_packed_atomic(out_capnp, msg)
    print(
        f"Merged {len(inputs)} reports ({len(all_entries)} entries, {len(all_orbits)} CON orbits) -> {out_capnp}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-capnp", type=Path, required=True)
    parser.add_argument("--out-orbit-dir", type=Path)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--phase", choices=["all", "fast", "ipi-ms-300", "ipi-ms-150"], default="all")
    parser.add_argument("--merge", nargs="+", type=Path, default=None)
    parser.add_argument("--h2h-host-bin", type=Path)
    parser.add_argument("--lineb-bin", type=Path)
    parser.add_argument("--cbe-lib", type=Path)
    parser.add_argument("--saddle-f64", type=Path)
    args = parser.parse_args()

    if args.merge:
        merge_reports(args.merge, args.out_capnp)
        return

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"

    import json as _json
    import retime_matched as rm
    import run_ipi_1d as ipi1d
    import references as refs

    # Ensure scripts/si/src/libcbe.so points to our freshly built CBE library
    target_cbe = SI_SRC / "libcbe.so"
    if not target_cbe.exists() and args.cbe_lib is not None:
        os.symlink(args.cbe_lib.resolve(), target_cbe)

    entries: list[dict] = []
    orbits: list[dict] = []

    cbe_ref = refs.cbe_reference()
    ln_cbe_300 = float(cbe_ref["300"]["log_kappa"])
    ln_cbe_150 = float(cbe_ref["150"]["log_kappa"])

    # 0. Rust native spectral engine (si-h2h-host) on H+CH4 CBE (300K, 150K) & Coupled Well (150K, 100K)
    if args.phase in ("all", "fast"):
      rust_arms = [
        ("cbe", "300", "H + CH4, 300 K", ln_cbe_300),
        ("cbe", "150", "H + CH4, 150 K", ln_cbe_150),
        ("coupled-cold", "150", "Coupled well, 150 K", 1114.397094521986),
        ("coupled-cold", "100", "Coupled well, 100 K", 2150.6218435445658),
      ]
      for route, t_str, sys_name, ref_ln in rust_arms:
        walls: list[float] = []
        last_obj = None
        conv_count = 0
        rust_env = os.environ.copy()
        if rust_env.get("SI_RUST_LD_PATH"):
            rust_env["LD_LIBRARY_PATH"] = rust_env["SI_RUST_LD_PATH"] + (":" + rust_env["LD_LIBRARY_PATH"] if rust_env.get("LD_LIBRARY_PATH") else "")
        for _ in range(args.samples):
            # Pass the temperature that reproduces the reference beta under the crate constant.
            t_arg = repr(float(t_str) * KB_IPI / KB_CODATA_2018) if route == "cbe" else t_str
            cmd = [str(args.h2h_host_bin), route, t_arg]
            if route == "cbe":
                cmd.extend([str(args.cbe_lib), str(args.saddle_f64)])
            proc = subprocess.run(cmd, text=True, capture_output=True, env=rust_env, check=False, timeout=300)
            if proc.returncode == 0:
                lines = [l for l in proc.stdout.splitlines() if l.strip().startswith("{")]
                if lines:
                    obj = _json.loads(lines[-1])
                    last_obj = obj
                    walls.append(float(obj["wall_seconds"]))
                    conv_count += 1
        med, q25, q75 = type7_stats(walls)
        ln_k = float(last_obj["ln_kappa"]) if last_obj else math.nan
        rel_err = math.expm1(ln_k - ref_ln) if (math.isfinite(ln_k) and math.isfinite(ref_ln)) else math.nan
        entries.append({
            "system": sys_name,
            "code": "spectral",
            "variant": f"rust-{route}",
            "temperatureK": float(t_str),
            "beadsOrModes": 0,
            "status": f"{conv_count}/{args.samples}",
            "converged": conv_count == args.samples and math.isfinite(ln_k),
            "log10RatePerS": math.nan,
            "lnKappa": ln_k,
            "relError": rel_err,
            "wallSeconds": med,
            "wallIqrLo": q25,
            "wallIqrHi": q75,
            "samples": int(len(walls)),
            "energyCalls": max(0, int(last_obj.get("forces", 0))) if last_obj else 0,
            "gradientCalls": max(0, int(last_obj.get("forces", 0))) if last_obj else 0,
            "hessianCalls": 0,
            "hvpCalls": max(0, int(last_obj.get("hvps", 0))) if last_obj else 0,
            "maxResidualEvPerAng": math.nan,
            "sourceSha256": hashlib.sha256(args.h2h_host_bin.read_bytes()).hexdigest()[:16],
            "notes": "",
        })
        print(f"[spectral/rust-{route}] {sys_name}: conv={conv_count}/{args.samples} med={med:.4f}s ln_k={ln_k:.6f} rel_err={rel_err:+.3e}", flush=True)

      # 1. DL-FIND (libdlfind 4167998d) on Eckart (ratio 2, 4, 8) and H+CH4 CBE (300 K & 150 K, 32 & 64 beads)
      saddle_bohr = np.fromfile(args.saddle_f64, dtype=np.float64)
      with tempfile.TemporaryDirectory(prefix="si_dlfind_") as tmp:
        tmp_path = Path(tmp)
        for ratio in (2, 4, 8):
            row = run_dlfind_eckart(ratio, 16, tmp_path / f"eck_{ratio}")
            entries.append(row)
            print(f"[dl-find] Eckart r={ratio}: conv={row['converged']} wall={row['wallSeconds']:.4f}s ln_k={row['lnKappa']:.6f} rel_err={row['relError']:+.3e}", flush=True)
        for temp_k, ref_ln in ((300.0, ln_cbe_300), (150.0, ln_cbe_150)):
            for half_im in (16, 32):
                row, oref = run_dlfind_cbe(temp_k, half_im, saddle_bohr, tmp_path / f"cbe_{int(temp_k)}_{half_im}", args.out_orbit_dir)
                if math.isfinite(row["lnKappa"]):
                    row["relError"] = math.expm1(row["lnKappa"] - ref_ln)
                entries.append(row)
                if oref is not None:
                    orbits.append(oref)
                print(f"[dl-find] CBE {int(temp_k)}K ({2*half_im}b): conv={row['converged']} wall={row['wallSeconds']:.4f}s ln_k={row['lnKappa']:.6f} rel_err={row['relError']:+.3e}", flush=True)

      # 2. LI-instanton (rginstanton / si_lineb_2018) on H+CH4 CBE (300 K, 150 K) and 2D Coupled Well (150 K)
      for surf, temp_k, ref_ln in (
        ("cbe", 300.0, ln_cbe_300),
        ("cbe", 150.0, ln_cbe_150),
        ("coupled", 150.0, 1114.397094521986),
      ):
        row = run_lineb_rust(args.lineb_bin, args.cbe_lib, args.saddle_f64, surf, temp_k, ref_ln)
        entries.append(row)
        print(f"[li-instanton] {surf} {int(temp_k)}K: conv={row['converged']} wall={row['wallSeconds']:.4f}s ln_k={row['lnKappa']:.6f} rel_err={row['relError']:+.3e}", flush=True)

    # 3. Interleaved Spectral (Python) + i-PI 3.3.1 arms (canonical retime_matched.py arms)
    arms_spec = [
        ("eckart", "2", "Eckart, beta/beta_c=2", "spectral", "cosine-galerkin", 150.0, math.log(refs.eckart_reference(2)["kappa"])),
        ("eckart", "4", "Eckart, beta/beta_c=4", "spectral", "cosine-galerkin", 75.0, math.log(refs.eckart_reference(4)["kappa"])),
        ("eckart", "8", "Eckart, beta/beta_c=8", "spectral", "cosine-galerkin", 37.5, math.log(refs.eckart_reference(8)["kappa"])),
        ("ipi-eck", "2", "Eckart, beta/beta_c=2", "i-pi", "i-PI-3.3.1-32b", 150.0, math.log(refs.eckart_reference(2)["kappa"])),
        ("ipi-eck", "4", "Eckart, beta/beta_c=4", "i-pi", "i-PI-3.3.1-32b", 75.0, math.log(refs.eckart_reference(4)["kappa"])),
        ("ipi-eck", "8", "Eckart, beta/beta_c=8", "i-pi", "i-PI-3.3.1-32b", 37.5, math.log(refs.eckart_reference(8)["kappa"])),
        ("doublewell", "2.0", "double well, V0=2.0", "spectral", "cosine-galerkin", 0.0, math.log(refs.doublewell_reference("2.0")["kappa"])),
        ("doublewell", "1.0", "double well, V0=1.0", "spectral", "cosine-galerkin", 0.0, math.log(refs.doublewell_reference("1.0")["kappa"])),
        ("doublewell", "0.5", "double well, V0=0.5", "spectral", "cosine-galerkin", 0.0, math.log(refs.doublewell_reference("0.5")["kappa"])),
        ("doublewell", "0.25", "double well, V0=0.25", "spectral", "cosine-galerkin", 0.0, math.log(refs.doublewell_reference("0.25")["kappa"])),
        ("ipi-dw", "2.0", "double well, V0=2.0", "i-pi", "i-PI-3.3.1-32b", 0.0, math.log(refs.doublewell_reference("2.0")["kappa"])),
        ("ipi-dw", "1.0", "double well, V0=1.0", "i-pi", "i-PI-3.3.1-32b", 0.0, math.log(refs.doublewell_reference("1.0")["kappa"])),
        ("ipi-dw", "0.5", "double well, V0=0.5", "i-pi", "i-PI-3.3.1-32b", 0.0, math.log(refs.doublewell_reference("0.5")["kappa"])),
        ("ipi-dw", "0.25", "double well, V0=0.25", "i-pi", "i-PI-3.3.1-32b", 0.0, math.log(refs.doublewell_reference("0.25")["kappa"])),
        ("ipi-doc", "300", "H + CH4, 300 K", "i-pi", "i-PI-3.3.1-example", 300.0, ln_cbe_300),
        ("ipi-doc", "150", "H + CH4, 150 K", "i-pi", "i-PI-3.3.1-example", 150.0, ln_cbe_150),
        ("ipi-ms", "300", "H + CH4, 300 K", "i-pi", "i-PI-3.3.1-ladder", 300.0, ln_cbe_300),
        ("ipi-ms", "150", "H + CH4, 150 K", "i-pi", "i-PI-3.3.1-ladder", 150.0, ln_cbe_150),
        ("spectral", "300", "H + CH4, 300 K", "spectral", "cosine-galerkin-py", 300.0, ln_cbe_300),
        ("spectral", "150", "H + CH4, 150 K", "spectral", "cosine-galerkin-py", 150.0, ln_cbe_150),
    ]
    if args.phase == "fast":
        arms_spec = [a for a in arms_spec if a[0] != "ipi-ms"]
    elif args.phase == "ipi-ms-300":
        arms_spec = [a for a in arms_spec if a[0] == "ipi-ms" and a[1] == "300"]
    elif args.phase == "ipi-ms-150":
        arms_spec = [a for a in arms_spec if a[0] == "ipi-ms" and a[1] == "150"]

    dispatch = {
        "spectral": rm.once_spectral,
        "eckart": rm.once_eckart,
        "doublewell": rm.once_doublewell,
        "ipi-doc": lambda k: rm.once_ipi(k, "doc"),
        "ipi-ms": lambda k: rm.once_ipi(k, "ms"),
        "ipi-eck": lambda k: ipi1d.once("ipi-eck", k),
        "ipi-dw": lambda k: ipi1d.once("ipi-dw", k),
    }

    for fam, key, sys_name, code, variant, temp_k, ref_ln in arms_spec:
        fn = dispatch.get(fam)
        if fn is None:
            continue
        walls: list[float] = []
        last_rec = None
        conv_count = 0
        for _ in range(args.samples):
            try:
                rec = fn(key)
                last_rec = rec
                walls.append(float(rec["seconds"]))
                if rec.get("converged", False):
                    conv_count += 1
            except Exception as exc:  # noqa: BLE001
                last_rec = {"converged": False, "error": f"{type(exc).__name__}: {exc}"}
        med, q25, q75 = type7_stats(walls)
        k_val = last_rec.get("kappa") if isinstance(last_rec, dict) else None
        ln_k = math.log(k_val) if (k_val is not None and k_val > 0) else math.nan
        rel_err = math.expm1(ln_k - ref_ln) if math.isfinite(ln_k) else math.nan
        raw_grad = int(last_rec.get("gradient", 0) or 0) if isinstance(last_rec, dict) else 0
        raw_force = int(last_rec.get("force_calls", 0) or 0) if isinstance(last_rec, dict) else 0
        grad_calls = max(0, raw_grad if raw_grad >= 0 else raw_force)
        entries.append({
            "system": sys_name,
            "code": code,
            "variant": variant,
            "temperatureK": float(temp_k),
            "beadsOrModes": max(0, int(last_rec.get("cosine_modes", last_rec.get("beads", 0)) or 0)) if isinstance(last_rec, dict) else 0,
            "status": f"{conv_count}/{args.samples}",
            "converged": conv_count == args.samples,
            "log10RatePerS": math.nan,
            "lnKappa": ln_k,
            "relError": rel_err,
            "wallSeconds": med,
            "wallIqrLo": q25,
            "wallIqrHi": q75,
            "samples": int(len(walls)),
            "energyCalls": max(0, int(last_rec.get("energy", 0) or 0)) if isinstance(last_rec, dict) else 0,
            "gradientCalls": grad_calls,
            "hessianCalls": max(0, int(last_rec.get("hessian", 0) or 0)) if isinstance(last_rec, dict) else 0,
            "hvpCalls": 0,
            "maxResidualEvPerAng": math.nan,
            "sourceSha256": "v3.3.1" if code == "i-pi" else "",
            "notes": str(last_rec.get("error", "")) if isinstance(last_rec, dict) else "",
        })
        print(f"[{code}/{variant}] {sys_name}: conv={conv_count}/{args.samples} med={med:.4f}s ln_k={ln_k:.6f} rel_err={rel_err:+.3e}", flush=True)

    # Write packed Cap'n Proto CompetitorBenchmarkReport
    write_report(args.out_capnp, entries, orbits)


if __name__ == "__main__":
    main()
