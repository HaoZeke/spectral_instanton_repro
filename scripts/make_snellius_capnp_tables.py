"""Generate LaTeX table bodies, macro definitions (results/snellius-nums.tex),
and unified Ruhi-theme Computer Modern 8 pt figures for main.tex and si.tex
from packed Cap'n Proto records (SpectralBench.capnp) and benchmark replays.
"""

from __future__ import annotations

import json
import logging
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

from scipy.optimize import minimize_scalar
import capnp
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import figstyle  # noqa: E402
from figstyle import (  # noqa: E402
    BAND,
    CORAL,
    DOUBLE,
    GREY,
    INK,
    MAGENTA,
    SKY,
    SUNSHINE,
    TEAL,
)

figstyle.apply()
logging.getLogger("fontTools").setLevel(logging.ERROR)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

AMBER = "#b39a00"
BENCH = REPO / "records" / "benchmarks" / "snellius"
BENCH_ROOT = REPO / "records" / "benchmarks"
ELJA = REPO / "records" / "benchmarks" / "elja"
SCHEMA_DIR = REPO / "workflow" / "schema"
TABLES = REPO / "results" / "tables"
FIGS = REPO / "results" / "figures"

SCHEMA = capnp.load(str(SCHEMA_DIR / "SpectralBench.capnp"), imports=[str(SCHEMA_DIR)])

SHORT_NAMES = {
    "Coupled curvilinear bounce (6-DOF)": "Coupled bounce",
    "H + CH4 -> H2 + CH3 (CBE 18-DOF)": r"\(\mathrm{H+CH_4}\) (CBE)",
    "Malonaldehyde C3H4O2 proton transfer (27-DOF)": "Malonaldehyde",
    "H/Ta(110) BCC Tantalum diffusion (51-DOF)": r"\(\mathrm{H/Ta(110)}\)",
    "Ice-Ih 64-atom proton transfer (192-DOF)": r"Ice-\(I_h\) (64-atom)",
}


def load_hpc(name: str):
    p = BENCH / name
    if not p.is_file():
        return None
    return SCHEMA.HpcScalingReport.from_bytes_packed(p.read_bytes())


# Degrees of freedom of each benchmark surface, by system-name prefix.
SYSTEM_DOF = {"H + CH4": 18, "Eckart": 1, "double well": 1, "Coupled well": 2}


def gradient_equivalents(e):
    """Gradient calls plus 2d per Hessian and two per Hessian-vector product.

    That is the central-difference cost of each call on a d-dimensional
    surface, so codes that ask for Hessians, products or gradients only are
    counted in one unit. None when the code did not report its gradients.
    """
    if e.gradientCalls == 0:
        return None
    dof = next(v for k, v in SYSTEM_DOF.items() if e.system.startswith(k))
    return e.gradientCalls + 2 * dof * e.hessianCalls + 2 * e.hvpCalls


def _equiv(e) -> str:
    g = gradient_equivalents(e)
    return "--" if g is None else f"{g:,}"


class _Rescored:
    """A competitor entry whose relative error is taken against the current reference."""

    def __init__(self, entry, rel_error: float):
        self._entry = entry
        self.relError = rel_error

    def __getattr__(self, name):
        return getattr(self._entry, name)


class _RescoredReport:
    def __init__(self, entries):
        self.entries = entries


def load_competitors(name):
    """Competitor report with H + CH4 errors against records/cbe-jet-ring.json.

    A record stores the relError of an H + CH4 entry against either the
    finite-difference ladder of data/h2h-analytic.json or the jet-Hessian
    ladder that replaced it; ln kappa is rescored against the jet ladder.
    """
    p = name if isinstance(name, Path) else BENCH / name
    if not p.is_file():
        return None
    report = SCHEMA.CompetitorBenchmarkReport.from_bytes_packed(p.read_bytes())
    jet = json.loads((REPO / "records" / "data" / "records" / "cbe-jet-ring.json").read_text())["reference"]
    fd = json.loads((REPO / "records" / "data" / "h2h-analytic.json").read_text())["reference"]
    entries = []
    for e in report.entries:
        rel = e.relError
        for T in ("300", "150"):
            if e.system == f"H + CH4, {T} K" and math.isfinite(e.lnKappa):
                ln_fd = math.log(fd[T]["kappa_mid"])
                ln_jet = math.log(jet[T]["kappa_mid"])
                if math.isfinite(rel):
                    tol = 1e-9 * max(1.0, abs(rel))
                    assert any(abs(math.expm1(e.lnKappa - ln_ref) - rel) <= tol for ln_ref in (ln_fd, ln_jet)), (e.system, e.variant)
                rel = math.expm1(e.lnKappa - ln_jet)
        entries.append(_Rescored(e, rel))
    return _RescoredReport(entries)


def load_goswami(path: Path):
    if not path.is_file():
        return None
    return SCHEMA.GoswamiFactorReport.from_bytes_packed(path.read_bytes())


def load_qmc_mlip(path: Path):
    if not path.is_file():
        return None
    return SCHEMA.QmcMlipBenchmarkReport.from_bytes_packed(path.read_bytes())


def tex_escape(s: str) -> str:
    return (
        s.replace("\\", r"\textbackslash ")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def fmt_delta(d: float) -> str:
    if not math.isfinite(d):
        return "--"
    if d == 0.0:
        return r"\(0.0\)"
    return rf"\num{{{d:.1e}}}"


def fmt_pct(val: float, refused: bool = False, digits: int = 2) -> str:
    if refused or not math.isfinite(val):
        return "refused"
    return rf"\({val:+.{digits}f}\%\)"


def short_label(name: str) -> str:
    return SHORT_NAMES.get(name, tex_escape(name))


def save_pub(fig: plt.Figure, filename: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / filename)
    plt.close(fig)


def label_end(ax, x, y, text, color, dx=4, dy=0, ha="left", va="center", size=6.8):
    ax.annotate(
        text,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        color=color,
        fontsize=size,
        ha=ha,
        va=va,
    )


def write_genoa_192c_tables(rep_lap, rep_can, macros: dict[str, str], rep_ldlt=None) -> None:
    if rep_can is not None:
        rows = [e for e in rep_can.entries if "6-DOF" in e.system]
        lines = []
        for e in rows:
            pol = (
                e.threadPolicy.replace("mpi+openmp+rayon", "mpi+omp+rayon")
                .replace("ranks=", "")
                .replace("threads=", "")
            )
            lines.append(
                f"{e.mpiRanks} & {e.threads} & {e.workers} & \\texttt{{{tex_escape(pol)}}} & "
                f"{e.singleOrbitSeconds:.4f} & \\({e.singleOrbitSpeedup:.2f}\\times\\) & "
                f"{fmt_delta(e.maxDelta)} & {e.weakRungs} & {e.weakSeconds:.4f} & "
                f"\\({100.0 * e.weakEfficiency:.1f}\\%\\) \\\\"
            )
        (TABLES / "si-hpc-scaling.tex").write_text("\n".join(lines) + "\n")
        can_ta = [e for e in rep_can.entries if "Ta(110)" in e.system and e.workers == 192]
        if can_ta:
            macros["hpc.can.ta192Speedup"] = f"{can_ta[0].ladderSpeedup:.2f}"
            macros["hpc.can.ta192Sec"] = f"{can_ta[0].ladderSeconds:.2f}"

    _write_real_systems(rep_lap, "lap", "si-hpc-real-systems.tex", macros)
    _write_real_systems(rep_ldlt, "ldlt", "si-hpc-real-systems-ldlt.tex", macros)


def write_matched_baseline(rep, key: str, macros: dict[str, str]) -> None:
    """Serial and best single-orbit and ladder times of one record, per system."""
    if rep is None:
        return
    for e in rep.entries:
        sys_name = e.system
        tag = (
            "cbe" if "CH4" in sys_name
            else "malo" if "Malonaldehyde" in sys_name
            else "ta" if "Ta(110)" in sys_name
            else None
        )
        if tag is None:
            continue
        best_orbit = macros.get(f"_{key}.{tag}.bestOrbit")
        if best_orbit is None or e.singleOrbitSeconds < float(best_orbit):
            macros[f"_{key}.{tag}.bestOrbit"] = repr(e.singleOrbitSeconds)
        if e.ladderRungs > 0:
            best_ladder = macros.get(f"_{key}.{tag}.bestLadder")
            if best_ladder is None or e.ladderSeconds < float(best_ladder):
                macros[f"_{key}.{tag}.bestLadder"] = repr(e.ladderSeconds)
        if e.workers == 1:
            macros[f"hpc.{key}.{tag}1OrbitSec"] = f"{e.singleOrbitSeconds:.3f}"
            if e.ladderRungs > 0:
                macros[f"hpc.{key}.{tag}1LadderSec"] = f"{e.ladderSeconds:.1f}"
    for tag in ("cbe", "malo", "ta"):
        orbit = macros.pop(f"_{key}.{tag}.bestOrbit", None)
        ladder = macros.pop(f"_{key}.{tag}.bestLadder", None)
        if orbit is not None:
            macros[f"hpc.{key}.{tag}BestOrbitSec"] = f"{float(orbit):.3f}"
        if ladder is not None:
            macros[f"hpc.{key}.{tag}BestLadderSec"] = f"{float(ladder):.3f}"


def _write_real_systems(rep, key: str, table_name: str, macros: dict[str, str]) -> None:
    """One strong-scaling table and its 192-core macros for a dense backend."""
    if rep is None:
        return
    by_sys: dict[str, list] = {}
    for e in rep.entries:
        if "6-DOF" in e.system:
            continue
        by_sys.setdefault(e.system, []).append(e)
    lines = []
    first_sys = True
    for sys_name, srows in by_sys.items():
        if not first_sys:
            lines.append(r"\midrule")
        first_sys = False
        label = short_label(sys_name)
        keep = [e for e in srows if e.workers in (1, 2, 4, 8, 16, 32, 64, 96, 192)] or srows
        # Several rank-by-thread splits can share a worker count: keep the fastest ladder.
        best: dict[int, object] = {}
        for e in keep:
            cur = best.get(e.workers)
            if cur is None or (e.ladderRungs > 0 and e.ladderSeconds < cur.ladderSeconds):
                best[e.workers] = e
        for workers in sorted(best):
            e = best[workers]
            lad_s = f"{e.ladderSeconds:.4f}" if e.ladderRungs > 0 else "--"
            lad_sp = rf"\({e.ladderSpeedup:.2f}\times\)" if e.ladderRungs > 0 else "--"
            lines.append(
                f"{label} & {e.dof} & {e.nModes} & {e.matrixDim} & {e.workers} & "
                f"{e.singleOrbitSeconds:.4f} & \\({e.singleOrbitSpeedup:.2f}\\times\\) & "
                f"{lad_s} & {lad_sp} & {fmt_delta(e.maxDelta)} \\\\"
            )
            if e.workers == 192:
                tag = (
                    "cbe" if "CH4" in sys_name
                    else "malo" if "Malonaldehyde" in sys_name
                    else "ta" if "Ta(110)" in sys_name
                    else None
                )
                if tag:
                    digits = 2 if tag == "ta" else 3
                    macros[f"hpc.{key}.{tag}192Speedup"] = f"{e.ladderSpeedup:.2f}"
                    macros[f"hpc.{key}.{tag}192Sec"] = f"{e.ladderSeconds:.{digits}f}"
            if e.workers == 1:
                tag = (
                    "cbe" if "CH4" in sys_name
                    else "malo" if "Malonaldehyde" in sys_name
                    else "ta" if "Ta(110)" in sys_name
                    else None
                )
                if tag:
                    macros[f"hpc.{key}.{tag}1OrbitSec"] = f"{e.singleOrbitSeconds:.4f}"
                    macros[f"hpc.{key}.{tag}1LadderSec"] = f"{e.ladderSeconds:.2f}"
    (TABLES / table_name).write_text("\n".join(lines) + "\n")


def write_multinode_table(reps: dict[int, object], macros: dict[str, str]) -> None:
    if not reps:
        return
    base_map: dict[str, tuple[float, float]] = {}
    if 1 in reps:
        for e in reps[1].entries:
            base_map[e.system] = (e.singleOrbitSeconds, e.ladderSeconds)
    systems: list[str] = []
    for nodes in sorted(reps):
        for e in reps[nodes].entries:
            if "6-DOF" not in e.system and e.system not in systems:
                systems.append(e.system)
    lines = []
    for s_idx, sys_name in enumerate(systems):
        if s_idx > 0:
            lines.append(r"\midrule")
        for nodes in sorted(reps):
            e = next((x for x in reps[nodes].entries if x.system == sys_name), None)
            if e is None:
                continue
            _, b_lad = base_map.get(sys_name, (e.singleOrbitSeconds, e.ladderSeconds))
            lad_rel = b_lad / e.ladderSeconds if e.ladderSeconds > 0 else 1.0
            eff = 100.0 * lad_rel / float(nodes)
            lines.append(
                f"{short_label(sys_name)} & {e.matrixDim} & {nodes} & {e.mpiRanks} & {e.workers} & "
                f"{e.ladderRungs} & {e.ladderSeconds:.4f} & \\({lad_rel:.2f}\\times\\) & "
                f"\\({eff:.1f}\\%\\) & {fmt_delta(e.maxDelta)} \\\\"
            )
            if nodes == 4:
                if "CH4" in sys_name:
                    macros["hpc.mpi4.cbeSec"] = f"{e.ladderSeconds:.4f}"
                    macros["hpc.mpi4.cbeSpd"] = f"{lad_rel:.2f}"
                    macros["hpc.mpi4.cbeEff"] = f"{eff:.1f}"
                elif "Malonaldehyde" in sys_name:
                    macros["hpc.mpi4.maloSec"] = f"{e.ladderSeconds:.4f}"
                    macros["hpc.mpi4.maloSpd"] = f"{lad_rel:.2f}"
                    macros["hpc.mpi4.maloEff"] = f"{eff:.1f}"
                elif "Ta(110)" in sys_name:
                    macros["hpc.mpi4.taSec"] = f"{e.ladderSeconds:.4f}"
                    macros["hpc.mpi4.taSpd"] = f"{lad_rel:.2f}"
                elif "Ice" in sys_name:
                    macros["hpc.mpi4.iceSec"] = f"{e.ladderSeconds:.2f}"
                    macros["hpc.mpi4.iceSpd"] = f"{lad_rel:.2f}"
    (TABLES / "si-hpc-multinode.tex").write_text("\n".join(lines) + "\n")
    macros["hpc.mpi.maxNodes"] = str(max(reps.keys()))
    macros["hpc.mpi.maxCores"] = str(max(reps.keys()) * 192)


def parse_gpridge_rows(path: Path) -> list[dict]:
    rows = []
    if not path.is_file():
        return rows
    for raw in path.read_text().splitlines():
        m = re.match(
            r"n=(\d+)\s+eigh_gpu=([\d.]+)\s+novec_gpu=([\d.]+)\s+eigh_cpu=([\d.]+)\s+"
            r"chol_gpu=([\d.]+)\s+chol_cpu=([\d.]+)\s+eig_diff=([\deE.+-]+)\s+"
            r"chol_diff=([\deE.+-]+)\s+scratch_mib=([\d.]+)",
            raw.strip(),
        )
        if m:
            rows.append(
                {
                    "n": int(m.group(1)),
                    "eigh_gpu": float(m.group(2)),
                    "novec_gpu": float(m.group(3)),
                    "eigh_cpu": float(m.group(4)),
                    "chol_gpu": float(m.group(5)),
                    "chol_cpu": float(m.group(6)),
                    "eig_diff": float(m.group(7)),
                    "chol_diff": float(m.group(8)),
                    "scratch_mib": float(m.group(9)),
                }
            )
    return rows


def write_gpu_tables(
    rep_h100,
    rep_a100,
    gpr_h100: Path,
    gpr_a100: Path,
    gpr_elja: Path,
    macros: dict[str, str],
) -> None:
    lines = []
    first_arch = True
    gpu_max_delta = 0.0
    for arch_label, key, rep in (
        ("Snellius H100", "h100", rep_h100),
        ("Snellius A100", "a100", rep_a100),
    ):
        if rep is None:
            continue
        if not first_arch:
            lines.append(r"\midrule")
        first_arch = False
        by_sys: dict[str, dict[str, object]] = {}
        for e in rep.entries:
            by_sys.setdefault(e.system, {})[e.backend] = e
        for sys_name, bmap in by_sys.items():
            if "6-DOF" in sys_name:
                continue
            c1 = bmap.get("cpu-lapack-1t")
            c16 = bmap.get("cpu-lapack-16t")
            gpu = bmap.get("gpu-cusolver")
            if not (c1 and gpu):
                continue
            if math.isfinite(gpu.maxDelta):
                gpu_max_delta = max(gpu_max_delta, float(gpu.maxDelta))
            sp_1t = c1.singleOrbitSeconds / gpu.singleOrbitSeconds if gpu.singleOrbitSeconds > 0 else 0.0
            eig_sp = c1.eigensolveAndTailSeconds / gpu.eigensolveAndTailSeconds if gpu.eigensolveAndTailSeconds > 0 else 0.0
            gp_sp = c1.gpConditionSeconds / gpu.gpConditionSeconds if gpu.gpConditionSeconds > 0 else 0.0
            c16_s = f"{c16.singleOrbitSeconds:.4f}" if c16 else "--"
            lines.append(
                f"{arch_label} & {short_label(sys_name)} & {gpu.matrixDim} & "
                f"{c1.singleOrbitSeconds:.4f} & {c16_s} & {gpu.singleOrbitSeconds:.4f} & "
                f"\\({sp_1t:.2f}\\times\\) & \\({eig_sp:.1f}\\times\\) & \\({gp_sp:.2f}\\times\\) & "
                f"{fmt_delta(gpu.maxDelta)} \\\\"
            )
            if "Ta(110)" in sys_name:
                macros[f"hpc.{key}.taSpd"] = f"{sp_1t:.2f}"
                macros[f"hpc.{key}.taEigSpd"] = f"{eig_sp:.1f}"
            elif "Ice" in sys_name:
                macros[f"hpc.{key}.iceSpd"] = f"{sp_1t:.2f}"
                macros[f"hpc.{key}.iceEigSpd"] = f"{eig_sp:.1f}"
    if lines:
        (TABLES / "si-hpc-gpu.tex").write_text("\n".join(lines) + "\n")
        macros["hpc.gpu.maxDelta"] = rf"\num{{{gpu_max_delta:.2e}}}"

    glines = []
    first_dev = True
    chol_max_diff = 0.0
    for dev_label, key, path in (
        ("Snellius H100 (CUDA 13.3)", "h100", gpr_h100),
        ("Snellius A100 (CUDA 13.3)", "a100", gpr_a100),
        ("Elja A100 (CUDA 12.4)", "elja", gpr_elja),
    ):
        rows = parse_gpridge_rows(path)
        if not rows:
            continue
        if not first_dev:
            glines.append(r"\midrule")
        first_dev = False
        for r in rows:
            if math.isfinite(r["chol_diff"]):
                chol_max_diff = max(chol_max_diff, float(r["chol_diff"]))
            e_sp = rf"\({r['eigh_cpu'] / r['eigh_gpu']:.1f}\times\)" if r["eigh_cpu"] > 0 else "--"
            c_sp = rf"\({r['chol_cpu'] / r['chol_gpu']:.1f}\times\)" if r["chol_gpu"] > 0 else "--"
            ec_s = f"{r['eigh_cpu']:.4f}" if r["eigh_cpu"] > 0 else "--"
            glines.append(
                f"{dev_label} & {r['n']} & {ec_s} & {r['eigh_gpu']:.4f} & {r['novec_gpu']:.4f} & "
                f"{e_sp} & {r['chol_cpu']:.4f} & {r['chol_gpu']:.4f} & {c_sp} & "
                f"{fmt_delta(r['chol_diff'])} & {r['scratch_mib']:.1f} \\\\"
            )
            if r["n"] == 2048 and r["eigh_cpu"] > 0:
                macros[f"gpr.{key}.eigh2048Spd"] = f"{r['eigh_cpu'] / r['eigh_gpu']:.1f}"
                macros[f"gpr.{key}.novec2048Spd"] = f"{r['eigh_cpu'] / r['novec_gpu']:.1f}"
            if r["n"] == 4096:
                macros[f"gpr.{key}.chol4096Spd"] = f"{r['chol_cpu'] / r['chol_gpu']:.1f}"
                macros[f"gpr.{key}.scratch4096Mib"] = f"{r['scratch_mib']:.1f}"
    if glines:
        (TABLES / "si-gpridge-gpu.tex").write_text("\n".join(glines) + "\n")
        macros["gpr.cholMaxDiff"] = rf"\num{{{chol_max_diff:.1e}}}"
    vram_csv = BENCH / "gpu_h100_vram.csv"
    if vram_csv.is_file():
        vram_vals = []
        for line in vram_csv.read_text().splitlines():
            m_v = re.search(r",\s*([0-9.]+)\s*MiB", line)
            if m_v:
                vram_vals.append(float(m_v.group(1)))
        if vram_vals:
            macros["hpc.h100.peakVramMib"] = f"{max(vram_vals):.0f}"


def write_competitors_table(rep_comp, macros: dict[str, str]) -> None:
    if rep_comp is None:
        return
    sys_order = [
        "H + CH4, 300 K",
        "H + CH4, 150 K",
        "Eckart, beta/beta_c=2",
        "Eckart, beta/beta_c=4",
        "Eckart, beta/beta_c=8",
        "double well, V0=2.0",
        "double well, V0=1.0",
        "double well, V0=0.5",
        "double well, V0=0.25",
        "Coupled well, 150 K",
        "Coupled well, 100 K",
    ]
    by_sys: dict[str, list] = {}
    for e in rep_comp.entries:
        by_sys.setdefault(e.system, []).append(e)
    lines = []
    raw: dict[str, float] = {}
    first = True
    for sys_name in [s for s in sys_order if s in by_sys] + [s for s in by_sys if s not in sys_order]:
        if not first:
            lines.append(r"\midrule")
        first = False
        for e in by_sys[sys_name]:
            ln_s = f"{e.lnKappa:.6f}" if math.isfinite(e.lnKappa) else "--"
            err_s = rf"\num{{{e.relError:+.2e}}}" if math.isfinite(e.relError) else "--"
            wall_s = f"{e.wallSeconds:.4f}" if math.isfinite(e.wallSeconds) else "--"
            sys_tex = re.sub(
                r"beta/beta_c=([0-9.]+)",
                r"\\(\\beta/\\beta_c = \1\\)",
                sys_name.replace("H + CH4", r"\(\mathrm{H+CH_4}\)"),
            )
            sys_tex = re.sub(r"V0=([0-9.]+)", r"\\(V_0 = \1\\)", sys_tex)
            grad_s = _equiv(e)
            lines.append(
                f"{sys_tex} & {tex_escape(e.code)} & \\texttt{{{tex_escape(e.variant)}}} & "
                f"{e.beadsOrModes if e.beadsOrModes > 0 else '--'} & {tex_escape(e.status)} & "
                f"{wall_s} & {grad_s} & {ln_s} & {err_s} \\\\"
            )
            if sys_name == "H + CH4, 300 K":
                if e.variant == "rust-cbe":
                    macros["comp.cbe300.rustSec"] = f"{e.wallSeconds:.3f}"
                    raw["cbe300.rust"] = e.wallSeconds
                    macros["comp.cbe300.rustGrads"] = _equiv(e)
                    macros["comp.cbe300.rustErr"] = rf"\num{{{e.relError:+.2e}}}"
                elif e.variant in ("cosine-galerkin", "cosine-galerkin-py"):
                    macros["comp.cbe300.pySec"] = f"{e.wallSeconds:.3f}"
                    raw["cbe300.py"] = e.wallSeconds
                    macros["comp.cbe300.pyGrads"] = _equiv(e)
                    macros["comp.cbe300.pyErr"] = rf"\num{{{e.relError:+.2e}}}"
                elif e.variant == "i-PI-3.3.1-example":
                    macros["comp.cbe300.ipiExSec"] = f"{e.wallSeconds:.2f}"
                    macros["comp.cbe300.ipiExErrPct"] = f"{100.0 * e.relError:+.2f}"
                elif e.variant == "i-PI-3.3.1-ladder":
                    macros["comp.cbe300.ipiLadderSec"] = f"{e.wallSeconds:.1f}"
                    raw["cbe300.ladder"] = e.wallSeconds
                    macros["comp.cbe300.ipiLadderErr"] = rf"\num{{{e.relError:+.2e}}}"
                    macros["comp.cbe300.ipiLadderGrads"] = _equiv(e)
                elif e.variant == "libdlfind-32b":
                    macros["comp.cbe300.dlf32ErrPct"] = f"{100.0 * e.relError:+.2f}"
                elif e.variant == "libdlfind-64b":
                    macros["comp.cbe300.dlf64ErrPct"] = f"{100.0 * e.relError:+.2f}"
                    macros["comp.cbe300.dlf64Sec"] = f"{e.wallSeconds:.2f}"
                elif e.code == "li-instanton":
                    macros["comp.cbe300.liErrPct"] = f"{100.0 * e.relError:+.2f}"
                    macros["comp.cbe300.liSec"] = f"{e.wallSeconds:.3f}"
                    macros["comp.cbe300.liGrads"] = _equiv(e)
            elif sys_name == "H + CH4, 150 K":
                if e.variant == "rust-cbe":
                    macros["comp.cbe150.rustSec"] = f"{e.wallSeconds:.2f}"
                    raw["cbe150.rust"] = e.wallSeconds
                    macros["comp.cbe150.rustGrads"] = _equiv(e)
                    macros["comp.cbe150.rustErr"] = rf"\num{{{e.relError:+.2e}}}"
                elif e.variant in ("cosine-galerkin", "cosine-galerkin-py"):
                    macros["comp.cbe150.pySec"] = f"{e.wallSeconds:.2f}"
                    raw["cbe150.py"] = e.wallSeconds
                    macros["comp.cbe150.pyGrads"] = _equiv(e)
                elif e.variant == "i-PI-3.3.1-ladder":
                    macros["comp.cbe150.ipiLadderSec"] = f"{e.wallSeconds:.1f}"
                    raw["cbe150.ladder"] = e.wallSeconds
                    macros["comp.cbe150.ipiLadderErr"] = rf"\num{{{e.relError:+.2e}}}"
                    macros["comp.cbe150.ipiLadderGrads"] = _equiv(e)
                elif e.variant == "libdlfind-32b":
                    macros["comp.cbe150.dlf32ErrPct"] = f"{100.0 * e.relError:+.0f}"
                elif e.variant == "libdlfind-64b":
                    macros["comp.cbe150.dlf64ErrPct"] = f"{100.0 * e.relError:+.1f}"
                    macros["comp.cbe150.dlf64Sec"] = f"{e.wallSeconds:.2f}"
                elif e.code == "li-instanton":
                    macros["comp.cbe150.liErrPct"] = f"{100.0 * e.relError:+.1f}"
                    macros["comp.cbe150.liSec"] = f"{e.wallSeconds:.3f}"
                    macros["comp.cbe150.liGrads"] = _equiv(e)
            elif sys_name == "Eckart, beta/beta_c=8":
                if e.code == "spectral":
                    macros["comp.eck8.specSec"] = f"{e.wallSeconds:.2f}"
                    macros["comp.eck8.specErr"] = rf"\num{{{e.relError:+.2e}}}"
                elif e.code == "dl-find":
                    macros["comp.eck8.dlfErrPct"] = f"{100.0 * e.relError:+.1f}"
                elif e.code == "i-pi":
                    macros["comp.eck8.ipiErrPct"] = f"{100.0 * e.relError:+.1f}"
                    macros["comp.eck8.ipiSec"] = f"{e.wallSeconds:.1f}"
            elif sys_name == "double well, V0=2.0":
                if e.code == "i-pi":
                    macros["comp.dw.ipiErrPct"] = f"{100.0 * e.relError:+.1f}"
            elif sys_name == "Coupled well, 150 K":
                if e.code == "spectral":
                    macros["comp.coupled150.specSec"] = f"{e.wallSeconds:.4f}"
                    macros["comp.coupled150.specGrads"] = _equiv(e)
                    macros["comp.coupled150.specErrPct"] = f"{100.0 * e.relError:+.2f}"
                elif e.code == "li-instanton":
                    macros["comp.coupled150.liGrads"] = _equiv(e)
    if "comp.cbe300.rustSec" in macros and "comp.cbe300.ipiLadderSec" in macros:
        macros["comp.cbe300.rustVsIpiSpd"] = (
            f"{raw['cbe300.ladder'] / raw['cbe300.rust']:.0f}"
        )
    if "comp.cbe300.pySec" in macros and "comp.cbe300.ipiLadderSec" in macros:
        macros["comp.cbe300.pyVsIpiSpd"] = (
            f"{raw['cbe300.ladder'] / raw['cbe300.py']:.0f}"
        )
    if "comp.cbe150.rustSec" in macros and "comp.cbe150.ipiLadderSec" in macros:
        macros["comp.cbe150.rustVsIpiSpd"] = (
            f"{raw['cbe150.ladder'] / raw['cbe150.rust']:.1f}"
        )
    if "comp.cbe150.pySec" in macros and "comp.cbe150.ipiLadderSec" in macros:
        macros["comp.cbe150.pyVsIpiSpd"] = (
            f"{raw['cbe150.ladder'] / raw['cbe150.py']:.1f}"
        )
    if "comp.cbe300.liGrads" in macros and "comp.cbe300.pyGrads" in macros:
        macros["comp.cbe300.liOverPyGrads"] = (
            f"{int(macros['comp.cbe300.liGrads'].replace(',', '')) / int(macros['comp.cbe300.pyGrads'].replace(',', '')):.1f}"
        )
    if "comp.cbe150.liGrads" in macros and "comp.cbe150.pyGrads" in macros:
        macros["comp.cbe150.liOverPyGrads"] = (
            f"{int(macros['comp.cbe150.liGrads'].replace(',', '')) / int(macros['comp.cbe150.pyGrads'].replace(',', '')):.1f}"
        )
    (TABLES / "si-competitors-snellius.tex").write_text("\n".join(lines) + "\n")
    macros["comp.snellius.count"] = str(len(rep_comp.entries))

    # Compact main-text 4-code comparison table across key benchmark regimes
    main_sys = [
        "H + CH4, 300 K",
        "H + CH4, 150 K",
        "Eckart, beta/beta_c=8",
        "Coupled well, 150 K",
    ]
    pretty_code = {
        ("spectral", "rust-cbe"): "Spectral (Rust)",
        ("spectral", "cosine-galerkin-py"): "Spectral (Python)",
        ("spectral", "cosine-galerkin"): "Spectral (Python)",
        ("spectral", "rust-coupled-cold"): "Spectral (chirped Rust)",
        ("i-pi", "i-PI-3.3.1-example"): "i-PI 3.3.1 (example)",
        ("i-pi", "i-PI-3.3.1-32b"): "i-PI 3.3.1 (32 beads)",
        ("i-pi", "i-PI-3.3.1-ladder"): "i-PI 3.3.1 (ladder)",
        ("dl-find", "libdlfind-32b"): "DL-FIND (32 beads)",
        ("dl-find", "libdlfind-64b"): "DL-FIND (64 beads)",
        ("li-instanton", "rginstanton/si-lineb-2018"): r"LI-instanton (\texttt{rginstanton})",
    }
    main_order = [
        ("spectral", "rust-cbe"),
        ("spectral", "cosine-galerkin-py"),
        ("spectral", "cosine-galerkin"),
        ("spectral", "rust-coupled-cold"),
        ("i-pi", "i-PI-3.3.1-example"),
        ("i-pi", "i-PI-3.3.1-32b"),
        ("i-pi", "i-PI-3.3.1-ladder"),
        ("dl-find", "libdlfind-64b"),
        ("dl-find", "libdlfind-32b"),
        ("li-instanton", "rginstanton/si-lineb-2018"),
    ]
    mlines = []
    mfirst = True
    for sys_name in main_sys:
        if sys_name not in by_sys:
            continue
        if not mfirst:
            mlines.append(r"\midrule")
        mfirst = False
        sys_tex = re.sub(
            r"beta/beta_c=([0-9.]+)",
            r"\\(\\beta/\\beta_c = \1\\)",
            sys_name.replace("H + CH4", r"\(\mathrm{H+CH_4}\)"),
        )
        entries_map = {(e.code, e.variant): e for e in by_sys[sys_name]}
        row_idx = 0
        for key in main_order:
            if key not in entries_map:
                continue
            e = entries_map[key]
            lbl = pretty_code.get(key, tex_escape(f"{e.code} ({e.variant})"))
            ok = e.converged and math.isfinite(e.relError)
            wall_s = f"{e.wallSeconds:.3f}" if e.wallSeconds < 10.0 else f"{e.wallSeconds:.1f}"
            grad_s = _equiv(e)
            if not ok:
                err_s = "failed"
            elif abs(e.relError) < 1e-3:
                err_s = rf"\num{{{e.relError:+.2e}}}"
            else:
                pct = 100.0 * e.relError
                err_s = rf"\({pct:+.1f}\%\)" if abs(pct) >= 10.0 else rf"\({pct:+.2f}\%\)"
            sys_col = sys_tex if row_idx == 0 else ""
            row_idx += 1
            mlines.append(f"{sys_col} & {lbl} & {wall_s} & {grad_s} & {err_s} \\\\")
    (TABLES / "competitors-main.tex").write_text("\n".join(mlines) + "\n")


def parse_goswami_txt_extra(path: Path) -> tuple[list[dict], list[dict]]:
    """Parse exact log_flux / factor_bar lines for cbe-18dof and proton-2d from text output."""
    cbe_rows: list[dict] = []
    proton_rows: list[dict] = []
    if not path.is_file():
        return cbe_rows, proton_rows
    last_bar: dict[str, float] = {}
    for line in path.read_text().splitlines():
        if line.startswith("proton.factor ") or line.startswith("cbe.factor "):
            m_bar = re.search(r"factor_bar=([\deE.+-]+)", line)
            if m_bar:
                last_bar[line.split(".")[0]] = float(m_bar.group(1))
        elif line.startswith("cbe.row "):
            parts = dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)
            ln_g_dyn_raw = parts.get("ln_g_dyn", "none")
            cbe_rows.append(
                {
                    "T": float(parts["T"]),
                    "rho": float(parts["rho"]),
                    "base": None if parts["base"] == "none" else float(parts["base"]),
                    "bell": None if parts["bell"] == "div" else float(parts["bell"]),
                    "inst_1d": None if parts["inst_1d"] == "refused" else float(parts["inst_1d"]),
                    "log_flux": float(parts["log_flux"]),
                    "log_flux_dyn": float(parts.get("log_flux_dyn", parts["log_flux"])),
                    "ln_g": None if parts["ln_g"] == "none" else float(parts["ln_g"]),
                    "ln_g_dyn": None if ln_g_dyn_raw == "none" else float(ln_g_dyn_raw),
                    "bar": last_bar.get("cbe", float("nan")),
                }
            )
        elif line.startswith("proton.row "):
            parts = dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv)
            ln_g_dyn_raw = parts.get("ln_g_dyn", "none")
            proton_rows.append(
                {
                    "T": float(parts["T"]),
                    "rho": float(parts["rho"]),
                    "base": None if parts["base"] == "none" else float(parts["base"]),
                    "ln_g": None if parts["ln_g"] == "none" else float(parts["ln_g"]),
                    "ln_g_dyn": None if ln_g_dyn_raw == "none" else float(ln_g_dyn_raw),
                    "log_flux": float(parts["log_flux"]),
                    "bar": last_bar.get("proton", float("nan")),
                }
            )
    return cbe_rows, proton_rows


def write_chirped_replay_macros(macros: dict[str, str]) -> None:
    """Extract all verified chirped-Hill numbers directly from committed replay records."""
    # 1. Adaptive curvature benchmark (7 problems)
    curv_file = BENCH_ROOT / "chirped_hill_adaptive_curvature" / "curvature-benchmark-replay.txt"
    if curv_file.is_file():
        spds = []
        for line in curv_file.read_text().splitlines():
            if line.startswith("| `") and "chirped" in line:
                cols = [c.strip() for c in line.split("|")[1:-1]]
                spds.append(float(cols[5].split("/")[1].strip().rstrip("x")))
        if spds:
            macros["chirp.adapt.nProbs"] = str(len(spds))
            macros["chirp.adapt.minSpd"] = f"{min(spds):.1f}"
            macros["chirp.adapt.maxSpd"] = f"{max(spds):.1f}"

    # 2. Certified Carleman-Fredholm enclosure widths (beta=40, 160)
    enc_file = BENCH_ROOT / "chirped_hill_enclosure" / "benchmark-replay.txt"
    if enc_file.is_file():
        cur_beta = None
        w40, w160, x40 = [], [], []
        for line in enc_file.read_text().splitlines():
            if "beta target 40.0" in line:
                cur_beta = 40
            elif "beta target 160.0" in line:
                cur_beta = 160
            m = re.search(r"exact-series N=\s*(\d+).*CERTIFIED:.*width\s+([\deE.+-]+).*x\s+([\deE.+-]+)", line)
            if m and cur_beta == 40:
                w40.append((int(m.group(1)), float(m.group(2))))
                x40.append((int(m.group(1)), float(m.group(3))))
            elif m and cur_beta == 160:
                w160.append((int(m.group(1)), float(m.group(2))))
        if w40:
            w40.sort()
            macros["chirp.enc.w40"] = rf"\num{{{w40[-1][1]:.2e}}}"
            macros["chirp.enc.x40MaxN"] = rf"\num{{{sorted(x40)[-1][1]:.2e}}}"
        if w160:
            w160.sort()
            macros["chirp.enc.w160"] = rf"\num{{{w160[-1][1]:.2e}}}"

    # 3. Separation-mode & metric-orthogonal zero-mode replay
    sep_file = BENCH_ROOT / "chirped_hill_separation" / "study-replay.txt"
    if sep_file.is_file():
        txt = sep_file.read_text()
        m_b40 = re.search(r"through β = 40\.0000 \(relative error ([\deE.+-]+)\)", txt)
        if m_b40:
            macros["chirp.sep.b40RelErr"] = rf"\num{{{float(m_b40.group(1)):.2e}}}"
        m_dop40 = re.search(r"bar at β = 40\.0000 \(relative error ([\deE.+-]+)", txt)
        if m_dop40:
            macros["chirp.sep.dop40Err"] = rf"\num{{{abs(float(m_dop40.group(1))):.2e}}}"
        m_diff = re.search(r"differ by at most ([\deE.+-]+)\.", txt)
        if m_diff:
            macros["chirp.sep.maxDiff"] = rf"\num{{{float(m_diff.group(1)):.2e}}}"
        m_es = re.search(r"grows from ([\d.]+) at β = 9\.000 to ([\d.]+) at β = 30\.000", txt)
        if m_es:
            macros["chirp.sep.euclSchurMin"] = m_es.group(1)
            macros["chirp.sep.euclSchurMax"] = m_es.group(2)
        m_alg = re.search(r"at β = ([\d.]+): λ = ([\deE.+-]+)", txt)
        if m_alg:
            macros["chirp.sep.algBeta"] = f"{float(m_alg.group(1)):.1f}"
            macros["chirp.sep.algLam"] = rf"\num{{{float(m_alg.group(2)):.2e}}}"

    # 4. Tail convergence & nodal-null honesty replay
    tail_extra = BENCH_ROOT / "chirped_hill_tail" / "extra-replay.txt"
    if tail_extra.is_file():
        m_q = re.search(r"Q=\s*256 H-evals=\s*129 err det3=([+-]?[\deE.+-]+)", tail_extra.read_text())
        if m_q:
            macros["chirp.tail.q129Err"] = rf"\num{{{abs(float(m_q.group(1))):.2e}}}"
    tail_chk = BENCH_ROOT / "chirped_hill_tail" / "operator_tail_check-replay.txt"
    if tail_chk.is_file():
        t = tail_chk.read_text()
        m_ind = re.search(r"Indefinite finite operator: error ([\deE.+-]+); tail formula ([\deE.+-]+)", t)
        if m_ind:
            macros["chirp.tail.indefErr"] = rf"\num{{{float(m_ind.group(1)):.2e}}}"
            macros["chirp.tail.indefBound"] = rf"\num{{{float(m_ind.group(2)):.2e}}}"
        m_und = re.search(r"max sampled ([\deE.+-]+);.*analytic log determinant lower bound ([\deE.+-]+)", t)
        if m_und:
            macros["chirp.tail.nullSampled"] = rf"\num{{{float(m_und.group(1)):.2e}}}"
            macros["chirp.tail.nullShift"] = f"{float(m_und.group(2)):.2f}"


def write_goswami_tables_and_macros(
    rep_multi,
    rep_genoa,
    cbe_txt: list[dict],
    proton_txt: list[dict],
    macros: dict[str, str],
) -> None:
    if rep_genoa is not None:
        macros["goswami.genoa.rows"] = str(len(rep_genoa.rows))
    if rep_multi is None:
        return
    macros["goswami.multi.rows"] = str(len(rep_multi.rows))

    by_key: dict[tuple[str, float], list] = defaultdict(list)
    for r in rep_multi.rows:
        by_key[(r.system, round(r.alpha, 2))].append(r)

    def find_row(sys_name: str, alpha: float, rho_target: float):
        for r in by_key.get((sys_name, round(alpha, 2)), []):
            if abs(r.rho - rho_target) < 0.02:
                return r
        return None

    # Compute overall alpha=12 Kemble error range and crossover gain range dynamically
    a12_barriers = ("eckart", "asym-eckart-1.0", "broad-sech", "lorentz2", "gaussian")
    a12_kemble = [
        abs(r.kembleRelErr)
        for s in a12_barriers
        for r in by_key.get((s, 12.0), [])
        if r.rho <= 3.05 and math.isfinite(r.kembleRelErr)
    ]
    if a12_kemble:
        macros["gos.a12.kembleMin"] = f"{min(a12_kemble):.0f}"
        macros["gos.a12.kembleMax"] = f"{max(a12_kemble):.0f}"
    a12_r1_gains = []
    for s in a12_barriers:
        r1 = find_row(s, 12.0, 1.0)
        if r1 is not None and abs(r1.goswamiRelErr) > 0:
            a12_r1_gains.append(abs(r1.kembleRelErr / r1.goswamiRelErr))
    if a12_r1_gains:
        macros["gos.a12.r1.gainMin"] = f"{min(a12_r1_gains):.0f}"
        macros["gos.a12.r1.gainMax"] = f"{max(a12_r1_gains):.0f}"

    # Worst-case window statistics over every one-dimensional row with an exact reference.
    one_d = [r for (s, _a), rows in by_key.items() if not s.startswith("kie") for r in rows]
    win = [r for r in one_d if 0.59 <= r.rho <= 1.51 and math.isfinite(r.goswamiRelErr)]
    if win:
        worst = max(win, key=lambda r: abs(r.goswamiRelErr))
        macros["gos.win.rows"] = str(len(win))
        macros["gos.win.maxG"] = f"{abs(worst.goswamiRelErr):.1f}"
        rest = [r for r in win if not (r.system == "gaussian" and round(r.alpha) == 6)]
        macros["gos.win.maxGrest"] = f"{max(abs(r.goswamiRelErr) for r in rest):.2f}"
        macros["gos.win.minKemble"] = f"{min(abs(r.kembleRelErr) for r in win):.0f}"
        macros["gos.win.maxKemble"] = f"{max(abs(r.kembleRelErr) for r in win):.0f}"
        dyn = [r for r in win if math.isfinite(r.goswamiDynamicRelErr)]
        macros["gos.win.maxGdyn"] = f"{max(abs(r.goswamiDynamicRelErr) for r in dyn):.1f}"
    for tag, sys_name, alpha in (("eck6", "eckart", 6.0), ("eck12", "eckart", 12.0)):
        r6 = find_row(sys_name, alpha, 6.0)
        if r6 is not None:
            macros[f"gos.{tag}.r6.G"] = f"{r6.goswamiRelErr:+.1f}"
            macros[f"gos.{tag}.r6.inst"] = f"{r6.instantonRelErr:+.1f}"
    for tag, alpha in (("gau6", 6.0), ("gau12", 12.0)):
        for name, rho in (("r1", 1.0), ("r15", 1.5), ("r2", 2.0)):
            r = find_row("gaussian", alpha, rho)
            if r is not None:
                macros[f"gos.{tag}.{name}.G1"] = f"{r.goswamiRelErr:+.1f}"
                macros[f"gos.{tag}.{name}.Gdyn1"] = f"{r.goswamiDynamicRelErr:+.1f}"

    # Emit verified macros for all headline barriers & regimes
    macro_specs = [
        ("eck6", "eckart", 6.0),
        ("eck12", "eckart", 12.0),
        ("asym05a6", "asym-eckart-0.5", 6.0),
        ("asym05a12", "asym-eckart-0.5", 12.0),
        ("asym10a6", "asym-eckart-1.0", 6.0),
        ("asym10a12", "asym-eckart-1.0", 12.0),
        ("gau6", "gaussian", 6.0),
        ("gau12", "gaussian", 12.0),
        ("broad8", "broad-sech", 8.0),
        ("broad12", "broad-sech", 12.0),
        ("lor8", "lorentz2", 8.0),
        ("lor12", "lorentz2", 12.0),
    ]
    for tag, sys_name, alpha in macro_specs:
        r1 = find_row(sys_name, alpha, 1.0)
        if r1 is not None:
            macros[f"gos.{tag}.r1.kemble"] = f"{r1.kembleRelErr:+.2f}"
            macros[f"gos.{tag}.r1.G"] = f"{r1.goswamiRelErr:+.2f}"
            macros[f"gos.{tag}.r1.G3"] = f"{r1.goswamiRelErr:+.3f}"
            macros[f"gos.{tag}.r1.Gdyn"] = f"{r1.goswamiDynamicRelErr:+.2f}"
            if abs(r1.goswamiRelErr) > 0:
                macros[f"gos.{tag}.r1.gain"] = f"{abs(r1.kembleRelErr / r1.goswamiRelErr):.0f}"
        r2 = find_row(sys_name, alpha, 2.0)
        if r2 is not None:
            macros[f"gos.{tag}.r2.inst"] = f"{r2.instantonRelErr:+.2f}"
            macros[f"gos.{tag}.r2.kemble"] = f"{r2.kembleRelErr:+.2f}"
            macros[f"gos.{tag}.r2.G"] = f"{r2.goswamiRelErr:+.2f}"
            macros[f"gos.{tag}.r2.Gdyn"] = f"{r2.goswamiDynamicRelErr:+.2f}"
        r3 = find_row(sys_name, alpha, 3.0)
        if r3 is not None:
            macros[f"gos.{tag}.r3.G"] = f"{r3.goswamiRelErr:+.2f}"
            macros[f"gos.{tag}.r3.Gdyn"] = f"{r3.goswamiDynamicRelErr:+.2f}"
            if abs(r3.goswamiDynamicRelErr) > 0:
                macros[f"gos.{tag}.r3.dynGain"] = f"{abs(r3.goswamiRelErr / r3.goswamiDynamicRelErr):.1f}"
    # Max dynamic error at rho=1 across Eckart, asymmetric Eckart, and Lorentz^-2 (alpha=12)
    r1_exact_set = [
        abs(find_row(s, 12.0, 1.0).goswamiDynamicRelErr)
        for s in ("eckart", "asym-eckart-0.5", "asym-eckart-1.0", "lorentz2")
        if find_row(s, 12.0, 1.0) is not None
    ]
    if r1_exact_set:
        macros["gos.a12.r1.maxDynExact"] = f"{max(r1_exact_set):.2f}"

    # Dual-crossover KIE macros
    for tag, sys_name in (
        ("kieEck", "kie-eckart"),
        ("kieAsym", "kie-asym-eckart"),
        ("kieGau", "kie-gaussian"),
    ):
        r70 = find_row(sys_name, 8.0, 1.0 / 0.70)
        if r70 is not None:
            macros[f"gos.{tag}.t070.inst"] = f"{r70.instantonRelErr:+.1f}"
            macros[f"gos.{tag}.t070.kemble"] = f"{r70.kembleRelErr:+.2f}"
            macros[f"gos.{tag}.t070.G"] = f"{r70.goswamiRelErr:+.2f}"
        gap_rows = [
            r
            for r in by_key.get((sys_name, 8.0), [])
            if 0.99 <= r.rho <= 1.35  # 0.74 <= T/TcH <= 1.01
        ]
        if gap_rows:
            macros[f"gos.{tag}.gap.maxG"] = f"{max(abs(r.goswamiRelErr) for r in gap_rows):.2f}"
            macros[f"gos.{tag}.gap.maxKemble"] = f"{max(abs(r.kembleRelErr) for r in gap_rows):.1f}"

    # 18-DOF CBE macros (MCTDH baseline read directly from data/cbe-rate.json)
    cbe_rate_path = REPO / "records" / "data" / "cbe-rate.json"
    cbe_mctdh_base = (
        float(json.loads(cbe_rate_path.read_text())["rates"]["300"]["ratio_to_beyer_mctdh"])
        if cbe_rate_path.is_file()
        else float("nan")
    )
    cbe_by_t = {round(row["T"], 1): row for row in cbe_txt}
    family_txt = REPO / "records" / "benchmarks" / "goswami_factor_multisystem.txt"
    if family_txt.is_file():
        for line in family_txt.read_text().splitlines():
            if line.startswith("cbe.family "):
                fam = dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv and "[" not in kv)
                macros["gos.cbe.family.nodes"] = fam["nodes"]
                macros["gos.cbe.family.forces"] = f"{int(fam['forces']):,}".replace(",", "{,}")
                macros["gos.cbe.family.hvps"] = f"{int(fam['hvps']):,}".replace(",", "{,}")
    if cbe_rate_path.is_file() and 250.0 in cbe_by_t and cbe_by_t[250.0]["ln_g"] is not None:
        base250 = float(json.loads(cbe_rate_path.read_text())["rates"]["250"]["ratio_to_beyer_mctdh"])
        macros["gos.cbe.t250.mctdhRatio"] = f"{base250 * math.exp(cbe_by_t[250.0]['ln_g']):.2f}"
    if 300.0 in cbe_by_t and cbe_by_t[300.0]["ln_g"] is not None:
        g300 = math.exp(cbe_by_t[300.0]["ln_g"])
        macros["gos.cbe.t300.lnG"] = f"{cbe_by_t[300.0]['ln_g']:+.3f}"
        macros["gos.cbe.t300.G"] = f"{g300:.3f}"
        if math.isfinite(cbe_mctdh_base):
            macros["gos.cbe.t300.baseMctdh"] = f"{cbe_mctdh_base:.2f}"
            macros["gos.cbe.t300.mctdhRatio"] = f"{cbe_mctdh_base * g300:.2f}"
    if 250.0 in cbe_by_t and cbe_by_t[250.0]["ln_g"] is not None:
        macros["gos.cbe.t250.G"] = f"{math.exp(cbe_by_t[250.0]['ln_g']):.3f}"
    if 320.0 in cbe_by_t and 330.0 in cbe_by_t:
        r320, r330 = cbe_by_t[320.0], cbe_by_t[330.0]
        macros["gos.cbe.t320.base"] = f"{r320['base']:.3f}"
        macros["gos.cbe.t330.base"] = f"{r330['base']:.3f}"
        macros["gos.cbe.t320.up"] = f"{r320['base'] + r320['ln_g']:.3f}"
        macros["gos.cbe.t330.up"] = f"{r330['base'] + r330['ln_g']:.3f}"
    tc_row = min(cbe_txt, key=lambda r: abs(r["rho"] - 1.0)) if cbe_txt else None
    if tc_row is not None:
        macros["gos.cbe.tcK"] = f"{tc_row['T']:.1f}"
        macros["gos.cbe.tc.kappa"] = f"{math.exp(tc_row['log_flux']):.2f}"
    if 351.0 in cbe_by_t and cbe_by_t[351.0]["bell"] is not None:
        macros["gos.cbe.t351.bellKappa"] = f"{math.exp(cbe_by_t[351.0]['bell']):.1f}"
        macros["gos.cbe.t351.gKappa"] = f"{math.exp(cbe_by_t[351.0]['log_flux']):.2f}"

    # 1) Table: 1D barriers (si-goswami-factor.tex) — strictly zero-parameter G and G_dyn
    barrier_blocks = [
        (r"Eckart (\(\alpha=6\))", "eckart", 6.0, [0.8, 1.0, 1.2, 2.0, 3.0, 6.0]),
        (r"Eckart (\(\alpha=12\))", "eckart", 12.0, [0.8, 1.0, 1.2, 2.0, 3.0, 6.0]),
        (r"Asym.\ Eckart (\(\Delta V=-0.5,\;\alpha=12\))", "asym-eckart-0.5", 12.0, [0.8, 1.0, 1.2, 2.0, 3.0]),
        (r"Asym.\ Eckart (\(\Delta V=-1.0,\;\alpha=12\))", "asym-eckart-1.0", 12.0, [0.8, 1.0, 1.2, 2.0, 3.0]),
        (r"Gaussian (\(\alpha=6\))", "gaussian", 6.0, [0.8, 1.0, 1.2, 1.5, 2.0, 3.0]),
        (r"Gaussian (\(\alpha=12\))", "gaussian", 12.0, [0.8, 1.0, 1.2, 1.5, 2.0, 3.0]),
        (r"Broad-sech (\(\alpha=12\))", "broad-sech", 12.0, [0.8, 1.0, 1.2, 2.0, 3.0]),
        (r"Lorentz\(^{-2}\) (\(\alpha=12\))", "lorentz2", 12.0, [0.8, 1.0, 1.2, 2.0, 3.0]),
    ]
    tlines = []
    for idx, (label, sys_name, alpha, rhos) in enumerate(barrier_blocks):
        if idx > 0:
            tlines.append(r"\midrule")
        for rho_t in rhos:
            r = find_row(sys_name, alpha, rho_t)
            if r is None:
                continue
            tier_s = r.dynamicTier if r.dynamicTier else "--"
            tlines.append(
                f"{label} & \\({r.rho:.2f}\\) & \\({r.lnKappaExact:.4f}\\) & "
                f"{fmt_pct(r.instantonRelErr, r.instantonRefused)} & "
                f"{fmt_pct(r.kembleRelErr)} & "
                f"{fmt_pct(r.goswamiRelErr)} & "
                f"{fmt_pct(r.goswamiDynamicRelErr)} & \\texttt{{{tex_escape(tier_s)}}} \\\\"
            )
    (TABLES / "si-goswami-factor.tex").write_text("\n".join(tlines) + "\n")

    # Optional Stan NUTS + Meng-Wong Bridge Sampling cross-check table
    stan_path = BENCH_ROOT / "dynamic_goswami_stan_validation.json"
    if stan_path.is_file():
        stan_doc = json.loads(stan_path.read_text())
        checks = stan_doc.get("eckart_stan_bridge_crosschecks", [])
        slines = []
        for idx_c, c in enumerate(checks):
            if idx_c == 5:
                slines.append(r"\midrule")
            slines.append(
                f"Eckart (\\(\\alpha={c['alpha']:.0f}\\)) & \\({c['rho']:.1f}\\) & "
                f"\\({c['ln_kappa_exact']:.5f}\\) & \\({c['ln_kappa_rust_dyn']:.5f}\\) & "
                f"\\({c['ln_kappa_stan_bridge']:.5f}\\) & \\({c['stan_vs_rust_pct']:+.2f}\\%\\) & "
                f"\\num{{{c['stan_bridge_rrmse']:.2e}}} & \\({c['rust_k_hat']:+.2f}\\) & "
                f"\\texttt{{{tex_escape(c['rust_tier'])}}} \\\\"
            )
        (TABLES / "si-goswami-stan.tex").write_text("\n".join(slines) + "\n")
        if checks:
            macros["gos.stan.maxDiffPct"] = f"{max(abs(c['stan_vs_rust_pct']) for c in checks):.2f}"
            macros["gos.stan.maxRrmse"] = f"{100.0 * max(c['stan_bridge_rrmse'] for c in checks):.2f}"
            macros["gos.stan.count"] = str(len(checks))

    # 2) Table: Dual-crossover H/D KIE (si-goswami-kie.tex)
    kie_blocks = [
        ("Symmetric Eckart", "kie-eckart"),
        (r"Asymmetric Eckart (\(\Delta V=-0.5\))", "kie-asym-eckart"),
        ("Non-Eckart Gaussian", "kie-gaussian"),
    ]
    klines = []
    select_tr = [0.40, 0.60, 0.70, 0.80, 0.90, 1.00, 1.15]
    for idx, (label, sys_name) in enumerate(kie_blocks):
        if idx > 0:
            klines.append(r"\midrule")
        for tr in select_tr:
            r = find_row(sys_name, 8.0, 1.0 / tr)
            if r is None:
                continue
            bell_s = "div" if not math.isfinite(r.bellRelErr) else fmt_pct(r.bellRelErr)
            klines.append(
                f"{label} & \\({tr:.2f}\\) & \\({r.lnKappaBase:.3f}\\) & "
                f"{bell_s} & "
                f"{fmt_pct(r.instantonRelErr, r.instantonRefused)} & "
                f"{fmt_pct(r.kembleRelErr)} & "
                f"{fmt_pct(r.goswamiRelErr)} & "
                f"{fmt_pct(r.goswamiDynamicRelErr)} \\\\"
            )
    (TABLES / "si-goswami-kie.tex").write_text("\n".join(klines) + "\n")

    # 3) Table: 18-DOF H+CH4 CBE & 2D proton well (si-goswami-cbe.tex)
    clines = []
    for row in cbe_txt:
        base_s = "--" if row["base"] is None else f"\\({row['base']:.4f}\\)"
        bell_s = "div" if row["bell"] is None else f"\\({row['bell']:.4f}\\)"
        lng_s = "--" if row["ln_g"] is None else f"\\({row['ln_g']:+.4f}\\)"
        up_s = (
            f"\\({row['log_flux']:.4f}\\)\\textsuperscript{{a}}"
            if row["base"] is None or row["ln_g"] is None
            else f"\\({row['base'] + row['ln_g']:.4f}\\)"
        )
        clines.append(
            f"\\(\\mathrm{{H+CH_4}}\\) (18-DOF) & \\({row['T']:.1f}\\) & \\({row['rho']:.4f}\\) & "
            f"{base_s} & {bell_s} & {lng_s} & {up_s} & \\num{{{row['bar']:.2e}}} \\\\"
        )
    if proton_txt:
        clines.append(r"\midrule")
        for row in proton_txt:
            base_s = "--" if row["base"] is None else f"\\({row['base']:.3f}\\)"
            lng_s = "--" if row["ln_g"] is None else f"\\({row['ln_g']:+.4f}\\)"
            up_s = (
                "--"
                if row["base"] is None or row["ln_g"] is None
                else f"\\({row['base'] + row['ln_g']:.3f}\\)"
            )
            clines.append(
                f"Coupled 2D well & \\({row['T']:.1f}\\) & \\({row['rho']:.4f}\\) & "
                f"{base_s} & div & {lng_s} & {up_s} & \\num{{{row['bar']:.2e}}} \\\\"
            )
    (TABLES / "si-goswami-cbe.tex").write_text("\n".join(clines) + "\n")


# ---------------------------------------------------------------------------
# Figure 1 (Main): Chirped imaginary-time map, GP surrogate & det3 convergence
# ---------------------------------------------------------------------------
def make_fig_chirped_map(macros: dict[str, str]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.55))

    # (a) Goswami deformed-cosine hyperbolic map vs uniform and pure sinh
    ax = axes[0]
    u = np.linspace(0.0, 1.0, 400)
    alpha = 4.5
    tau_unif = u
    tau_sinh = np.sinh(alpha * u) / np.sinh(alpha)
    d1, d2 = 0.25, 0.05
    theta_g = u - (d1 / math.pi) * np.sin(math.pi * u) - (d2 / (2.0 * math.pi)) * np.sin(2.0 * math.pi * u)
    tau_gos = np.sinh(alpha * theta_g) / np.sinh(alpha)

    ax.plot(u, tau_unif, "--", color=GREY, lw=1.0, label="uniform")
    ax.plot(u, tau_sinh, "-.", color=SKY, lw=1.1, label=r"pure $\sinh$")
    ax.plot(u, tau_gos, "-", color=TEAL, lw=1.35, label="deformed cosine")
    u_nodes = np.linspace(0.0, 1.0, 13)
    th_n = u_nodes - (d1 / math.pi) * np.sin(math.pi * u_nodes) - (d2 / (2.0 * math.pi)) * np.sin(2.0 * math.pi * u_nodes)
    tau_n = np.sinh(alpha * th_n) / np.sinh(alpha)
    ax.plot(u_nodes, tau_n, "o", color=TEAL, ms=2.6, zorder=4)
    ax.axhspan(0.0, 0.14, color=BAND, lw=0, zorder=0)
    ax.text(0.97, 0.03, "barrier core", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=INK)
    label_end(ax, 0.56, 0.56, "uniform", GREY, dx=-4, dy=7, ha="right", va="bottom")
    label_end(ax, 0.68, np.sinh(alpha * 0.68) / np.sinh(alpha), r"pure $\sinh$", SKY, dx=-8, dy=11, ha="right", va="bottom")
    label_end(ax, 0.78, tau_gos[int(0.78 * 399)], "Goswami\nchirp", TEAL, dx=7, dy=-6, ha="left", va="center")
    ax.set_xlabel(r"auxiliary phase $u$")
    ax.set_ylabel(r"half-period $\tau(u)/(\beta/2)$")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.02, 1.04)
    figstyle.panel_label(ax, "(a)", x=-0.20)

    # (b) Chirped vs uniform GP curvature interpolation of W(tau) = 4 - 6 sech^2(tau)
    # Length scales fitted directly by exact marginal log-likelihood (zero hardcoded values)
    ax = axes[1]
    t_half = 18.0
    tau_grid = np.linspace(0.0, t_half, 600)
    w_true = 4.0 - 6.0 / np.cosh(tau_grid) ** 2

    def fit_and_predict_rbf(x_train, y_train, x_test, jitter=1e-10):
        n = len(x_train)
        def neg_mll(log_ell: float) -> float:
            ell = math.exp(log_ell)
            d_tt = (x_train[:, None] - x_train[None, :]) / ell
            k_tt = np.exp(-0.5 * d_tt**2) + jitter * np.eye(n)
            try:
                L = np.linalg.cholesky(k_tt)
            except np.linalg.LinAlgError:
                return 1e12
            v = np.linalg.solve(L, y_train)
            sf2 = max(float(np.dot(v, v)) / n, 1e-30)
            logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
            return 0.5 * n * math.log(sf2) + 0.5 * logdet
        res = minimize_scalar(neg_mll, bounds=(-2.5, 2.0), method="bounded")
        ell_opt = math.exp(float(res.x))
        d_tt = (x_train[:, None] - x_train[None, :]) / ell_opt
        k_tt = np.exp(-0.5 * d_tt**2) + jitter * np.eye(n)
        d_st = (x_test[:, None] - x_train[None, :]) / ell_opt
        k_st = np.exp(-0.5 * d_st**2)
        return k_st @ np.linalg.solve(k_tt, y_train), ell_opt

    tau_u = np.linspace(0.0, t_half, 11)
    xi_u_tr = np.cos(math.pi * tau_u / t_half)
    xi_u_te = np.cos(math.pi * tau_grid / t_half)
    w_gp_unif, _ell_u = fit_and_predict_rbf(xi_u_tr, 4.0 - 6.0 / np.cosh(tau_u) ** 2, xi_u_te)

    u_tr = np.linspace(0.0, 1.0, 11)
    th_tr = u_tr - (d1 / math.pi) * np.sin(math.pi * u_tr) - (d2 / (2.0 * math.pi)) * np.sin(2.0 * math.pi * u_tr)
    tau_c = t_half * np.sinh(alpha * th_tr) / np.sinh(alpha)
    tau_dense = t_half * tau_gos
    u_of_tau = np.interp(tau_grid, tau_dense, u)
    xi_c_tr = np.cos(math.pi * u_tr)
    xi_c_te = np.cos(math.pi * u_of_tau)
    w_gp_chirp, ell_c = fit_and_predict_rbf(xi_c_tr, 4.0 - 6.0 / np.cosh(tau_c) ** 2, xi_c_te)

    err_unif = float(np.max(np.abs(w_gp_unif - w_true)))
    err_chirp = float(np.max(np.abs(w_gp_chirp - w_true)))
    gain_gp = err_unif / max(err_chirp, 1e-30)
    macros["chirp.gp.unifErr"] = f"{err_unif:.2f}"
    macros["chirp.gp.unifErr4"] = f"{err_unif:.4f}"
    macros["chirp.gp.chirpEll"] = f"{ell_c:.4f}"
    macros["chirp.gp.chirpErr"] = rf"\num{{{err_chirp:.2e}}}"
    macros["chirp.gp.gain"] = rf"\num{{{gain_gp:.2e}}}".replace("e+0", "e").replace("e+", "e")

    ax.plot(tau_grid, w_true, "-", color=INK, lw=1.2, label="exact", zorder=2)
    ax.plot(tau_grid, w_gp_unif, "--", color=CORAL, lw=1.1, label="uniform GP", zorder=3)
    ax.plot(tau_grid, w_gp_chirp, ":", color=TEAL, lw=1.6, label="chirped GP", zorder=4)
    ax.plot(tau_u, 4.0 - 6.0 / np.cosh(tau_u) ** 2, "s", color=CORAL, mfc="white", ms=3.0, zorder=5)
    ax.plot(tau_c, 4.0 - 6.0 / np.cosh(tau_c) ** 2, "o", color=TEAL, ms=2.6, zorder=6)
    ax.set_xlim(0.0, 8.0)
    # Show the overshoot between uniform samples as well as the training nodes.
    displayed = tau_grid <= 8.0
    curves = np.stack((w_true, w_gp_unif, w_gp_chirp))[:, displayed]
    ax.set_ylim(float(curves.min()) - 0.6, float(curves.max()) + 0.6)
    ax.set_xlabel(r"imaginary time $\tau$ ($T_{\mathrm{half}}=18$)")
    ax.set_ylabel(r"curvature $W(\tau)$")
    exp_c = int(math.floor(math.log10(err_chirp)))
    man_c = err_chirp / (10.0 ** exp_c)
    ax.text(
        0.97,
        0.04,
        "11 nodes:\n"
        rf"$\max|\Delta W|_{{\mathrm{{unif}}}} = {err_unif:.2f}$" "\n"
        rf"$\max|\Delta W|_{{\mathrm{{chirp}}}} = {man_c:.1f}\times 10^{{{exp_c}}}$",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.2,
        color=INK,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.2},
    )
    label_end(ax, 2.8, w_gp_unif[np.argmin(np.abs(tau_grid - 2.8))], "uniform GP", CORAL, dx=7, dy=-1, ha="left")
    ax.text(0.97, 0.74, "chirped GP and\nanalytic curve", color=TEAL,
            ha="right", va="center", transform=ax.transAxes, fontsize=6.2)
    figstyle.panel_label(ax, "(b)", x=-0.20)

    # (c) Real det3 convergence & certified tail indicator from workprec-replay.txt
    ax = axes[2]
    replay = BENCH_ROOT / "chirped_hill_tail" / "workprec-replay.txt"
    b40, b160 = [], []
    for line in replay.read_text().splitlines():
        m = re.match(
            r"beta=([\d.]+)\s+chirp\s+N=\s*(\d+).*err det3 long=([\deE.+-]+).*indicator eta long=([\deE.+-]+)",
            line.strip(),
        )
        if m:
            row = (int(m.group(2)), abs(float(m.group(3))), abs(float(m.group(4))))
            if float(m.group(1)) < 100.0:
                b40.append(row)
            else:
                b160.append(row)
    ns40 = np.array([r[0] for r in b40], float)
    err40 = np.array([r[1] for r in b40], float)
    eta40 = np.array([r[2] for r in b40], float)
    ns160 = np.array([r[0] for r in b160], float)
    err160 = np.array([r[1] for r in b160], float)
    eta160 = np.array([r[2] for r in b160], float)

    ax.loglog(ns40, eta40, "s--", color=MAGENTA, mfc="white", ms=3.0, lw=0.95)
    ax.loglog(ns160, eta160, "^:", color=CORAL, mfc="white", ms=3.0, lw=0.95)
    ax.loglog(ns40, err40, "o-", color=TEAL, ms=3.2, lw=1.15)
    ax.loglog(ns160, err160, "D--", color=SKY, mfc="white", ms=2.8, lw=1.0)
    # O(N^-5) guide
    guide_n = np.array([20.0, 110.0])
    guide_y = 2.0e-6 * (guide_n / 20.0) ** (-5.0)
    ax.loglog(guide_n, guide_y, color=GREY, ls="-.", lw=0.8)
    label_end(ax, 38.0, 2.0e-6 * (38.0 / 20.0) ** (-5.0), r"$N^{-5}$", GREY, dx=-5, dy=-6, ha="right", va="top")
    label_end(ax, 64.0, eta40[4], r"tail $\eta$ ($\beta=40,160$)", MAGENTA, dx=-4, dy=-10, ha="right", va="top")
    label_end(ax, 64.0, err40[4], r"$\det_3$ error", TEAL, dx=5, dy=7, ha="left", va="bottom")
    ax.set_xlabel(r"chirped basis $N$")
    ax.set_ylabel(r"$|\Delta\ln\det_3|$, tail $\eta$")
    ax.set_xlim(13, 160)
    ax.set_ylim(1e-10, 3e-2)
    ax.set_xticks([16, 32, 64, 128])
    ax.set_xticklabels(["16", "32", "64", "128"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=6))
    ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=50))
    ax.yaxis.set_minor_formatter(NullFormatter())
    figstyle.panel_label(ax, "(c)", x=-0.22)

    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.18, top=0.92, wspace=0.33)
    save_pub(fig, "fig-chirped-map.pdf")


# ---------------------------------------------------------------------------
# Figure 2 (Main): Flagship 4-panel Goswami factor proof across systems
# ---------------------------------------------------------------------------
def make_fig_goswami_factor(rep_multi, cbe_txt: list[dict]) -> None:
    if rep_multi is None:
        return
    by_key: dict[tuple[str, float], list] = defaultdict(list)
    for r in rep_multi.rows:
        by_key[(r.system, round(r.alpha, 2))].append(r)

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 4.7))

    # (a) Multi-barrier |rel err| vs rho at alpha=12
    ax = axes[0, 0]
    barrier_curves = [
        ("eckart", 12.0, TEAL, "o", "Eckart"),
        ("asym-eckart-1.0", 12.0, SKY, "s", r"Asym. Eckart ($\Delta V=-1$)"),
        ("broad-sech", 12.0, AMBER, "^", "Broad-sech"),
        ("lorentz2", 12.0, MAGENTA, "D", r"Lorentz$^{-2}$ ($x^{-4}$)"),
        ("gaussian", 12.0, CORAL, "v", "Gaussian"),
    ]
    # Show reference Kemble and Instanton bands on Eckart a=12 + Bell divergence
    eck = sorted(by_key[("eckart", 12.0)], key=lambda r: r.rho)
    eck_f = [r for r in eck if r.rho <= 3.05]
    ax.semilogy(
        [r.rho for r in eck_f],
        [abs(r.kembleRelErr) for r in eck_f],
        "--",
        color=GREY,
        lw=1.1,
        label="Kemble ($W_2=0$)",
    )
    inst_pts = [(r.rho, abs(r.instantonRelErr)) for r in eck_f if not r.instantonRefused and math.isfinite(r.instantonRelErr)]
    ax.semilogy(
        [p[0] for p in inst_pts],
        [p[1] for p in inst_pts],
        ":",
        color=INK,
        lw=1.15,
        marker="x",
        ms=3.5,
        label="Instanton",
    )
    bell_pts = [(r.rho, abs(r.bellRelErr)) for r in eck_f if math.isfinite(r.bellRelErr)]
    if bell_pts:
        ax.semilogy([p[0] for p in bell_pts], [p[1] for p in bell_pts], "-.", color=GREY, lw=0.9, marker="+", ms=4.0)
        label_end(ax, bell_pts[-1][0], bell_pts[-1][1], "Bell", GREY, dx=-5, dy=-2, ha="right", va="top", size=6.4)

    for sys_name, alpha, col, mk, lbl in barrier_curves:
        rows = sorted([r for r in by_key[(sys_name, alpha)] if r.rho <= 3.05], key=lambda r: r.rho)
        xs = [r.rho for r in rows]
        ys = [max(abs(r.goswamiRelErr), 3e-4) for r in rows]
        ax.semilogy(xs, ys, marker=mk, color=col, lw=1.15, ms=3.0, label=lbl)

    ax.axvline(1.0, color=INK, lw=0.6, ls=(0, (1.5, 1.5)))
    ax.annotate(
        r"$\rho=1$ ($T_c$)",
        (1.0, 0.96),
        xycoords=blended_transform_factory(ax.transData, ax.transAxes),
        xytext=(3, 0),
        textcoords="offset points",
        fontsize=6.5,
        color=INK,
        va="top",
    )
    k_a12 = [abs(r.kembleRelErr) for s, a, _, _, _ in barrier_curves for r in by_key[(s, a)] if r.rho <= 3.05]
    k_lo_a12, k_hi_a12 = min(k_a12), max(k_a12)
    label_end(ax, 2.05, max(abs(r.kembleRelErr) for r in eck_f), f"Kemble & Instanton ({k_lo_a12:.0f} to {k_hi_a12:.0f}%)", GREY, dx=0, dy=8, ha="center", va="bottom", size=6.1)
    ax.set_xlabel(r"reduced inverse temperature $\rho = \beta/\beta_c$")
    ax.set_ylabel(r"$|\Delta\kappa/\kappa_{\mathrm{exact}}|$ (%)")
    ax.set_xlim(0.55, 3.1)
    ax.set_ylim(2e-7, 3e2)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.88,
        loc="lower left",
        ncol=2,
        fontsize=5.2,
        handlelength=1.25,
        columnspacing=0.50,
        labelspacing=0.22,
    )
    figstyle.panel_label(ax, "(a)", x=-0.16)

    # (b) Dual-crossover H/D KIE across forbidden gap T_c(D) < T < T_c(H)
    ax = axes[0, 1]
    ax.axvspan(1.0 / math.sqrt(2.0), 1.0, color=BAND, lw=0, zorder=0)
    ax.axvline(1.0 / math.sqrt(2.0), color=INK, lw=0.55, ls=":")
    ax.axvline(1.0, color=INK, lw=0.55, ls=":")
    ax.text(
        0.5 * (1.0 / math.sqrt(2.0) + 1.0),
        0.96,
        r"$T_c(\mathrm{D}) < T < T_c(\mathrm{H})$" "\ninstanton undefined",
        transform=blended_transform_factory(ax.transData, ax.transAxes),
        ha="center",
        va="top",
        fontsize=6.0,
        color=INK,
    )
    kie_styles = [
        ("kie-eckart", TEAL, "o", "Eckart"),
        ("kie-asym-eckart", SKY, "s", "Asym. Eckart"),
        ("kie-gaussian", CORAL, "^", "Gaussian"),
    ]
    ke = sorted(by_key[("kie-eckart", 8.0)], key=lambda r: 1.0 / r.rho)
    tr_ke = [1.0 / r.rho for r in ke]
    ax.semilogy(tr_ke, [abs(r.kembleRelErr) for r in ke], "--", color=GREY, lw=1.1, label="Kemble")
    inst_ke = [(1.0 / r.rho, abs(r.instantonRelErr)) for r in ke if not r.instantonRefused and math.isfinite(r.instantonRelErr)]
    ax.semilogy([p[0] for p in inst_ke], [p[1] for p in inst_ke], ":", color=INK, lw=1.15, marker="x", ms=3.5, label="Instanton")
    bell_ke = [(1.0 / r.rho, abs(r.bellRelErr)) for r in ke if math.isfinite(r.bellRelErr)]
    ax.semilogy([p[0] for p in bell_ke], [p[1] for p in bell_ke], "-.", color=GREY, lw=0.95, marker="+", ms=4.0, label="Bell")

    for sys_name, col, mk, lbl in kie_styles:
        rows = sorted(by_key[(sys_name, 8.0)], key=lambda r: 1.0 / r.rho)
        xs = [1.0 / r.rho for r in rows]
        ys = [max(abs(r.goswamiRelErr), 4e-4) for r in rows]
        ax.semilogy(xs, ys, marker=mk, color=col, lw=1.2, ms=3.0, label=f"Goswami $G$ ({lbl})")

    ax.set_xlabel(r"scaled temperature $T / T_c(\mathrm{H})$")
    ax.set_ylabel(r"$|\Delta\mathrm{KIE}/\mathrm{KIE}_{\mathrm{exact}}|$ (%)")
    ax.set_xlim(0.37, 1.38)
    ax.set_ylim(3e-5, 2.5e2)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.96,
        loc="lower right",
        ncol=2,
        fontsize=5.5,
        handlelength=1.35,
        columnspacing=0.55,
    )
    figstyle.panel_label(ax, "(b)", x=-0.16)

    # (c) 18-DOF H+CH4 CBE across Tc = 340.7 K
    ax = axes[1, 0]
    ts = [r["T"] for r in cbe_txt]
    inst_t = [r["T"] for r in cbe_txt if r["base"] is not None]
    inst_k = [math.exp(r["base"]) for r in cbe_txt if r["base"] is not None]
    up_t = [r["T"] for r in cbe_txt if r["base"] is not None and r["ln_g"] is not None]
    up_k = [math.exp(r["base"] + r["ln_g"]) for r in cbe_txt if r["base"] is not None and r["ln_g"] is not None]
    flux_t = [r["T"] for r in cbe_txt if r["T"] >= 330.0]
    flux_k = [math.exp(r["log_flux"]) for r in cbe_txt if r["T"] >= 330.0]
    bell_t = [r["T"] for r in cbe_txt if r["bell"] is not None]
    bell_k = [math.exp(r["bell"]) for r in cbe_txt if r["bell"] is not None]

    ax.semilogy(inst_t, inst_k, "s--", color=MAGENTA, mfc="white", ms=3.4, lw=1.1, label=r"18-DOF instanton $\kappa_{\mathrm{inst}}$")
    ax.semilogy(bell_t, bell_k, "^-.", color=CORAL, mfc="white", ms=3.6, lw=1.05, label=r"parabolic Bell $\theta/\sin\theta$")
    ax.semilogy(up_t, up_k, "o-", color=TEAL, ms=3.5, lw=1.3, label=r"18-DOF $\kappa_{\mathrm{inst}}\cdot G(\beta)$")
    ax.semilogy(flux_t, flux_k, "D:", color=SKY, ms=3.2, lw=1.15, label=r"Goswami flux $I_G(\beta)$")
    tc_cbe = min(cbe_txt, key=lambda r: abs(r["rho"] - 1.0))["T"]
    r_330 = next((r for r in cbe_txt if abs(r["T"] - 330.0) < 0.2), None)
    r_300 = next((r for r in cbe_txt if abs(r["T"] - 300.0) < 0.2), None)
    cbe_rate_doc = json.loads((REPO / "records" / "data" / "cbe-rate.json").read_text())
    mctdh_base_300 = float(cbe_rate_doc["rates"]["300"]["ratio_to_beyer_mctdh"])

    ax.axvline(tc_cbe, color=INK, lw=0.6, ls=(0, (1.5, 1.5)))
    ax.annotate(
        rf"$T_c={tc_cbe:.1f}\,\mathrm{{K}}$",
        (tc_cbe, 0.04),
        xycoords=blended_transform_factory(ax.transData, ax.transAxes),
        xytext=(3, 0),
        textcoords="offset points",
        fontsize=6.3,
        color=INK,
        va="bottom",
    )
    if r_330 and r_330["base"] is not None:
        ax.annotate(
            "caustic\nupturn",
            xy=(r_330["T"], math.exp(r_330["base"])),
            xytext=(292.0, 28.0),
            arrowprops={"arrowstyle": "->", "color": MAGENTA, "lw": 0.65},
            fontsize=6.2,
            color=MAGENTA,
            ha="center",
        )
    if r_300 and r_300["base"] is not None and r_300["ln_g"] is not None:
        mctdh_up_300 = mctdh_base_300 * math.exp(r_300["ln_g"])
        ax.annotate(
            rf"$300\,\mathrm{{K}}$: ${mctdh_base_300:.2f}\to {mctdh_up_300:.2f}\times$ MCTDH",
            xy=(r_300["T"], math.exp(r_300["base"] + r_300["ln_g"])),
            xytext=(266.0, 2.85),
            arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 0.65},
            fontsize=6.0,
            color=TEAL,
            ha="center",
        )
    ax.set_xlabel(r"temperature $T$ (K)")
    ax.set_ylabel(r"tunneling factor $\kappa$ ($\mathrm{H+CH_4}$)")
    ax.set_xlim(192, 470)
    ax.set_ylim(2.0, 4.0e2)
    ax.legend(frameon=False, loc="upper right", fontsize=5.8, handlelength=1.45)
    figstyle.panel_label(ax, "(c)", x=-0.16)

    # (d) Exponential G vs zero-parameter dynamic Split-Laplace/PSIS/Bridge G_dyn
    ax = axes[1, 1]
    deep_specs = [
        ("gaussian", 6.0, CORAL, "o", r"Gaussian ($\alpha=6$)"),
        ("gaussian", 12.0, MAGENTA, "s", r"Gaussian ($\alpha=12$)"),
        ("lorentz2", 8.0, TEAL, "^", r"Lorentz$^{-2}$ ($\alpha=8$)"),
    ]
    for sys_name, alpha, col, mk, lbl in deep_specs:
        rows = sorted([r for r in by_key[(sys_name, alpha)] if 0.79 <= r.rho <= 3.05], key=lambda r: r.rho)
        xs = [r.rho for r in rows]
        yg = [max(abs(r.goswamiRelErr), 2e-3) for r in rows]
        yd = [max(abs(r.goswamiDynamicRelErr), 2e-3) for r in rows]
        ax.semilogy(xs, yg, ":", color=col, lw=1.05, alpha=0.85)
        ax.semilogy(xs, yd, "-", marker=mk, color=col, ms=3.2, lw=1.35, label=f"{lbl}: $G_{{\\mathrm{{dyn}}}}$")
    ax.plot([], [], ":", color=INK, lw=1.05, label=r"$G$ (static $W_2$)")
    ax.axvline(1.0, color=INK, lw=0.6, ls=(0, (1.5, 1.5)))
    g12_r3 = next((r for r in by_key[("gaussian", 12.0)] if abs(r.rho - 3.0) < 0.02), None)
    if g12_r3 is not None and abs(g12_r3.goswamiDynamicRelErr) > 0:
        g12_gain = abs(g12_r3.goswamiRelErr / g12_r3.goswamiDynamicRelErr)
        g12_err = abs(g12_r3.goswamiDynamicRelErr)
        ax.annotate(
            rf"${g12_gain:.0f}\times$ less" f"\n({g12_err:.2f}%)",
            xy=(g12_r3.rho, g12_err),
            xytext=(2.58, 0.14),
            arrowprops={"arrowstyle": "->", "color": MAGENTA, "lw": 0.65},
            fontsize=6.0,
            color=MAGENTA,
            ha="center",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.8},
        )
    ax.set_xlabel(r"reduced inverse temperature $\rho = \beta/\beta_c$")
    ax.set_ylabel(r"$|\Delta\kappa/\kappa_{\mathrm{exact}}|$ (%)")
    ax.set_xlim(0.75, 3.12)
    ax.set_ylim(2.0e-4, 1.5e2)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, loc="lower left", ncol=2, fontsize=5.2, handlelength=1.35, columnspacing=0.55)
    figstyle.panel_label(ax, "(d)", x=-0.16)

    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.09, top=0.96, wspace=0.25, hspace=0.33)
    save_pub(fig, "fig-goswami-factor.pdf")


# ---------------------------------------------------------------------------
# Figure 3 (Main): Unified Ruhi-theme CPU/GPU scaling (upgraded snellius-cpu-gpu-scaling.pdf)
# ---------------------------------------------------------------------------
def make_scaling_figure(
    rep_lap,
    rep_h100,
    rep_a100,
    gpr_h100: Path,
    gpr_a100: Path,
    gpr_elja: Path,
) -> None:
    if rep_lap is None and rep_h100 is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.55))

    # (a) Genoa 192-core strong scaling
    ax = axes[0]
    if rep_lap is not None:
        by_sys: dict[str, list] = {}
        for e in rep_lap.entries:
            if e.ladderRungs > 0 and "6-DOF" not in e.system:
                by_sys.setdefault(e.system, []).append(e)
        styles = {
            "CH4": (TEAL, "o", r"$\mathrm{H+CH_4}$"),
            "Malo": (SKY, "s", "Malonaldehyde"),
            "Ta": (MAGENTA, "^", r"$\mathrm{H/Ta(110)}$"),
        }
        ax.loglog([1, 192], [1, 192], "--", color=GREY, lw=0.85, label="ideal linear")
        for sys_name, rows in by_sys.items():
            rows = sorted(rows, key=lambda r: r.workers)
            xs = [r.workers for r in rows]
            ys = [r.ladderSpeedup for r in rows]
            key = "CH4" if "CH4" in sys_name else ("Malo" if "Malo" in sys_name else "Ta")
            c, mk, lbl = styles[key]
            ax.loglog(xs, ys, marker=mk, ms=3.2, lw=1.2, color=c, label=lbl)
        ax.set_xlabel("EPYC Genoa workers")
        ax.set_ylabel("192-rung ladder speedup")
        ax.set_xlim(0.85, 250)
        ax.set_ylim(0.85, 260)
        ax.legend(frameon=False, loc="upper left", fontsize=6.1, handlelength=1.4)
        ax.text(0.97, 0.04, r"$\max|\Delta| = 0.0$", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4, color=INK)
    figstyle.panel_label(ax, "(a)", x=-0.20)

    # (b) Spectral-instanton runtime cuSOLVER eigensolve speedup
    ax2 = axes[1]
    for label, rep, marker, color in (
        ("H100 (CUDA 13.3)", rep_h100, "s", TEAL),
        ("A100 (CUDA 13.3)", rep_a100, "^", SKY),
    ):
        if rep is None:
            continue
        by_sys: dict[str, dict[str, object]] = {}
        for e in rep.entries:
            if "6-DOF" not in e.system:
                by_sys.setdefault(e.system, {})[e.backend] = e
        pts = []
        for _, bmap in by_sys.items():
            c1, g = bmap.get("cpu-lapack-1t"), bmap.get("gpu-cusolver")
            if c1 and g and g.eigensolveAndTailSeconds > 0:
                pts.append((g.matrixDim, c1.eigensolveAndTailSeconds / g.eigensolveAndTailSeconds))
        pts.sort()
        if pts:
            ax2.plot([p[0] for p in pts], [p[1] for p in pts], marker=marker, ms=3.8, lw=1.25, color=color, label=label)
    ax2.axhline(1.0, color=GREY, ls=":", lw=0.8)
    ax2.set_xlabel(r"Hill matrix order $N \times d$")
    ax2.set_ylabel("eigensolve speedup vs 1-core")
    ax2.legend(frameon=False, loc="upper left", fontsize=6.1, handlelength=1.4)
    figstyle.panel_label(ax2, "(b)", x=-0.20)

    # (c) GPRidge cuSOLVER Cholesky speedup (Snellius H100/A100 vs Elja A100)
    ax3 = axes[2]
    for label, path, marker, color in (
        ("H100 (CUDA 13.3)", gpr_h100, "s", TEAL),
        ("A100 (CUDA 13.3)", gpr_a100, "^", SKY),
        ("A100 (CUDA 12.4)", gpr_elja, "D", CORAL),
    ):
        rows = parse_gpridge_rows(path)
        if not rows:
            continue
        xs = [r["n"] for r in rows]
        ys_chol = [r["chol_cpu"] / r["chol_gpu"] for r in rows]
        ax3.plot(xs, ys_chol, marker=marker, ms=3.6, lw=1.25, color=color, label=label)
    ax3.axhline(1.0, color=GREY, ls=":", lw=0.8)
    ax3.set_xlabel(r"covariance matrix order $n$")
    ax3.set_ylabel("Cholesky speedup vs 16-core")
    ax3.legend(frameon=False, loc="lower right", fontsize=6.1, handlelength=1.4)
    figstyle.panel_label(ax3, "(c)", x=-0.20)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.18, top=0.92, wspace=0.33)
    save_pub(fig, "snellius-cpu-gpu-scaling.pdf")


# ---------------------------------------------------------------------------
# Figure 4 (SI): Multi-system barrier shapes, asymmetric/non-Eckart & 2D proton
# ---------------------------------------------------------------------------
def make_fig_si_goswami_barriers(rep_multi, proton_txt: list[dict]) -> None:
    if rep_multi is None:
        return
    by_key: dict[tuple[str, float], list] = defaultdict(list)
    for r in rep_multi.rows:
        by_key[(r.system, round(r.alpha, 2))].append(r)

    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 4.55))

    # (a) Normalized potential shapes V(x)/V_ts of all 5 1D barrier classes
    ax = axes[0, 0]
    x = np.linspace(-3.5, 3.5, 500)
    v_eck = 1.0 / np.cosh(x) ** 2
    # Exact benchmarked AsymmetricEckart { barrier: 1.0, asymptote: -1.0, width: 1.0 }:
    # V(x) = sech^2(x) - 1 / (1 + exp(-2x)), with top at tanh(x_top) = -0.5, V_ts = 9/16.
    x_top = math.atanh(-0.5)
    v_ts_asym = 9.0 / 16.0
    v_asym = (1.0 / np.cosh(x) ** 2 - 1.0 / (1.0 + np.exp(-2.0 * x))) / v_ts_asym
    v_gau = np.exp(-x * x)
    v_broad = (1.0 + 0.5 * x * x) / np.cosh(x) ** 2
    v_lor = 1.0 / (1.0 + x * x) ** 2

    ax.plot(x, v_eck, "-", color=TEAL, lw=1.2, label="Eckart")
    ax.plot(x - x_top, v_asym, "--", color=SKY, lw=1.2, label=r"Asym. Eckart ($\Delta V/V_0=-1$)")
    ax.plot(x, v_broad, "-.", color=AMBER, lw=1.2, label="Broad-sech")
    ax.plot(x, v_lor, ":", color=MAGENTA, lw=1.4, label=r"Lorentz$^{-2}$ ($x^{-4}$)")
    ax.plot(x, v_gau, "-", color=CORAL, lw=1.0, alpha=0.85, label="Gaussian")
    ax.axhline(0.0, color=GREY, lw=0.5, ls=":")
    ax.set_xlabel(r"reaction coordinate $x - x_\ddagger$")
    ax.set_ylabel(r"normalized barrier $V(x)/V_\ddagger$")
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-1.90, 1.15)
    ax.legend(frameon=False, loc="lower left", fontsize=5.5, handlelength=1.4)
    figstyle.panel_label(ax, "(a)", x=-0.16)

    # (b) Asymmetric Eckart (-0.5 and -1.0, alpha=6 and 12) signed relative error
    ax = axes[0, 1]
    asym_specs = [
        ("asym-eckart-0.5", 6.0, SKY, "o", r"$\Delta V=-0.5,\;\alpha=6$"),
        ("asym-eckart-0.5", 12.0, TEAL, "s", r"$\Delta V=-0.5,\;\alpha=12$"),
        ("asym-eckart-1.0", 6.0, CORAL, "^", r"$\Delta V=-1.0,\;\alpha=6$"),
        ("asym-eckart-1.0", 12.0, MAGENTA, "D", r"$\Delta V=-1.0,\;\alpha=12$"),
    ]
    for sys_name, alpha, col, mk, lbl in asym_specs:
        rows = sorted(by_key[(sys_name, alpha)], key=lambda r: r.rho)
        xs = [r.rho for r in rows]
        ax.semilogy(xs, [max(abs(r.goswamiRelErr), 2e-4) for r in rows], "-", marker=mk, color=col, ms=3.0, lw=1.15, label=f"$G$: {lbl}")
        ax.semilogy(xs, [abs(r.kembleRelErr) for r in rows], ":", color=col, lw=0.85, alpha=0.7)
    asym_k = [abs(r.kembleRelErr) for s, a, _, _, _ in asym_specs for r in by_key[(s, a)]]
    ax.axvline(1.0, color=INK, lw=0.6, ls=(0, (1.5, 1.5)))
    ax.text(0.23, 0.78, f"dotted: Kemble ({min(asym_k):.0f} to {max(asym_k):.0f}%)\nsolid: Goswami $G$", transform=ax.transAxes, ha="left", va="top", fontsize=5.8, color=INK)
    ax.set_xlabel(r"$\rho = \beta/\beta_c$")
    ax.set_ylabel(r"$|\Delta\kappa/\kappa_{\mathrm{exact}}|$ (%)")
    ax.set_xlim(0.55, 3.1)
    ax.set_ylim(5e-5, 65.0)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.95,
        loc="lower left",
        fontsize=5.4,
        handlelength=1.35,
    )
    figstyle.panel_label(ax, "(b)", x=-0.16)

    # (c) Non-Eckart broad-sech & lorentz2 (alpha=8, 12)
    ax = axes[1, 0]
    ne_specs = [
        ("broad-sech", 8.0, AMBER, "o", r"Broad-sech ($\alpha=8$)"),
        ("broad-sech", 12.0, TEAL, "s", r"Broad-sech ($\alpha=12$)"),
        ("lorentz2", 8.0, CORAL, "^", r"Lorentz$^{-2}$ ($\alpha=8$)"),
        ("lorentz2", 12.0, MAGENTA, "D", r"Lorentz$^{-2}$ ($\alpha=12$)"),
    ]
    for sys_name, alpha, col, mk, lbl in ne_specs:
        rows = sorted(by_key[(sys_name, alpha)], key=lambda r: r.rho)
        xs = [r.rho for r in rows]
        ax.semilogy(xs, [max(abs(r.goswamiRelErr), 5e-4) for r in rows], "-", marker=mk, color=col, ms=3.0, lw=1.15, label=lbl)
        ax.semilogy(xs, [abs(r.kembleRelErr) for r in rows], ":", color=col, lw=0.85, alpha=0.7)
    ne_k = [abs(r.kembleRelErr) for s, a, _, _, _ in ne_specs for r in by_key[(s, a)]]
    ax.axvline(1.0, color=INK, lw=0.6, ls=(0, (1.5, 1.5)))
    ax.text(0.23, 0.78, f"dotted: Kemble ({min(ne_k):.0f} to {max(ne_k):.0f}%)\nsolid: Goswami $G$", transform=ax.transAxes, ha="left", va="top", fontsize=5.8, color=INK)
    ax.set_xlabel(r"$\rho = \beta/\beta_c$")
    ax.set_ylabel(r"$|\Delta\kappa/\kappa_{\mathrm{exact}}|$ (%)")
    ax.set_xlim(0.55, 3.1)
    ax.set_ylim(3e-4, 60.0)
    ax.legend(frameon=False, loc="lower right", fontsize=5.5, handlelength=1.35)
    figstyle.panel_label(ax, "(c)", x=-0.16)

    # (d) Coupled 2D proton-transfer double well: ln G, zero-parameter ln G_dyn, and adaptive error bar
    ax = axes[1, 1]
    if proton_txt:
        ts = [r["T"] for r in proton_txt]
        lng = [r["ln_g"] for r in proton_txt]
        lngd = [r["ln_g_dyn"] for r in proton_txt]
        bars = [r["bar"] for r in proton_txt]
        ax.semilogy(ts, lng, "o-", color=TEAL, ms=3.4, lw=1.2, label=r"$\ln G(\beta)$")
        ax.semilogy(ts, lngd, "s--", color=SKY, mfc="white", ms=3.2, lw=1.1, label=r"$\ln G_{\mathrm{dyn}}(\beta)$")
        ax.semilogy(ts, bars, "^:", color=CORAL, mfc="white", ms=3.2, lw=1.05, label="Goswami factor bar")
        ax.annotate(
            "well-floor\nwarning",
            xy=(100.0, bars[0]),
            xytext=(145.0, 1.8),
            arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 0.65},
            fontsize=6.2,
            color=CORAL,
            ha="center",
        )
    ax.set_xlabel(r"temperature $T$ (K)")
    ax.set_ylabel(r"$\ln G(\beta)$, factor bar (2D well)")
    ax.set_xlim(90, 310)
    ax.set_ylim(2e-6, 10.0)
    ax.legend(frameon=False, loc="lower left", fontsize=6.0, handlelength=1.4)
    figstyle.panel_label(ax, "(d)", x=-0.16)

    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.09, top=0.96, wspace=0.25, hspace=0.33)
    save_pub(fig, "fig-si-goswami-barriers.pdf")


# ---------------------------------------------------------------------------
# Figure 5 (SI): Single-core-pinned Genoa 34-arm competitor Pareto fronts
# ---------------------------------------------------------------------------
def make_fig_si_competitors_pareto(rep_comp) -> None:
    if rep_comp is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.7))

    code_style = {
        ("spectral", "rust-cbe"): (TEAL, "*", 7.5, "Spectral (Rust)"),
        ("spectral", "cosine-galerkin"): (TEAL, "*", 7.5, "Spectral (Python)"),
        ("spectral", "cosine-galerkin-py"): (SKY, "o", 4.5, "Spectral (Python)"),
        ("i-pi", "i-PI-3.3.1-example"): (MAGENTA, "s", 4.2, "i-PI example"),
        ("i-pi", "i-PI-3.3.1-32b"): (MAGENTA, "s", 4.2, "i-PI 32b"),
        ("i-pi", "i-PI-3.3.1-ladder"): (CORAL, "D", 4.2, "i-PI ladder"),
        ("dl-find", "libdlfind-32b"): (AMBER, "^", 4.4, "DL-FIND 32b"),
        ("dl-find", "libdlfind-64b"): (INK, "v", 4.4, "DL-FIND 64b"),
        ("li-instanton", "rginstanton/si-lineb-2018"): (GREY, "P", 4.8, "rginstanton"),
    }

    # (a) H + CH4 300 K (filled) and 150 K (open)
    ax = axes[0]
    seen = set()
    for e in rep_comp.entries:
        if not e.system.startswith("H + CH4"):
            continue
        if not (e.converged and math.isfinite(e.relError) and math.isfinite(e.wallSeconds)):
            continue
        col, mk, ms, lbl = code_style.get((e.code, e.variant), (GREY, "o", 4.0, e.code))
        is_300 = "300" in e.system
        mfc = col if is_300 else "white"
        ax.loglog(
            e.wallSeconds,
            abs(e.relError),
            marker=mk,
            color=col,
            mfc=mfc,
            ms=ms,
            mew=1.0,
            ls="none",
            label=lbl if lbl not in seen else None,
        )
        seen.add(lbl)
    ax.axhline(1e-7, color=INK, lw=0.6, ls=(0, (1.5, 1.5)))
    ax.text(0.03, 0.48, "filled: 300 K   open: 150 K", transform=ax.transAxes, va="center", fontsize=6.2, color=INK)
    ax.set_xlabel("single-core wall time (s)")
    ax.set_ylabel(r"$|\Delta\kappa/\kappa_{\mathrm{ref}}|$")
    ax.set_title(r"$\mathrm{H+CH_4}$ (18-DOF CBE)")
    ax.set_xlim(0.12, 650)
    ax.set_ylim(1e-9, 80.0)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.95,
        loc="upper right",
        ncol=1,
        fontsize=5.3,
        handletextpad=0.22,
    )
    figstyle.panel_label(ax, "(a)", x=-0.16)

    # (b) Eckart (beta/beta_c = 2, 4, 8) and Double Well (V0 = 0.25..2.0)
    ax = axes[1]
    seen2 = set()
    for e in rep_comp.entries:
        if not (e.system.startswith("Eckart") or e.system.startswith("double well")):
            continue
        if not (e.converged and math.isfinite(e.relError) and math.isfinite(e.wallSeconds)):
            continue
        is_eck = e.system.startswith("Eckart")
        col, mk, ms, lbl = code_style.get((e.code, e.variant), (GREY, "o", 4.0, e.code))
        mfc = col if is_eck else "white"
        ax.loglog(
            e.wallSeconds,
            abs(e.relError),
            marker=mk,
            color=col,
            mfc=mfc,
            ms=ms,
            mew=1.0,
            ls="none",
            label=lbl if lbl not in seen2 else None,
        )
        seen2.add(lbl)
    ax.axhline(1e-7, color=INK, lw=0.6, ls=(0, (1.5, 1.5)))
    ax.text(0.03, 0.62, "filled: Eckart   open: double well", transform=ax.transAxes, va="top", fontsize=6.2, color=INK)
    ax.set_xlabel("single-core wall time (s)")
    ax.set_ylabel(r"$|\Delta\kappa/\kappa_{\mathrm{exact}}|$")
    ax.set_title("Eckart and quartic double well")
    ax.set_xlim(0.015, 25.0)
    ax.set_ylim(2e-11, 5.0)
    ax.legend(frameon=False, loc="center right", fontsize=5.8, handletextpad=0.2)
    figstyle.panel_label(ax, "(b)", x=-0.16)

    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.17, top=0.89, wspace=0.26)
    save_pub(fig, "fig-competitors-pareto.pdf")


# ---------------------------------------------------------------------------
# Figure 6 (SI): Multi-node OpenMPI (192->768c), GPU full vs eig, GPRidge H100/A100
# ---------------------------------------------------------------------------
def make_fig_si_hpc_multinode_gpu(
    reps_mpi: dict[int, object],
    rep_h100,
    rep_a100,
    gpr_h100: Path,
    gpr_a100: Path,
    gpr_elja: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.55))

    # (a) Multi-node OpenMPI strong scaling across 1, 2, 4 exclusive Genoa nodes
    ax = axes[0]
    if reps_mpi and 1 in reps_mpi:
        base_map = {e.system: e.ladderSeconds for e in reps_mpi[1].entries}
        sys_styles = [
            ("CH4", TEAL, "o", r"$\mathrm{H+CH_4}$"),
            ("Malonaldehyde", SKY, "s", "Malonaldehyde"),
            ("Ta(110)", MAGENTA, "^", r"$\mathrm{H/Ta(110)}$"),
            ("Ice", CORAL, "D", r"Ice-$I_h$ (192-DOF)"),
        ]
        nodes_sorted = sorted(reps_mpi.keys())
        cores_sorted = [n * 192 for n in nodes_sorted]
        ax.plot(cores_sorted, [float(n) for n in nodes_sorted], "--", color=GREY, lw=0.85, label="ideal")
        for key, col, mk, lbl in sys_styles:
            xs, ys = [], []
            for n in nodes_sorted:
                hit = next((e for e in reps_mpi[n].entries if key in e.system), None)
                if hit and hit.ladderSeconds > 0:
                    xs.append(n * 192)
                    ys.append(base_map[hit.system] / hit.ladderSeconds)
            if xs:
                ax.plot(xs, ys, marker=mk, ms=3.5, lw=1.2, color=col, label=lbl)
        ax.set_xticks(cores_sorted)
        ax.set_xticklabels([f"{c}\n({n}n)" for c, n in zip(cores_sorted, nodes_sorted)], fontsize=6.5)
        ax.set_xlabel("Genoa cores (OpenMPI nodes)")
        ax.set_ylabel("speedup vs 192-core node")
        ax.set_ylim(0.8, 4.35)
        ax.legend(frameon=False, loc="upper left", fontsize=5.8, handlelength=1.35)
        ax.text(0.97, 0.04, r"$\max|\Delta|=0.0$", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.2, color=INK)
    figstyle.panel_label(ax, "(a)", x=-0.20)

    # (b) Full single-orbit vs eigensolve-only GPU speedup (H100 and A100)
    ax = axes[1]
    for arch, rep, col, mk in (("H100", rep_h100, TEAL, "s"), ("A100", rep_a100, SKY, "^")):
        if rep is None:
            continue
        by_sys: dict[str, dict[str, object]] = {}
        for e in rep.entries:
            if "6-DOF" not in e.system:
                by_sys.setdefault(e.system, {})[e.backend] = e
        pts = []
        for _, bmap in by_sys.items():
            c1, g = bmap.get("cpu-lapack-1t"), bmap.get("gpu-cusolver")
            if c1 and g:
                pts.append(
                    (
                        g.matrixDim,
                        c1.singleOrbitSeconds / g.singleOrbitSeconds,
                        c1.eigensolveAndTailSeconds / g.eigensolveAndTailSeconds,
                    )
                )
        pts.sort()
        if pts:
            ax.plot([p[0] for p in pts], [p[2] for p in pts], "-", marker=mk, ms=3.5, lw=1.2, color=col, label=f"{arch} eigensolve")
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "--", marker=mk, mfc="white", ms=3.4, lw=1.05, color=col, label=f"{arch} full orbit")
    ax.axhline(1.0, color=GREY, ls=":", lw=0.8)
    ax.set_xlabel(r"Hill matrix order $N \times d$")
    ax.set_ylabel("speedup vs 1-core LAPACK")
    ax.legend(frameon=False, loc="upper left", fontsize=5.7, handlelength=1.4)
    figstyle.panel_label(ax, "(b)", x=-0.20)

    # (c) GPRidge cuSOLVER eigh, novec, and Cholesky on H100 vs A100
    ax = axes[2]
    for dev, path, col in (
        ("H100 (13.3)", gpr_h100, TEAL),
        ("A100 (13.3)", gpr_a100, SKY),
        ("A100 (12.4)", gpr_elja, CORAL),
    ):
        rows = parse_gpridge_rows(path)
        if not rows:
            continue
        xs_c = [r["n"] for r in rows]
        ys_c = [r["chol_cpu"] / r["chol_gpu"] for r in rows]
        ax.plot(xs_c, ys_c, "-", marker="o", ms=3.2, lw=1.2, color=col, label=f"{dev} chol")
        eigh_rows = [r for r in rows if r["eigh_cpu"] > 0]
        if eigh_rows:
            ax.plot(
                [r["n"] for r in eigh_rows],
                [r["eigh_cpu"] / r["novec_gpu"] for r in eigh_rows],
                "--",
                marker="s",
                mfc="white",
                ms=3.2,
                lw=1.0,
                color=col,
                label=f"{dev} novec",
            )
    ax.axhline(1.0, color=GREY, ls=":", lw=0.8)
    ax.set_xlabel(r"matrix order $n$")
    ax.set_ylabel("speedup vs 16-core Eigen")
    ax.legend(frameon=False, loc="upper right", fontsize=5.8, handlelength=1.4)
    figstyle.panel_label(ax, "(c)", x=-0.20)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19, top=0.92, wspace=0.33)
    save_pub(fig, "fig-si-hpc-multinode-gpu.pdf")


# ---------------------------------------------------------------------------
# Figure 7 (SI): Adaptive curvature savings & certified enclosure widths
# ---------------------------------------------------------------------------
def make_fig_si_chirped_controls() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.6))

    # (a) Adaptive curvature force savings & ODE error across 7 benchmark problems
    ax = axes[0]
    curv_file = BENCH_ROOT / "chirped_hill_adaptive_curvature" / "curvature-benchmark-replay.txt"
    problems = []
    for line in curv_file.read_text().splitlines():
        if line.startswith("| `") and "chirped" in line:
            cols = [c.strip() for c in line.split("|")[1:-1]]
            name = cols[0].strip("`")
            spd = cols[5].split("/")[1].strip().rstrip("x")
            ode_err = float(cols[6])
            cert = float(cols[7])
            problems.append((name, float(spd), ode_err, cert))
    short_p = {
        "1d_smooth_bounce": "1D smooth",
        "1d_deep_separation_mode": "1D deep sep.",
        "1d_adv_avoided_crossing": "1D avoided",
        "1d_adv_c0_corner": r"1D $C^0$ corner",
        "6d_smooth_coupled": "6D coupled",
        "6d_adv_kink_duschinsky_sep": "6D Duschinsky",
        "4d_periodic_chiral_kink": "4D chiral kink",
    }
    y_pos = np.arange(len(problems))
    ax.semilogx([p[2] for p in problems], y_pos, "o", color=TEAL, ms=4.5, label="actual error vs ODE")
    ax.semilogx([p[3] for p in problems], y_pos, "D", color=MAGENTA, mfc="white", ms=4.2, mew=1.0, label="certified bound")
    for idx, (nm, spd, err, cert) in enumerate(problems):
        ax.plot([err, cert], [idx, idx], "-", color=GREY, lw=0.8, zorder=1)
        ax.text(cert * 1.4, idx, f"{spd:.1f}$\\times$ fewer", va="center", ha="left", fontsize=5.8, color=INK)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([short_p.get(p[0], p[0]) for p in problems], fontsize=6.5)
    ax.set_xlabel(r"$|\Delta\ln\det|$ vs ODE and certified bound")
    ax.set_xlim(4e-6, 12.0)
    ax.set_ylim(-0.7, len(problems) - 0.3)
    ax.legend(frameon=False, loc="lower right", fontsize=5.8, handletextpad=0.2)
    figstyle.panel_label(ax, "(a)", x=-0.28)

    # (b) Certified Carleman-Fredholm enclosure widths at beta = 40 and 160
    ax = axes[1]
    enc_file = BENCH_ROOT / "chirped_hill_enclosure" / "benchmark-replay.txt"
    b40, b160 = [], []
    cur_beta = None
    for line in enc_file.read_text().splitlines():
        if "beta target 40.0" in line:
            cur_beta = 40
        elif "beta target 160.0" in line:
            cur_beta = 160
        m = re.search(r"exact-series N=\s*(\d+).*CERTIFIED:.*width\s+([\deE.+-]+).*x\s+([\deE.+-]+)", line)
        if m and cur_beta is not None:
            rec = (int(m.group(1)), float(m.group(2)), float(m.group(3)))
            (b40 if cur_beta == 40 else b160).append(rec)
    ax.loglog([r[0] for r in b40], [r[1] for r in b40], "o-", color=TEAL, ms=3.5, lw=1.2, label=r"$\beta=40$ width")
    ax.loglog([r[0] for r in b160], [r[1] for r in b160], "s--", color=CORAL, mfc="white", ms=3.5, lw=1.15, label=r"$\beta=160$ width")
    ax.loglog([r[0] for r in b40], [r[2] for r in b40], "^:", color=SKY, ms=3.0, lw=0.95, label=r"$\beta=40$ contraction $x$")
    ax.axhline(1e-3, color=INK, lw=0.6, ls=(0, (1.5, 1.5)))
    ax.text(0.03, 0.04, "all enclosures contain\nclosed-form GY reference", transform=ax.transAxes, fontsize=6.0, color=INK)
    ax.set_xlabel(r"chirped basis $N$")
    ax.set_ylabel("certified interval width, contraction $x$")
    ax.set_xlim(50, 1300)
    ax.set_ylim(2e-6, 0.8)
    ax.legend(frameon=False, loc="upper right", fontsize=5.8, handlelength=1.4)
    figstyle.panel_label(ax, "(b)", x=-0.18)

    fig.subplots_adjust(left=0.16, right=0.985, bottom=0.18, top=0.92, wspace=0.30)
    save_pub(fig, "fig-si-chirped-controls.pdf")


# ---------------------------------------------------------------------------
# MLIP (MACE-OFF23-M, PET-MAD) & qmcpackc (DMC) + GPRidge tables + figures
# ---------------------------------------------------------------------------
def _fmt_sci_tex(val: float, digits: int = 2) -> str:
    if not math.isfinite(val) or val <= 0.0:
        return "--"
    exp = int(math.floor(math.log10(abs(val))))
    man = val / (10.0 ** exp)
    return rf"\({man:.{digits}f}\times 10^{{{exp}}}\)"


def write_qmc_mlip_tables_and_macros(rep_qm, qmc_diag: dict | None, macros: dict[str, str]) -> None:
    if rep_qm is None:
        return

    HA_TO_KCAL = 627.5094740631

    # 1) MLIP table (si-mlip-instanton.tex)
    mlip_lines = []
    by_mod: dict[str, list] = defaultdict(list)
    for r in rep_qm.mlipRows:
        by_mod[r.model].append(r)

    first_m = True
    for mod in ("MACE-OFF23-M", "PET-MAD"):
        rows = by_mod.get(mod, [])
        if not rows:
            continue
        if not first_m:
            mlip_lines.append(r"\midrule")
        first_m = False
        for r in rows:
            sys_tex = r"\(\mathrm{H+H_2}\)" if r.system == "H+H2" else (r"\(\mathrm{H+CH_4}\)" if r.system == "H+CH4" else r.system)
            if r.method == "barrier_check":
                mlip_lines.append(
                    f"\\texttt{{{tex_escape(mod)}}} & {sys_tex} & barrier check & -- & "
                    f"\\({r.barrierKcal:+.2f}\\) & -- & -- & -- & -- & -- & -- \\\\"
                )
                if mod == "MACE-OFF23-M" and r.system == "H+H2":
                    macros["mlip.mace.h3Bar"] = f"{r.barrierKcal:.2f}"
                elif mod == "PET-MAD" and r.system == "H+H2":
                    macros["mlip.pet.h3Bar"] = f"{r.barrierKcal:.2f}"
                continue
            if r.method == "saddle_only":
                mlip_lines.append(
                    f"\\texttt{{{tex_escape(mod)}}} & {sys_tex} & TS (\\(n_{{\\mathrm{{neg}}}}={r.nNeg}\\)) & -- & "
                    f"\\({r.barrierKcal:.2f}\\) & \\({r.nuBarrierCm1:.0f}i\\) & \\({r.tcK:.1f}\\) & -- & -- & -- & {r.wallSeconds:.1f} \\\\"
                )
                if mod == "MACE-OFF23-M" and r.system == "H+CH4":
                    macros["mlip.mace.cbeBar"] = f"{r.barrierKcal:.2f}"
                    macros["mlip.mace.cbeNneg"] = str(r.nNeg)
                elif mod == "PET-MAD" and r.system == "H+CH4":
                    macros["mlip.pet.cbeBar"] = f"{r.barrierKcal:.2f}"
                    macros["mlip.pet.cbeNu"] = f"{r.nuBarrierCm1:.0f}"
                    macros["mlip.pet.cbeTc"] = f"{r.tcK:.1f}"
                continue
            meth_lbl = (
                f"spectral (\\(K={r.method.split('K')[1]}\\))"
                if r.method.startswith("spectral_K")
                else f"bead (\\(N={r.method.split('N')[1]}\\))"
            )
            mlip_lines.append(
                f"\\texttt{{{tex_escape(mod)}}} & {sys_tex} & {meth_lbl} & {r.temperatureK:.0f} & "
                f"\\({r.barrierKcal:.2f}\\) & \\({r.nuBarrierCm1:.0f}i\\) & \\({r.tcK:.1f}\\) & "
                f"\\({r.lnKappa:.4f}\\) & {r.hessianCalls} & {r.gradientCalls} & {r.wallSeconds:.1f} \\\\"
            )
            if mod == "MACE-OFF23-M" and r.system == "Malonaldehyde":
                macros["mlip.mace.maloBar"] = f"{r.barrierKcal:.2f}"
                macros["mlip.mace.maloNu"] = f"{r.nuBarrierCm1:.0f}"
                macros["mlip.mace.maloTc"] = f"{r.tcK:.1f}"
                if r.method.startswith("spectral_") and abs(r.temperatureK - 420.0) < 1.0:
                    macros["mlip.mace.malo420Spec"] = f"{r.lnKappa:.4f}"
                elif r.method == "bead_N16" and abs(r.temperatureK - 420.0) < 1.0:
                    macros["mlip.mace.malo420B16"] = f"{r.lnKappa:.4f}"
                elif r.method == "bead_N32" and abs(r.temperatureK - 420.0) < 1.0:
                    macros["mlip.mace.malo420B32"] = f"{r.lnKappa:.4f}"
                elif r.method == "bead_N64" and abs(r.temperatureK - 420.0) < 1.0:
                    macros["mlip.mace.malo420B64"] = f"{r.lnKappa:.4f}"
            elif mod == "PET-MAD" and r.system == "Malonaldehyde":
                macros["mlip.pet.maloBar"] = f"{r.barrierKcal:.2f}"
                macros["mlip.pet.maloNu"] = f"{r.nuBarrierCm1:.0f}"
                macros["mlip.pet.maloTc"] = f"{r.tcK:.1f}"
                if r.method.startswith("spectral_") and abs(r.temperatureK - 125.0) < 1.0:
                    macros["mlip.pet.malo125Spec"] = f"{r.lnKappa:.4f}"
                elif r.method == "bead_N64" and abs(r.temperatureK - 125.0) < 1.0:
                    macros["mlip.pet.malo125B64"] = f"{r.lnKappa:.4f}"
            elif mod == "PET-MAD" and r.system == "H+CH4":
                macros["mlip.pet.cbeBar"] = f"{r.barrierKcal:.2f}"
                macros["mlip.pet.cbeNu"] = f"{r.nuBarrierCm1:.0f}"
                macros["mlip.pet.cbeTc"] = f"{r.tcK:.1f}"
                if r.method.startswith("spectral_") and abs(r.temperatureK - 150.0) < 1.0:
                    macros["mlip.pet.cbe150Spec"] = f"{r.lnKappa:.4f}"
                elif r.method == "bead_N16" and abs(r.temperatureK - 150.0) < 1.0:
                    macros["mlip.pet.cbe150B16"] = f"{r.lnKappa:.4f}"
                elif r.method == "bead_N32" and abs(r.temperatureK - 150.0) < 1.0:
                    macros["mlip.pet.cbe150B32"] = f"{r.lnKappa:.4f}"
                elif r.method == "bead_N64" and abs(r.temperatureK - 150.0) < 1.0:
                    macros["mlip.pet.cbe150B64"] = f"{r.lnKappa:.4f}"

    if "mlip.mace.malo420B32" in macros and "mlip.mace.malo420B64" in macros and "mlip.mace.malo420Spec" in macros:
        b32 = float(macros["mlip.mace.malo420B32"])
        b64 = float(macros["mlip.mace.malo420B64"])
        sp = float(macros["mlip.mace.malo420Spec"])
        rich = (4.0 * b64 - b32) / 3.0
        macros["mlip.mace.malo420Rich"] = f"{rich:.4f}"
        macros["mlip.mace.malo420Diff"] = f"{abs(sp - rich):.4f}"
    if "mlip.pet.malo125Spec" in macros and "mlip.pet.malo125B64" in macros:
        macros["mlip.pet.malo125Diff"] = f"{abs(float(macros['mlip.pet.malo125Spec']) - float(macros['mlip.pet.malo125B64'])):.2f}"
    if "mlip.pet.cbe150B32" in macros and "mlip.pet.cbe150B64" in macros and "mlip.pet.cbe150Spec" in macros:
        b32 = float(macros["mlip.pet.cbe150B32"])
        b64 = float(macros["mlip.pet.cbe150B64"])
        sp = float(macros["mlip.pet.cbe150Spec"])
        rich = (4.0 * b64 - b32) / 3.0
        macros["mlip.pet.cbe150Rich"] = f"{rich:.4f}"
        macros["mlip.pet.cbe150Diff"] = f"{abs(sp - rich):.4f}"

    (TABLES / "si-mlip-instanton.tex").write_text("\n".join(mlip_lines) + "\n")

    # 2) QMC DMC points table (si-qmc-dmc-points.tex)
    dmc_lines = []
    n_plat = 0
    total_wall = 0.0
    for p in rep_qm.dmcPoints:
        if p.plateau:
            n_plat += 1
        total_wall += p.qmcWallSeconds
        d_dmc_kcal = (p.eDmcHa - p.ePbe0Ha) * HA_TO_KCAL
        d_gp_kcal = p.gpDeltaMeanHa * HA_TO_KCAL
        s_gp_kcal = p.gpDeltaStdHa * HA_TO_KCAL
        plat_s = "yes" if p.plateau else "no"
        dmc_lines.append(
            f"{p.idx + 1} & \\texttt{{{tex_escape(p.label)}}} & "
            f"{p.r1Bohr:.2f}, {p.r2Bohr:.2f}, {p.thetaDeg:.0f}\\(^\\circ\\) & "
            f"{p.ePbe0Ha:.5f} & {p.eCcsdtHa:.5f} & "
            f"\\({p.eDmcHa:.5f} \\pm {p.sigmaDmcHa:.5f}\\) & "
            f"{p.sections}/{p.blocks}/{p.discardedMser} ({plat_s}) & "
            f"\\({d_dmc_kcal:+.2f}\\) & \\({d_gp_kcal:+.2f} \\pm {s_gp_kcal:.2f}\\) \\\\"
        )
    (TABLES / "si-qmc-dmc-points.tex").write_text("\n".join(dmc_lines) + "\n")
    macros["qmc.h3.nPoints"] = str(len(rep_qm.dmcPoints))
    macros["qmc.h3.nPlateau"] = str(n_plat)
    macros["qmc.h3.totalWallMin"] = f"{total_wall / 60.0:.1f}"
    # Raw barrier from idx=3 (saddle) - idx=0 (reactant_eq)
    pts = list(rep_qm.dmcPoints)
    if len(pts) >= 4:
        raw_b = (pts[3].eDmcHa - pts[0].eDmcHa) * HA_TO_KCAL
        raw_s = math.hypot(pts[3].sigmaDmcHa, pts[0].sigmaDmcHa) * HA_TO_KCAL
        macros["qmc.h3.rawBarrier"] = f"{raw_b:.2f}"
        macros["qmc.h3.rawBarrierErr"] = f"{raw_s:.2f}"
        macros["qmc.h3.uhfBarrier"] = f"{(pts[3].eUhfHa - pts[0].eUhfHa) * HA_TO_KCAL:.2f}"
        macros["qmc.h3.pbe0Barrier"] = f"{(pts[3].ePbe0Ha - pts[0].ePbe0Ha) * HA_TO_KCAL:.2f}"
        macros["qmc.h3.ccsdtBarrier"] = f"{(pts[3].eCcsdtHa - pts[0].eCcsdtHa) * HA_TO_KCAL:.2f}"

    # 3) QMC + baseline + Exact-QD rate table (si-qmc-rates.tex)
    by_T: dict[int, dict[str, object]] = defaultdict(dict)
    for r in rep_qm.qmcRates:
        by_T[int(round(r.temperatureK))][r.levelOfTheory] = r
    rate_lines = []
    for T in sorted(by_T):
        dT = by_T[T]
        rp = dT.get("PBE0/aug-cc-pVTZ")
        rc = dT.get("CCSD(T)/aug-cc-pVTZ")
        rq = dT.get("qmcpackc-DMC+GPRidge")
        re_qd = dT.get("Exact-QD (BKMP2)")
        if not (rp and rc and rq and re_qd):
            continue
        ci_tex = rf"[{_fmt_sci_tex(rq.rateLo95, 2)}, {_fmt_sci_tex(rq.rateHi95, 2)}]"
        ratio_qd = rq.rateCm3MolS / re_qd.rateCm3MolS
        rate_lines.append(
            f"{T} & {_fmt_sci_tex(rp.rateCm3MolS, 2)} & {_fmt_sci_tex(rc.rateCm3MolS, 2)} & "
            f"{_fmt_sci_tex(rq.rateCm3MolS, 2)} & {ci_tex} & "
            f"{_fmt_sci_tex(re_qd.rateCm3MolS, 2)} & \\({ratio_qd:.2f}\\) \\\\"
        )
        if T == 200:
            macros["qmc.h3.k200Ratio"] = f"{ratio_qd:.2f}"
            macros["qmc.h3.lnK200"] = f"{rq.lnKappa:.2f}"
        elif T == 300:
            macros["qmc.h3.k300Ratio"] = f"{ratio_qd:.2f}"
            macros["qmc.h3.pbe0K300Ratio"] = f"{rp.rateCm3MolS / re_qd.rateCm3MolS:.1f}"
            macros["qmc.h3.ccsdtK300Ratio"] = f"{rc.rateCm3MolS / re_qd.rateCm3MolS:.2f}"
            macros["qmc.h3.gpBarrier"] = f"{rq.barrierKcal:.2f}"
            macros["qmc.h3.gpBarrierErr"] = f"{rq.barrierErrKcal:.2f}"
            macros["qmc.h3.gpTc"] = f"{rq.tcK:.1f}"
        elif T == 400:
            macros["qmc.h3.k400Ratio"] = f"{ratio_qd:.2f}"
    (TABLES / "si-qmc-rates.tex").write_text("\n".join(rate_lines) + "\n")

    if qmc_diag:
        macros["qmc.h3.looRmse"] = f"{qmc_diag['gp_loo_rmse_kcal']:.2f}"
        macros["qmc.h3.looRmsZ"] = f"{qmc_diag['gp_loo_rms_z']:.2f}"
        macros["qmc.h3.gpFitMs"] = f"{1000.0 * qmc_diag['gp_fit_s']:.1f}"
        fd_noise = math.sqrt(6.0) * qmc_diag["sig_dmc_saddle_ha"] / (0.01 ** 2)
        macros["qmc.h3.fdNoise001"] = f"{fd_noise:.1f}"
        macros["qmc.h3.gpCurvStd"] = f"{qmc_diag['kuu_gp_std_au']:.3f}"
        macros["qmc.h3.sigSaddleHa"] = rf"\num{{{qmc_diag['sig_dmc_saddle_ha']:.1e}}}"


# ---------------------------------------------------------------------------
# Figure 8 (Main): MLIP bead convergence and DMC-corrected WKB rates
# ---------------------------------------------------------------------------
def make_fig_qmc_mlip_instanton(rep_qm, qmc_diag: dict | None) -> None:
    if rep_qm is None or not qmc_diag:
        return
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.55))

    # (a) H + H2 MEP barrier comparison: PBE0, CCSD(T), DMC + GP (conditional interval)
    ax = axes[0]
    u = np.array(qmc_diag["dmc_gp"]["u_mep_bohr"])
    mask = u <= 1.65
    u_cut = u[mask]
    u_full = np.concatenate([-u_cut[::-1][:-1], u_cut])
    def sym_curve(v_arr):
        v = np.array(v_arr)[mask]
        return np.concatenate([v[::-1][:-1], v])

    v_pbe0 = sym_curve(qmc_diag["pbe0"]["v_mep_kcal"])
    v_cc = sym_curve(qmc_diag["ccsdt"]["v_mep_kcal"])
    v_dmc = sym_curve(qmc_diag["dmc_gp"]["v_mep_kcal"])
    v_lo = sym_curve(qmc_diag["mep_post_lo95_kcal"])
    v_hi = sym_curve(qmc_diag["mep_post_hi95_kcal"])

    ax.fill_between(u_full, v_lo, v_hi, color=TEAL, alpha=0.22, lw=0, label="conditional 95%")
    ax.plot(u_full, v_dmc, color=TEAL, lw=1.4, label="DMC + GP")
    ax.plot(u_full, v_cc, "--", color=SKY, lw=1.15, label="CCSD(T)/aVTZ")
    ax.plot(u_full, v_pbe0, ":", color=CORAL, lw=1.25, label="PBE0/aVTZ")
    ax.set_xlim(-1.68, 1.68)
    ax.set_ylim(-0.6, 14.5)
    ax.set_xlabel(r"asymmetric stretch $u=(r_2-r_1)/2$ ($a_0$)")
    ax.set_ylabel(r"$V_{\mathrm{MEP}}(u)$ (kcal mol$^{-1}$)")
    ax.legend(frameon=False, loc="upper left", ncol=2, columnspacing=0.7, handletextpad=0.35, fontsize=5.3, handlelength=1.35)
    figstyle.panel_label(ax, "(a)", x=-0.22)

    # (b) Arrhenius thermal rates k(T) for H + H2 across 200..400 K vs exact 3D QD (BKMP2)
    ax = axes[1]
    by_T = defaultdict(dict)
    for r in rep_qm.qmcRates:
        by_T[r.temperatureK][r.levelOfTheory] = r
    Ts = np.array(sorted(by_T.keys()))
    invT = 1000.0 / Ts
    k_pbe0 = np.array([by_T[t]["PBE0/aug-cc-pVTZ"].rateCm3MolS for t in Ts])
    k_cc = np.array([by_T[t]["CCSD(T)/aug-cc-pVTZ"].rateCm3MolS for t in Ts])
    k_dmc = np.array([by_T[t]["qmcpackc-DMC+GPRidge"].rateCm3MolS for t in Ts])
    k_lo = np.array([by_T[t]["qmcpackc-DMC+GPRidge"].rateLo95 for t in Ts])
    k_hi = np.array([by_T[t]["qmcpackc-DMC+GPRidge"].rateHi95 for t in Ts])
    k_qd = np.array([by_T[t]["Exact-QD (BKMP2)"].rateCm3MolS for t in Ts])

    ax.fill_between(invT, k_lo, k_hi, color=TEAL, alpha=0.22, lw=0)
    ax.semilogy(invT, k_pbe0, "^:", color=CORAL, ms=3.5, lw=1.0, label="PBE0")
    ax.semilogy(invT, k_cc, "s--", color=SKY, mfc="white", ms=3.6, lw=1.1, label="CCSD(T)")
    ax.semilogy(invT, k_dmc, "o-", color=TEAL, ms=4.0, lw=1.3, label="DMC + GP")
    ax.semilogy(invT, k_qd, "D", color=INK, mfc="none", ms=4.8, mew=1.0, label="3D QD (BKMP2)")
    tc_val = by_T[300.0]["qmcpackc-DMC+GPRidge"].tcK
    ax.axvline(1000.0 / tc_val, ymin=0.31, color=GREY, ls=":", lw=0.8)
    ax.text(1000.0 / tc_val + 0.08, 3.5e-14, r"$T_c$", fontsize=6.5, color=GREY)
    ax.set_xlabel(r"$1000 / T$ (K$^{-1}$)")
    ax.set_ylabel(r"$k(T)$ (cm$^3$ molecule$^{-1}$ s$^{-1}$)")
    ax.set_xlim(2.35, 5.15)
    ax.set_ylim(1.2e-19, 1.2e-12)
    ax.legend(frameon=False, loc="lower left", fontsize=5.8, handlelength=1.4)
    figstyle.panel_label(ax, "(b)", x=-0.24)

    # (c) MLIP bead O(N^-2) convergence onto spectral Hill determinant (MACE-OFF23-M & PET-MAD)
    ax = axes[2]
    mace_pts, pet_pts = [], []
    mace_sp = pet_sp = None
    for r in rep_qm.mlipRows:
        if r.model == "MACE-OFF23-M" and r.system == "Malonaldehyde" and abs(r.temperatureK - 420.0) < 1.0:
            if r.method.startswith("spectral_"):
                mace_sp = r.lnKappa
            elif r.method.startswith("bead_N"):
                mace_pts.append((int(r.method.split("N")[1]), r.lnKappa))
        if r.model == "PET-MAD" and r.system == "Malonaldehyde" and abs(r.temperatureK - 125.0) < 1.0:
            if r.method.startswith("spectral_"):
                pet_sp = r.lnKappa
            elif r.method.startswith("bead_N"):
                pet_pts.append((int(r.method.split("N")[1]), r.lnKappa))

    if mace_pts and mace_sp is not None:
        mace_pts.sort()
        Ns = np.array([p[0] for p in mace_pts], dtype=float)
        errs = np.array([abs(p[1] - mace_sp) for p in mace_pts])
        ax.loglog(Ns, errs, "o-", color=TEAL, ms=4.2, lw=1.3, label="MACE-OFF23-M (420 K)")
    if pet_pts and pet_sp is not None:
        pet_pts.sort()
        Ns = np.array([p[0] for p in pet_pts], dtype=float)
        errs = np.array([abs(p[1] - pet_sp) for p in pet_pts])
        ax.loglog(Ns, errs, "s--", color=MAGENTA, mfc="white", ms=4.2, lw=1.2, label="PET-MAD (125 K)")
    n_ref = np.array([14.0, 72.0])
    ax.loglog(n_ref, 100.0 / (n_ref ** 2), ":", color=GREY, lw=0.9, label=r"$\propto N^{-2}$")
    ax.set_xlabel(r"ring-polymer beads $N$")
    ax.set_ylabel(r"$|\ln\kappa_N - \ln\kappa_{\mathrm{spectral}}|$")
    ax.set_xticks([16, 32, 64])
    ax.set_xticklabels(["16", "32", "64"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(13.0, 78.0)
    ax.set_ylim(4e-3, 22.0)
    ax.legend(frameon=False, loc="lower left", fontsize=5.6, handlelength=1.4)
    figstyle.panel_label(ax, "(c)", x=-0.22)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19, top=0.92, wspace=0.35)
    save_pub(fig, "fig-qmc-mlip-instanton.pdf")


# ---------------------------------------------------------------------------
# Figure 9 (SI): qmcpackc DMC + GP Diagnostics (LOO, FD noise explosion)
# ---------------------------------------------------------------------------
def make_fig_si_qmc_diagnostics(rep_qm, qmc_diag: dict | None) -> None:
    if rep_qm is None or not qmc_diag:
        return
    HA_TO_KCAL = 627.5094740631
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.55))

    # (a) 17 DMC points: Delta E = E_DMC - E_PBE0 with Flyvbjerg-Petersen bars vs GP posterior
    ax = axes[0]
    recs = qmc_diag["records"]
    idx = np.arange(1, len(recs) + 1)
    d_dmc = np.array([r["delta_dmc_pbe0_ha"] * HA_TO_KCAL for r in recs])
    s_dmc = np.array([r["sigma_dmc_ha"] * HA_TO_KCAL for r in recs])
    d_gp = np.array([r["gp_delta_mean_ha"] * HA_TO_KCAL for r in recs])
    s_gp = np.array([r["gp_delta_std_ha"] * HA_TO_KCAL for r in recs])
    ax.errorbar(idx, d_dmc, yerr=s_dmc, fmt="o", color=CORAL, ms=3.2, lw=0.85, capsize=1.8, label=r"qmcpackc DMC $\pm\sigma$")
    ax.fill_between(idx, d_gp - 1.96 * s_gp, d_gp + 1.96 * s_gp, color=TEAL, alpha=0.22, lw=0)
    ax.plot(idx, d_gp, "-", color=TEAL, lw=1.2, label=r"GP $\Delta$-mean")
    ax.axhline(0.0, color=GREY, ls=":", lw=0.7)
    ax.set_xlabel("training geometry index")
    ax.set_ylabel(r"$\Delta E = E_{\mathrm{DMC}} - E_{\mathrm{PBE0}}$ (kcal mol$^{-1}$)")
    ax.set_ylim(-5.8, 3.0)
    ax.legend(frameon=False, loc="lower right", fontsize=5.6, handlelength=1.4)
    figstyle.panel_label(ax, "(a)", x=-0.22)

    # (b) Finite-difference Hessian noise explosion sqrt(6)*sigma_DMC/h^2 vs smooth GP curvature
    ax = axes[1]
    hs = np.logspace(-3, -0.5, 80)
    sig_s = qmc_diag["sig_dmc_saddle_ha"]
    fd_sigma = math.sqrt(6.0) * sig_s / (hs ** 2)
    kuu_abs = abs(qmc_diag["dmc_gp"]["k_uu_au"])
    kuu_gp_s = qmc_diag["kuu_gp_std_au"]
    ax.loglog(hs, fd_sigma, "-", color=MAGENTA, lw=1.35, label=r"raw DMC FD $\sqrt{6}\sigma_E/h^2$")
    ax.axhline(kuu_abs, color=INK, ls="--", lw=0.95, label=r"$|k_{uu}^\ddagger|$ signal")
    ax.axhline(kuu_gp_s, color=TEAL, ls="-", lw=1.25, label=r"GP $\sigma(k_{uu}^\ddagger)$")
    ax.axhspan(kuu_abs, 1e4, color=MAGENTA, alpha=0.07)
    ax.set_xlim(1e-3, 0.3)
    ax.set_ylim(8e-4, 3e3)
    ax.set_xlabel(r"finite-difference step $h$ ($a_0$)")
    ax.set_ylabel(r"curvature uncertainty ($E_{\mathrm{h}}\,a_0^{-2}$)")
    ax.legend(frameon=False, loc="lower left", fontsize=5.6, handlelength=1.4)
    figstyle.panel_label(ax, "(b)", x=-0.22)

    # (c) Fixed-hyperparameter LOO standardized residuals z_i across all 17 DMC points
    ax = axes[2]
    z_loo = np.array([r["gp_loo_z"] for r in recs])
    ax.axhspan(-1.96, 1.96, color=BAND, alpha=0.55)
    ax.axhline(0.0, color=GREY, ls=":", lw=0.75)
    markerline, stemlines, _ = ax.stem(idx, z_loo, basefmt=" ")
    plt.setp(stemlines, color=TEAL, lw=1.0)
    plt.setp(markerline, color=TEAL, markersize=3.8)
    ax.set_xlabel("training geometry index")
    ax.set_ylabel(r"LOO standardized residual $z_i$")
    ax.set_ylim(-3.1, 3.3)
    ax.text(0.04, 0.94, f"LOO RMSE = {qmc_diag['gp_loo_rmse_kcal']:.2f} kcal/mol\nRMS $z$ = {qmc_diag['gp_loo_rms_z']:.2f}",
            transform=ax.transAxes, fontsize=5.8, color=INK, va="top")
    figstyle.panel_label(ax, "(c)", x=-0.20)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19, top=0.92, wspace=0.35)
    save_pub(fig, "fig-si-qmc-diagnostics.pdf")


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    macros: dict[str, str] = {}

    rep_lap = load_hpc("genoa_192c_lapack.capnp")
    rep_can = load_hpc("genoa_192c_canonical.capnp")
    rep_ldlt = load_hpc("genoa_192c_ldlt.capnp")
    rep_v044 = load_hpc("genoa_192c_v044_matched.capnp")
    reps_mpi = {n: r for n in (1, 2, 4) if (r := load_hpc(f"genoa_mpi_{n}n.capnp")) is not None}
    rep_h100 = load_hpc("gpu_h100_scaling.capnp")
    rep_a100 = load_hpc("gpu_a100_scaling.capnp")
    rep_comp = load_competitors(REPO / "records" / "benchmarks" / "elja" / "competitors_h2h.capnp")
    rep_gos_genoa = load_goswami(BENCH / "goswami_factor_genoa.capnp")
    rep_gos_multi = load_goswami(BENCH_ROOT / "goswami_factor_multisystem.capnp")
    cbe_txt, proton_txt = parse_goswami_txt_extra(BENCH_ROOT / "goswami_factor_multisystem.txt")
    rep_qm = load_qmc_mlip(BENCH_ROOT / "qmc_mlip_benchmarks.capnp")
    qmc_diag_path = BENCH_ROOT / "qmc_h3_diagnostics.json"
    qmc_diag = json.loads(qmc_diag_path.read_text()) if qmc_diag_path.is_file() else None

    gos_txt = BENCH_ROOT / "goswami_factor_multisystem.txt"
    if gos_txt.is_file():
        xdiffs = [
            float(m.group(1))
            for line in gos_txt.read_text().splitlines()
            if ".xcheck " in line
            for m in [re.search(r"diff=([\deE.+-]+)", line)]
            if m
        ]
        if xdiffs:
            macros["gos.xcheck.minDiff"] = rf"\num{{{min(xdiffs):.1e}}}"
            macros["gos.xcheck.maxDiff"] = rf"\num{{{max(xdiffs):.1e}}}"
    write_chirped_replay_macros(macros)
    write_genoa_192c_tables(rep_lap, rep_can, macros, rep_ldlt)
    write_matched_baseline(rep_ldlt, "new", macros)
    write_matched_baseline(rep_v044, "old", macros)
    write_multinode_table(reps_mpi, macros)
    write_gpu_tables(
        rep_h100,
        rep_a100,
        BENCH / "gpridge_h100_cusolver.txt",
        BENCH / "gpridge_a100_cusolver.txt",
        ELJA / "gpridge_elja_a100.txt",
        macros,
    )
    write_competitors_table(rep_comp, macros)
    write_goswami_tables_and_macros(rep_gos_multi, rep_gos_genoa, cbe_txt, proton_txt, macros)
    write_qmc_mlip_tables_and_macros(rep_qm, qmc_diag, macros)

    # Generate all unified Ruhi-theme Computer Modern 8 pt publication figures
    make_fig_chirped_map(macros)
    make_fig_goswami_factor(rep_gos_multi, cbe_txt)
    make_scaling_figure(
        rep_lap,
        rep_h100,
        rep_a100,
        BENCH / "gpridge_h100_cusolver.txt",
        BENCH / "gpridge_a100_cusolver.txt",
        ELJA / "gpridge_elja_a100.txt",
    )
    make_fig_si_goswami_barriers(rep_gos_multi, proton_txt)
    make_fig_si_competitors_pareto(rep_comp)
    make_fig_si_hpc_multinode_gpu(
        reps_mpi,
        rep_h100,
        rep_a100,
        BENCH / "gpridge_h100_cusolver.txt",
        BENCH / "gpridge_a100_cusolver.txt",
        ELJA / "gpridge_elja_a100.txt",
    )
    make_fig_si_chirped_controls()
    make_fig_qmc_mlip_instanton(rep_qm, qmc_diag)
    make_fig_si_qmc_diagnostics(rep_qm, qmc_diag)

    out_macros = REPO / "results" / "snellius-nums.tex"
    out_macros.write_text("".join(f"\\defV{{{k}}}{{{v}}}\n" for k, v in sorted(macros.items())))
    print(f"Generated Cap'n Proto tables, 9 publication figures, & {len(macros)} macros -> {out_macros}")


if __name__ == "__main__":
    main()
