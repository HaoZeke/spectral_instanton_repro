#!/usr/bin/env python3
"""Run serial dense Hill and 2D ring-polymer oracle ladders on CoupledWell.

Invokes `si-hill-oracle` pinned to CPU core 0 with single-thread BLAS/OMP,
computes Richardson extrapolations and derived error bars, and writes LF-only
CSVs with SHA-256 digests under `docs/measurements/`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "Software" / "spectral-instanton" / "crates" / "spectral-instanton" / "target" / "release" / "si-hill-oracle"

THREADS = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "1",
}

F64_EPS = sys.float_info.epsilon


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def available_memory_bytes() -> int | None:
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return int(parts[1]) * 1024
    return None


def parse_json_lines(stdout: str) -> list[dict]:
    rows = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            rows.append(json.loads(line))
    return rows


def run_oracle(args_list: list[str]) -> list[dict]:
    cmd = ["taskset", "-c", "0", str(BIN), *args_list]
    env = {**os.environ, **THREADS}
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if proc.returncode == 0:
        return parse_json_lines(proc.stdout)
    raise subprocess.CalledProcessError(
        proc.returncode, cmd, output=proc.stdout, stderr=proc.stderr
    )


def run_hill_nodes(base_cli: list[str], temp: float, mode: str, nodes_list: list[int]) -> list[dict]:
    nodes_csv = ",".join(str(n) for n in nodes_list)
    try:
        return run_oracle([*base_cli, "--nodes", nodes_csv])
    except subprocess.CalledProcessError:
        if len(nodes_list) == 1:
            raise
    rows = []
    for nq in nodes_list:
        try:
            rows.extend(run_oracle([*base_cli, "--nodes", str(nq)]))
        except subprocess.CalledProcessError as exc:
            err_msg = (exc.stderr or exc.stdout or "").strip().splitlines()
            msg = err_msg[-1] if err_msg else f"exit code {exc.returncode}"
            status = (
                "coarse_refused"
                if "too coarse" in msg
                else "overflow_or_nonfinite"
                if "not finite" in msg
                else "failed"
            )
            rows.append(
                {
                    "mode": mode,
                    "temperature_K": temp,
                    "nodes": nq,
                    "unique_beads": nq // 2 + 1,
                    "status": status,
                    "error": msg,
                }
            )
    return rows


def richardson_pair(f_coarse: float, f_fine: float, order: int) -> float:
    factor = float(2**order)
    return (factor * f_fine - f_coarse) / (factor - 1.0)


def eigenvalue_rms_delta(row: dict) -> float | None:
    nmat = row.get("matrix_dim")
    max_w = row.get("max_abs_w")
    if nmat is None or max_w is None:
        return None
    return math.sqrt(float(nmat)) * F64_EPS * float(max_w)


def conditioning_bar_rms(row: dict) -> float | None:
    lam = row.get("most_negative_eigenvalue")
    delta_lam = eigenvalue_rms_delta(row)
    if lam is None or lam == 0.0 or delta_lam is None:
        return None
    return 0.5 * delta_lam / abs(lam)


def conditioning_bar_weyl(row: dict) -> float | None:
    lam = row.get("most_negative_eigenvalue")
    nmat = row.get("matrix_dim")
    max_w = row.get("max_abs_w")
    if lam is None or lam == 0.0 or nmat is None or max_w is None:
        return None
    return 0.5 * float(nmat) * F64_EPS * float(max_w) / abs(lam)


def derived_negative_mode_bar(row: dict) -> float | None:
    lam = row.get("most_negative_eigenvalue")
    delta_lam = eigenvalue_rms_delta(row)
    if lam is None or delta_lam is None or abs(lam) <= delta_lam:
        return None
    return -0.5 * math.log1p(-delta_lam / abs(lam))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "docs" / "measurements",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    hill_specs = [
        # (temperature_K, ladder_type, nodes_list, modes_ratio_or_None, want_spectrum)
        (150.0, "select_modes", [256, 512, 1024, 2048, 4096, 8192], None, True),
        (150.0, "coupled_m_over_8", [512, 1024, 2048, 4096, 8192], "8", True),
        (100.0, "select_modes", [512, 1024, 2048, 4096, 8192], None, True),
        (100.0, "coupled_m_over_8", [1024, 2048, 4096, 8192], "8", True),
        (50.0, "select_modes", [2048, 4096, 8192, 16384], None, True),
        (50.0, "coupled_m_over_8", [2048, 4096, 8192], "8", True),
        (50.0, "coupled_m_over_8", [16384], "8", False),
        (20.0, "select_modes", [4096, 8192, 16384, 32768], None, False),
        (20.0, "coupled_m_over_8", [4096, 8192], "8", True),
        (20.0, "coupled_m_over_8", [16384, 32768], "8", False),
        (10.0, "coupled_m_over_8", [4096, 8192], "8", True),
        (10.0, "coupled_m_over_8", [16384], "8", False),
        (10.0, "select_modes_audit", [16384, 32768, 65536], None, False),
        (5.0, "coupled_m_over_8", [4096, 8192, 16384], "8", False),
        (5.0, "select_modes_audit", [32768, 65536, 131072], None, False),
    ]

    hill_rows: list[dict] = []
    ladder_state: dict[tuple[float, str], tuple[list[dict], float | None]] = {}
    for temp, ladder_kind, nodes_list, ratio, want_spectrum in hill_specs:
        mode = "audit" if ladder_kind == "select_modes_audit" else "hill"
        cli = ["--mode", mode, "--temperature", str(temp)]
        if ratio is not None:
            cli += ["--modes-ratio", ratio]
        if want_spectrum:
            cli.append("--spectrum")
        print(f"[hill] running {' '.join(cli)} --nodes {','.join(map(str, nodes_list))}", flush=True)
        rows = run_hill_nodes(cli, temp, mode, nodes_list)
        key = (temp, ladder_kind)
        good_rows, prev_r4 = ladder_state.get(key, ([], None))
        for row in rows:
            row["ladder"] = ladder_kind
            if row.get("status") in ("coarse_refused", "overflow_or_nonfinite", "failed"):
                hill_rows.append(row)
                continue
            row["status"] = "audit_only" if mode == "audit" else "ok"
            if mode == "hill":
                good_rows.append(row)
                if len(good_rows) >= 2 and ladder_kind == "coupled_m_over_8":
                    r4 = richardson_pair(
                        good_rows[-2]["ln_kappa"], good_rows[-1]["ln_kappa"], 4
                    )
                    row["richardson_4"] = r4
                    if prev_r4 is not None:
                        row["richardson_4_change"] = abs(r4 - prev_r4)
                    prev_r4 = r4
                row["cond_bar_rms"] = conditioning_bar_rms(row)
                row["cond_bar_weyl"] = conditioning_bar_weyl(row)
            hill_rows.append(row)
        ladder_state[key] = (good_rows, prev_r4)

    rp_specs = [
        (150.0, "256,512,1024,2048,4096"),
        (100.0, "256,512,1024,2048,4096"),
        (50.0, "512,1024,2048,4096"),
        (20.0, "512,1024,2048,4096"),
    ]

    rp_rows: list[dict] = []
    for temp, nodes_csv in rp_specs:
        cli = ["--mode", "rp", "--temperature", str(temp), "--nodes", nodes_csv]
        print(f"[rp] running {' '.join(cli)}", flush=True)
        rows = run_oracle(cli)
        prev_r2 = None
        for idx, row in enumerate(rows):
            if idx >= 1:
                r2 = richardson_pair(rows[idx - 1]["ln_kappa"], row["ln_kappa"], 2)
                row["richardson_2"] = r2
                if prev_r2 is not None:
                    row["richardson_2_change"] = abs(r2 - prev_r2)
                prev_r2 = r2
            rp_rows.append(row)

    hill_fields = [
        "temperature_K",
        "ladder",
        "mode",
        "status",
        "nodes",
        "unique_beads",
        "k_count",
        "modes",
        "matrix_dim",
        "matrix_bytes",
        "bordered_peak_bytes",
        "orbit_forces",
        "orbit_hvps",
        "hill_hvps",
        "ln_kappa",
        "raw",
        "action",
        "action_tol",
        "phase",
        "log_2sinh",
        "coupling",
        "third_order",
        "n_negative_kept",
        "max_abs_w",
        "diag_max",
        "negative_eigenvalues",
        "most_negative_eigenvalue",
        "lambda_0",
        "lambda_1",
        "lambda_2",
        "cond_bar_rms",
        "cond_bar_weyl",
        "richardson_4",
        "richardson_4_change",
        "orbit_wall_s",
        "wall_s",
        "error",
    ]
    hill_csv_path = args.out_dir / "proton-hill-oracle-ladder.csv"
    with hill_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=hill_fields, lineterminator="\n")
        writer.writeheader()
        for row in hill_rows:
            smallest = row.get("smallest_abs_eigenvalues")
            out = {k: row.get(k, "") for k in hill_fields}
            if isinstance(smallest, list):
                out["lambda_0"] = smallest[0] if len(smallest) > 0 else ""
                out["lambda_1"] = smallest[1] if len(smallest) > 1 else ""
                out["lambda_2"] = smallest[2] if len(smallest) > 2 else ""
            for k, v in list(out.items()):
                if v is None:
                    out[k] = ""
            writer.writerow(out)

    rp_fields = [
        "temperature_K",
        "nodes",
        "matrix_dim",
        "matrix_bytes",
        "orbit_forces",
        "rp_forces",
        "rp_newton_steps",
        "max_residual",
        "ln_kappa",
        "raw",
        "action",
        "action_tol",
        "phase",
        "log_2sinh",
        "n_negative_kept",
        "richardson_2",
        "richardson_2_change",
        "orbit_wall_s",
        "wall_s",
    ]
    rp_csv_path = args.out_dir / "proton-rp-oracle-ladder.csv"
    with rp_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rp_fields, lineterminator="\n")
        writer.writeheader()
        for row in rp_rows:
            out = {k: ("" if row.get(k) is None else row.get(k)) for k in rp_fields}
            writer.writerow(out)

    avail_bytes = available_memory_bytes()
    summary_fields = [
        "temperature_K",
        "finest_nodes",
        "finest_modes",
        "finest_matrix_dim",
        "finest_ln_kappa",
        "richardson_4",
        "richardson_4_change",
        "finest_third_order",
        "orbit_action_tol",
        "measured_negative_eigenvalues",
        "measured_most_negative_eigenvalue",
        "cond_bar_rms",
        "derived_bar",
        "required_select_modes",
        "required_matrix_dim",
        "required_peak_gib",
        "status",
    ]
    summary_rows = []
    for temp in (150.0, 100.0, 50.0, 20.0, 10.0, 5.0):
        coupled_all = [
            r
            for r in hill_rows
            if r["temperature_K"] == temp
            and r["ladder"] == "coupled_m_over_8"
            and r["status"] in ("ok", "overflow_or_nonfinite", "failed")
        ]
        finest = coupled_all[-1]
        spec_rows = [
            r
            for r in coupled_all
            if r.get("most_negative_eigenvalue") is not None
        ]
        last_spec = spec_rows[-1] if spec_rows else {}
        sel_rows = [
            r
            for r in hill_rows
            if r["temperature_K"] == temp
            and r["ladder"] in ("select_modes", "select_modes_audit")
            and r["status"] in ("ok", "audit_only")
        ]
        sel_last = sel_rows[-1] if sel_rows else {}

        neg_cnt = last_spec.get("negative_eigenvalues")
        cond_rms = last_spec.get("cond_bar_rms")
        cond_bar_ln = derived_negative_mode_bar(last_spec)
        r4 = finest.get("richardson_4")
        r4_chg = finest.get("richardson_4_change")
        third = abs(finest.get("third_order", 0.0)) if finest.get("third_order") is not None else None
        action_tol = finest.get("action_tol") or last_spec.get("action_tol") or sel_last.get("action_tol")
        req_bytes = sel_last.get("bordered_peak_bytes")
        has_overflow = any(r["status"] == "overflow_or_nonfinite" for r in coupled_all)

        if (
            finest["status"] == "ok"
            and cond_bar_ln is not None
            and neg_cnt == 1
            and finest.get("n_negative_kept") == 1
            and action_tol is not None
            and third is not None
        ):
            derived_bar = (
                (r4_chg if r4_chg is not None else 0.0)
                + third
                + action_tol
                + cond_bar_ln
            )
            status = "resolved"
        else:
            derived_bar = ""
            exceeds_mem = (
                avail_bytes is not None
                and req_bytes is not None
                and req_bytes > avail_bytes
            )
            if exceeds_mem or has_overflow:
                status = "failed_conditioning_and_memory"
            else:
                status = "failed_conditioning"

        summary_rows.append(
            {
                "temperature_K": temp,
                "finest_nodes": finest["nodes"],
                "finest_modes": finest.get("modes", ""),
                "finest_matrix_dim": finest.get("matrix_dim", ""),
                "finest_ln_kappa": finest.get("ln_kappa", ""),
                "richardson_4": "" if r4 is None else r4,
                "richardson_4_change": "" if r4_chg is None else r4_chg,
                "finest_third_order": finest.get("third_order", ""),
                "orbit_action_tol": "" if action_tol is None else action_tol,
                "measured_negative_eigenvalues": "" if neg_cnt is None else neg_cnt,
                "measured_most_negative_eigenvalue": (
                    ""
                    if last_spec.get("most_negative_eigenvalue") is None
                    else last_spec["most_negative_eigenvalue"]
                ),
                "cond_bar_rms": "" if cond_rms is None else cond_rms,
                "derived_bar": derived_bar,
                "required_select_modes": sel_last.get("modes", ""),
                "required_matrix_dim": sel_last.get("matrix_dim", ""),
                "required_peak_gib": (
                    ""
                    if req_bytes is None
                    else f"{req_bytes / (1024.0 ** 3):.4f}"
                ),
                "status": status,
            }
        )

    summary_csv_path = args.out_dir / "proton-hill-oracle-summary.csv"
    with summary_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)

    for p in (hill_csv_path, summary_csv_path, rp_csv_path):
        print(f"{p.relative_to(ROOT)} sha256={sha256_file(p)}", flush=True)


if __name__ == "__main__":
    main()
