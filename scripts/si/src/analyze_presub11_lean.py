#!/usr/bin/env python3
"""Generate presub11-bench-d-ipi-lean summary deterministically."""
import argparse
import itertools
import json
import math
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
REPO = SRC.parents[2]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from bench_presub11 import LN_KAPPA_BAR  # noqa: E402

RECORDS = REPO / "data" / "records"
DEFAULT_SAMPLES = RECORDS / "presub11-bench-d-ipi-lean-samples.jsonl"
DEFAULT_SUMMARY = RECORDS / "presub11-bench-d-ipi-lean-summary.json"
BEAD_INTERVAL = (11.4502260, 11.4502262)
REF_LN_KAPPA = 11.450226187272166


def type7_quantile(order, p):
    n = len(order)
    idx = (n - 1) * p
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(order[lo])
    frac = idx - lo
    return float(order[lo] + frac * (order[hi] - order[lo]))


def compact_summary(values):
    order = sorted(float(v) for v in values)
    n = len(order)
    if n < 6:
        raise ValueError(f"at least six samples are required, got {n}")
    median = (
        float((order[2] + order[3]) / 2.0)
        if n == 6
        else type7_quantile(order, 0.5)
    )
    q1 = type7_quantile(order, 0.25)
    q3 = type7_quantile(order, 0.75)
    return {
        "n": n,
        "median": median,
        "q1_type7": q1,
        "q3_type7": q3,
        "iqr": float(q3 - q1),
    }


def exact_mann_whitney_u(x, y):
    xs = [float(v) for v in x]
    ys = [float(v) for v in y]
    m, n = len(xs), len(ys)
    if m == 0 or n == 0:
        raise ValueError("samples must be non-empty")
    u1 = sum(
        1.0 if a > b else (0.5 if a == b else 0.0)
        for a in xs
        for b in ys
    )
    u2 = m * n - u1
    combined = sorted(xs + ys)
    if len(set(combined)) == m + n:
        dp = [[0] * (m * n + 1) for _ in range(m + 1)]
        dp[0][0] = 1
        for pos in range(m + n):
            nxt = [[0] * (m * n + 1) for _ in range(m + 1)]
            for k in range(min(pos, m) + 1):
                y_seen = pos - k
                if y_seen > n:
                    continue
                row = dp[k]
                if y_seen < n:
                    tgt_y = nxt[k]
                    for u, cnt in enumerate(row):
                        if cnt:
                            tgt_y[u] += cnt
                if k < m:
                    tgt_x = nxt[k + 1]
                    for u, cnt in enumerate(row):
                        if cnt:
                            tgt_x[u + y_seen] += cnt
            dp = nxt
        counts = dp[m]
        total = math.comb(m + n, m)
        u_min = int(min(u1, u2))
        if 2 * u_min == m * n:
            p_val = 1.0
        else:
            tail = sum(counts[: u_min + 1])
            p_val = min(1.0, 2.0 * tail / total)
        return float(u1), float(p_val)

    ranks = [0.0] * (m + n)
    i = 0
    while i < m + n:
        j = i + 1
        while j < m + n and combined[j] == combined[i]:
            j += 1
        avg = 0.5 * (i + j - 1) + 1.0
        for k in range(i, j):
            ranks[k] = avg
        i = j
    mean_u = 0.5 * m * n
    diff = abs(u1 - mean_u)
    total = math.comb(m + n, m)
    offset = m * (m + 1) / 2.0
    extreme = 0
    for sub in itertools.combinations(ranks, m):
        u_sub = sum(sub) - offset
        if abs(u_sub - mean_u) >= diff - 1e-12:
            extreme += 1
    return float(u1), float(min(1.0, extreme / total))


def interval_check(value):
    if value is None:
        return {"status": "not evaluable", "distance": None}
    lo, hi = BEAD_INTERVAL
    if lo <= value <= hi:
        return {"status": "inside", "distance": 0.0}
    if value < lo:
        return {"status": "outside below", "distance": lo - value}
    return {"status": "outside above", "distance": value - hi}


def summarize_arm_rows(rows):
    walls = [row["wall_s"] for row in rows]
    ln_vals = [
        row["converged_ln_kappa"]
        for row in rows
        if row["converged_ln_kappa"] is not None
        and row.get("ladder_meets_own_bar", True)
    ]
    wall_stats = compact_summary(walls) if walls else None
    ln_stats = compact_summary(ln_vals) if ln_vals else None
    meets = sum(
        1
        for row in rows
        if row.get("meets_bar")
        and row.get("ladder_meets_own_bar", True)
    )
    misses = len(rows) - meets
    refusals = sum(
        1 for row in rows if row.get("run_refusal", False)
    )
    return {
        "n": len(rows),
        "wall_s": wall_stats,
        "ln_kappa": ln_stats,
        "meets": meets,
        "misses": misses,
        "run_refusals": refusals,
        "interval_check": interval_check(
            ln_stats["median"] if ln_stats is not None else None
        ),
    }


def rung_table(ipi_rows):
    out = []
    for row in ipi_rows:
        rungs = []
        for r in row.get("ladder", []):
            srv = r.get("server", {})
            drv = r.get("driver", {})
            rungs.append(
                {
                    "factor": r["factor"],
                    "half_beads": r["half_beads"],
                    "full_beads": r["full_beads"],
                    "forces": r["forces"],
                    "wall_s": r["wall_s"],
                    "ln_kappa": r["ln_kappa"],
                    "optimization_converged": r[
                        "optimization_converged"
                    ],
                    "refusal": r.get("refusal", False),
                    "refusal_reason": r.get("refusal_reason"),
                    "server_exit_status": srv.get("exit_status"),
                    "server_signal": srv.get("terminating_signal"),
                    "server_peak_rss_anon_kib": srv.get(
                        "peak_rss_anon_kib"
                    ),
                    "server_peak_vmhwm_kib": srv.get("peak_vmhwm_kib"),
                    "driver_exit_status": drv.get("exit_status"),
                    "driver_signal": drv.get("terminating_signal"),
                    "driver_peak_rss_anon_kib": drv.get(
                        "peak_rss_anon_kib"
                    ),
                    "driver_peak_vmhwm_kib": drv.get("peak_vmhwm_kib"),
                }
            )
        out.append(
            {
                "run_order_index": row["run_order_index"],
                "cycle": row["cycle"],
                "wall_s": row["wall_s"],
                "converged_ln_kappa": row["converged_ln_kappa"],
                "bar_verdict": row["bar_verdict"],
                "run_refusal": row.get("run_refusal", False),
                "ladder_stop_reason": row.get("ladder_stop_reason"),
                "rungs": rungs,
            }
        )
    return out


def build_summary(records):
    header = next(
        r for r in records if r.get("record_type") == "campaign_header"
    )
    samples = [
        r for r in records if r.get("record_type") == "sample"
    ]
    spectral = [r for r in samples if r["arm"] == "spectral"]
    ipi = [r for r in samples if r["arm"] == "ipi"]
    spec_sum = summarize_arm_rows(spectral)
    ipi_sum = summarize_arm_rows(ipi)
    ratio = (
        ipi_sum["wall_s"]["median"] / spec_sum["wall_s"]["median"]
    )
    u_stat, p_val = exact_mann_whitney_u(
        [r["wall_s"] for r in spectral],
        [r["wall_s"] for r in ipi],
    )
    rung_refusals = sum(
        1
        for row in ipi
        for r in row.get("ladder", [])
        if r.get("refusal", False)
    )
    total_rungs = sum(len(row.get("ladder", [])) for row in ipi)
    lower_bound = ipi_sum["meets"] == 0
    return {
        "campaign": header["campaign"],
        "arm_label": header["arm_label"],
        "temperature_K": 150,
        "machine_identity_sha256": (
            header["machine"]["identity_sha256"]
        ),
        "vm_memory_note": header["vm_memory_note"],
        "config_sha256": header["config_sha256"],
        "quartiles": "Hyndman-Fan type 7",
        "reference_ln_kappa": REF_LN_KAPPA,
        "ln_kappa_bar": LN_KAPPA_BAR,
        "bead_interval": list(BEAD_INTERVAL),
        "spectral": spec_sum,
        "ipi_lean": ipi_sum,
        "ipi_lean_rung_refusals": rung_refusals,
        "ipi_lean_total_rungs": total_rungs,
        "wall_ratio_ipi_lean_over_spectral": ratio,
        "ratio_is_lower_bound": lower_bound,
        "ratio_label": "memory-lean i-PI config",
        "ratio_statement": (
            "lower bound on memory-lean i-PI config because no "
            "150 K lean i-PI run met the ln kappa bar within the "
            "ladder"
            if lower_bound
            else "matched-accuracy wall ratio for memory-lean i-PI "
            "config"
        ),
        "mann_whitney_u": float(u_stat),
        "mann_whitney_two_sided_p": float(p_val),
        "per_run_ipi_lean": rung_table(ipi),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--samples", type=Path, default=DEFAULT_SAMPLES
    )
    parser.add_argument(
        "--summary", type=Path, default=DEFAULT_SUMMARY
    )
    args = parser.parse_args()
    raw_lines = args.samples.read_text(encoding="utf-8").splitlines()
    records = [
        json.loads(line)
        for line in raw_lines
        if line.strip()
    ]
    summary = build_summary(records)
    text = json.dumps(summary, indent=2) + "\n"
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
