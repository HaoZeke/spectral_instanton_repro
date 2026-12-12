#!/usr/bin/env python3
"""Summaries for the bench-f nichols arm.

The Mann-Whitney statistic is the exact two-sided test.
Its null counts are computed with the standard library only.
"""
import csv
import datetime
import io
import json
import textwrap
from pathlib import Path

SRC = Path(__file__).resolve().parent
REPO = SRC.parents[2]
RECORDS = REPO / "data" / "records"
BENCH_B_SAMPLES = RECORDS / "presub11-bench-a-samples.jsonl"
BEAD_INTERVAL = (11.4502260, 11.4502262)


def show(value):
    if value is None:
        return "unavailable"
    if isinstance(value, float):
        return json.dumps(value)
    return str(value)


def wrap_text(text, width=72):
    out = []
    for para in text.split("\n"):
        if not para.strip():
            out.append("")
            continue
        out.extend(textwrap.wrap(para, width=width) or [""])
    rendered = "\n".join(out).rstrip("\n")
    return rendered + "\n"


def bench_b_audit(path=None):
    path = Path(path) if path is not None else BENCH_B_SAMPLES
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ipi = [
        row
        for row in rows
        if row.get("record_type") == "sample"
        and row.get("arm") == "ipi"
        and row.get("temperature_K") == 150
    ]
    rungs = []
    for row in ipi:
        rungs.extend(row.get("ladder") or [])
    return {
        "runs": len(ipi),
        "orders": [row["run_order_index"] for row in ipi],
        "rungs": len(rungs),
        "converged": sum(
            1 for rung in rungs if rung.get("optimization_converged")
        ),
        "with_ln_kappa": sum(
            1 for rung in rungs if rung.get("ln_kappa") is not None
        ),
    }


def type7(values):
    sys_path = SRC
    import sys

    sys.path.insert(0, str(sys_path))
    from stats import type7_summary

    full = type7_summary(values)
    return {
        "n": full["n"],
        "median": full["median"],
        "q1_type7": full["q1_type7"],
        "q3_type7": full["q3_type7"],
        "iqr": full["iqr"],
    }


def interval_check(value):
    if value is None:
        return {"status": "not evaluable", "distance": None}
    lo, hi = BEAD_INTERVAL
    if lo <= value <= hi:
        return {"status": "inside", "distance": 0.0}
    if value < lo:
        return {"status": "outside below", "distance": lo - value}
    return {"status": "outside above", "distance": value - hi}


def recomputed_meet(row):
    if row.get("arm") == "ipi" and not row.get("ladder_meets_own_bar"):
        return False
    return bool(row.get("meets_bar"))


def counts_as_meet(row):
    verdict = row.get("bar_verdict")
    meets = row.get("meets_bar")
    index = row.get("run_order_index")
    if verdict not in ("meets", "misses") or type(meets) is not bool:
        raise ValueError(f"verdict mismatch run {index}")
    stored = verdict == "meets"
    if meets is not stored:
        raise ValueError(
            f"verdict mismatch run {index}: "
            "stored meets_bar and bar_verdict disagree"
        )
    if recomputed_meet(row) is not stored:
        raise ValueError(
            f"verdict mismatch run {index}: "
            "recompute disagrees with stored verdict "
            "on the ladder flag"
        )
    return meets


def median_type7(values):
    import numpy as np

    order = np.sort(np.asarray(list(values), dtype=np.float64))
    if order.size == 0:
        return None
    return float(np.quantile(order, 0.5, method="linear"))


def _fill_small(stats, rows, key):
    if stats[key] is not None or not rows:
        return stats
    if key == "wall_s":
        values = [row["wall_s"] for row in rows]
    else:
        values = stats["ln_kappa_values"]
    if not values:
        return stats
    stats[key] = {"n": len(values), "median": median_type7(values)}
    return stats


def is_pre_fix(row, marked):
    return (
        row.get("row_label") == "pre-fix"
        or row.get("run_order_index") in marked
    )


def calendar_span_s(row):
    start = datetime.datetime.fromisoformat(row["started_at"])
    end = datetime.datetime.fromisoformat(row["ended_at"])
    return (end - start).total_seconds()


def long_calendar_rows(samples, marked):
    found = []
    for row in samples:
        if row.get("arm") != "ipi" or not is_pre_fix(row, marked):
            continue
        if not row.get("started_at") or not row.get("ended_at"):
            continue
        span = calendar_span_s(row)
        if span > float(row["wall_s"]) + 3600.0:
            found.append(row)
    return found


def corrected_labels(records):
    labels = {}
    for row in records:
        if row.get("record_type") != "CORRECTED":
            continue
        label = row.get("row_label")
        indexes = row.get("run_order_index")
        if isinstance(indexes, int):
            indexes = [indexes]
        for index in indexes or []:
            labels[index] = label
    return labels


def calendar_sentence(rows):
    indexes = ", ".join(
        str(row["run_order_index"]) for row in rows
    )
    parts = [
        f"row {row['run_order_index']} "
        f"{show(calendar_span_s(row))} s"
        for row in rows
    ]
    walls = [float(row["wall_s"]) for row in rows]
    gaps = []
    for row in rows:
        rungs = row.get("ladder") or []
        if not rungs:
            raise ValueError("rung walls missing")
        total = sum(float(rung["wall_s"]) for rung in rungs)
        gaps.append(float(row["wall_s"]) - total)
    about = int(round(sum(walls) / len(walls)))
    detail = ", ".join(parts)
    return "\n".join(
        [
            "Walls are perf_counter time,",
            f"and on rows {indexes} the calendar spans are",
            detail,
            f"against wall_s of about {about} s,",
            "and the rung sums are "
            f"{show(min(gaps))}-{show(max(gaps))} "
            "s under wall_s.",
        ]
    )


def log_prefixes(logs):
    found = []
    seen = set()
    for row in logs or []:
        name = row.get("name") or ""
        prefix = name.split("/", 1)[0]
        if prefix and prefix not in seen:
            seen.add(prefix)
            found.append(prefix)
    return found


def ipi_out_by_bead(logs, prefix):
    found = {}
    for row in logs or []:
        name = row.get("name") or ""
        parts = name.split("/")
        if (
            len(parts) == 3
            and parts[0] == prefix
            and parts[2] == "ipi.out"
        ):
            found[parts[1]] = row.get("sha256")
    return found


def unscored_log_notes(logs, samples):
    scored = {
        f"run-{row['run_order_index']:03d}"
        for row in samples
        if row.get("arm") == "ipi"
    }
    notes = []
    for prefix in log_prefixes(logs):
        if prefix in scored:
            continue
        item = {"prefix": prefix, "scored": False}
        if prefix == "run-007-stopped":
            scored_row = next(
                row
                for row in samples
                if row.get("run_order_index") == 7
                and row.get("arm") == "ipi"
            )
            started = scored_row["started_at"]
            own = ipi_out_by_bead(logs, prefix)
            if not own:
                raise ValueError("stopped ipi.out missing")
            for other in scored:
                theirs = ipi_out_by_bead(logs, other)
                shared = [
                    bead
                    for bead, digest in own.items()
                    if theirs.get(bead) == digest
                ]
                if shared:
                    raise ValueError(
                        "stopped ipi.out matches a scored run"
                    )
            day = started[:10]
            item["date"] = day
            item["scored_run"] = "run-007"
            item["scored_run_started_at"] = started
            item["note"] = (
                f"Note {day}: run-007-stopped is an "
                "operator-renamed tree. The runner does not "
                "create that name. Its ipi.out hashes match "
                "no scored run, and it has no sample row, so "
                "it is not scored. The scored run-007 started "
                f"{started} and is the only deposited row "
                "for that index. A wall_budget or oom stop "
                "keeps its row and is not retried. The "
                "deposited records do not order this tree "
                "against that start, so they do not show "
                "whether it is an earlier operator stop or "
                "a later retry. Either way it is unscored "
                "and is outside the n=3 median."
            )
        else:
            item["note"] = (
                f"{prefix} is an unscored log prefix."
            )
        notes.append(item)
    return notes


def headline_samples(samples, predates):
    marked = set(predates or [])
    return [
        row for row in samples if not is_pre_fix(row, marked)
    ]


def compare_arms(spectral, ipi):
    spec = _fill_small(arm_rows(spectral), spectral, "wall_s")
    spec = _fill_small(spec, spectral, "ln_kappa")
    ipi_sum = _fill_small(arm_rows(ipi), ipi, "wall_s")
    ipi_sum = _fill_small(ipi_sum, ipi, "ln_kappa")
    ratio = None
    if spec["wall_s"] is not None and ipi_sum["wall_s"] is not None:
        ratio = ipi_sum["wall_s"]["median"] / spec["wall_s"]["median"]
    u_stat = None
    p_val = None
    if spectral and ipi:
        u_stat, p_val = mann_whitney_exact(
            [row["wall_s"] for row in spectral],
            [row["wall_s"] for row in ipi],
        )
    censored = sum(
        1
        for row in ipi
        if row.get("ladder_stop_reason") in {"wall_budget", "oom"}
        or row.get("outer_killed_for_budget")
    )
    lower = censored > 0 or ipi_sum["meets"] < ipi_sum["n"]
    return {
        "spectral": spec,
        "ipi": ipi_sum,
        "wall_ratio_ipi_over_spectral": ratio,
        "ratio_is_lower_bound": lower,
        "censored_ipi_runs": censored,
        "mann_whitney_u": u_stat,
        "mann_whitney_two_sided_p": p_val,
    }


def ladder_open(rows):
    if not rows or rows[0].get("arm") != "ipi":
        return False
    return all(
        row.get("ladder_meets_own_bar") is not True for row in rows
    )


def arm_rows(rows):
    walls = [row["wall_s"] for row in rows]
    open_ladder = ladder_open(rows)
    ipi = bool(rows) and rows[0].get("arm") == "ipi"
    ln_vals = []
    if not open_ladder:
        for row in rows:
            if row.get("converged_ln_kappa") is None:
                continue
            flag = row.get("ladder_meets_own_bar")
            if ipi:
                if flag is True:
                    ln_vals.append(row["converged_ln_kappa"])
            elif flag is not False:
                ln_vals.append(row["converged_ln_kappa"])
    meets = sum(1 for row in rows if counts_as_meet(row))
    misses = len(rows) - meets
    return {
        "n": len(rows),
        "wall_s": type7(walls) if len(walls) >= 6 else None,
        "ln_kappa": type7(ln_vals) if len(ln_vals) >= 6 else None,
        "ln_kappa_values": ln_vals,
        "ladder_open": open_ladder,
        "meets": meets,
        "misses": misses,
    }


def rung_view(row):
    rungs = []
    for rung in row.get("ladder") or []:
        srv = rung.get("server") or {}
        drv = rung.get("driver") or {}
        cg = rung.get("cgroup_events_delta") or {}
        rungs.append(
            {
                "factor": rung.get("factor"),
                "half_beads": rung.get("half_beads"),
                "full_beads": rung.get("full_beads"),
                "steps_used": rung.get("steps_used"),
                "steps_cap": rung.get("steps_cap"),
                "hit_step_cap": rung.get("hit_step_cap"),
                "forces": rung.get("forces"),
                "wall_s": rung.get("wall_s"),
                "ln_kappa": rung.get("ln_kappa"),
                "optimization_converged": rung.get(
                    "optimization_converged"
                ),
                "rung_stop": rung.get("rung_stop"),
                "server_exit_status": srv.get("exit_status"),
                "server_signal": srv.get("terminating_signal"),
                "server_rss_after_exec_kib": srv.get(
                    "rss_anon_after_exec_kib"
                ),
                "server_peak_rss_anon_kib": srv.get(
                    "peak_rss_anon_kib"
                ),
                "driver_exit_status": drv.get("exit_status"),
                "driver_signal": drv.get("terminating_signal"),
                "driver_rss_after_exec_kib": drv.get(
                    "rss_anon_after_exec_kib"
                ),
                "driver_peak_rss_anon_kib": drv.get(
                    "peak_rss_anon_kib"
                ),
                "cgroup_oom": cg.get("oom"),
                "cgroup_oom_kill": cg.get("oom_kill"),
                "cgroup_oom_group_kill": cg.get("oom_group_kill"),
            }
        )
    return rungs


def _null_count(size_x, size_y, score, cache):
    if (
        score < 0
        or size_x < 0
        or size_y < 0
        or score > size_x * size_y
    ):
        return 0
    key = (size_x, size_y, score)
    if key in cache:
        return cache[key]
    if score == 0:
        cache[key] = 1
        return 1
    value = _null_count(
        size_x - 1, size_y, score - size_y, cache
    ) + _null_count(size_x, size_y - 1, score, cache)
    cache[key] = value
    return value


def mann_whitney_exact(first, second):
    left = [float(value) for value in first]
    right = [float(value) for value in second]
    n1 = len(left)
    n2 = len(right)
    pooled = [(value, 0) for value in left]
    pooled.extend((value, 1) for value in right)
    pooled.sort(key=lambda item: item[0])
    ranks = [0.0] * len(pooled)
    start = 0
    while start < len(pooled):
        end = start
        while (
            end + 1 < len(pooled)
            and pooled[end + 1][0] == pooled[start][0]
        ):
            end += 1
        average = (start + end + 2) / 2.0
        for slot in range(start, end + 1):
            ranks[slot] = average
        start = end + 1
    rank_sum = sum(
        ranks[slot]
        for slot, item in enumerate(pooled)
        if item[1] == 0
    )
    u1 = rank_sum - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    tail = int(max(u1, u2))
    cache = {}
    counts = [
        _null_count(n1, n2, score, cache)
        for score in range(n1 * n2 + 1)
    ]
    total = sum(counts)
    mass = sum(counts[: n1 * n2 - tail + 1])
    p_value = 2.0 * mass / total
    if p_value > 1.0:
        p_value = 1.0
    if u1 == int(u1):
        u1 = int(u1)
    return u1, p_value


def build_summary(records, logs=None):
    import bench_presub11_f as bench

    header = next(
        row
        for row in records
        if row.get("record_type") == "campaign_header"
    )
    samples = [
        row for row in records if row.get("record_type") == "sample"
    ]
    predates = []
    for row in records:
        if row.get("record_type") != "harness_fix_marker":
            continue
        predates.extend(row.get("predates_fix") or [])
    marked = set(predates)
    labels = corrected_labels(records)
    post = headline_samples(samples, predates)
    headline = compare_arms(
        [row for row in post if row["arm"] == "spectral"],
        [row for row in post if row["arm"] == "ipi"],
    )
    pooled = compare_arms(
        [row for row in samples if row["arm"] == "spectral"],
        [row for row in samples if row["arm"] == "ipi"],
    )
    temps = [row["temperature_K"] for row in samples]
    if not temps or any(value != temps[0] for value in temps):
        raise ValueError("temperature mismatch")
    temperature_K = temps[0]
    spec = headline["spectral"]
    ipi_sum = headline["ipi"]
    ratio = headline["wall_ratio_ipi_over_spectral"]
    u_stat = headline["mann_whitney_u"]
    p_val = headline["mann_whitney_two_sided_p"]
    censored = headline["censored_ipi_runs"]
    lower = headline["ratio_is_lower_bound"]
    per_run = []
    for row in samples:
        counts_as_meet(row)
        item = {
            "run_order_index": row["run_order_index"],
            "cycle": row["cycle"],
            "arm": row["arm"],
            "wall_s": row["wall_s"],
            "converged_ln_kappa": row.get("converged_ln_kappa"),
            "ln_kappa_error": row.get("ln_kappa_error"),
            "meets_bar": row["meets_bar"],
            "bar_verdict": row["bar_verdict"],
            "ladder_stop_reason": row.get("ladder_stop_reason"),
            "optimization_converged": row.get("optimization_converged"),
        }
        label = labels.get(row["run_order_index"])
        if label:
            item["row_label"] = label
        if row["arm"] == "ipi":
            item["rungs"] = rung_view(row)
        else:
            outer = row.get("outer_process") or {}
            item["rss_after_exec_kib"] = outer.get(
                "rss_anon_after_exec_kib"
            )
            item["peak_rss_anon_kib"] = outer.get("peak_rss_anon_kib")
        per_run.append(item)
    if ipi_sum.get("ladder_open"):
        ln_check = {"status": "unclassified", "distance": None}
    else:
        ln_median = (
            ipi_sum["ln_kappa"]["median"]
            if ipi_sum["ln_kappa"] is not None
            else None
        )
        ln_check = interval_check(ln_median)
    sensitivity = None
    if any(is_pre_fix(row, marked) for row in samples):
        sensitivity = {
            "label": "pooled",
            "predates_fix": list(predates),
            "spectral": pooled["spectral"],
            "ipi": pooled["ipi"],
            "wall_ratio_ipi_over_spectral": pooled[
                "wall_ratio_ipi_over_spectral"
            ],
            "ratio_is_lower_bound": pooled["ratio_is_lower_bound"],
            "censored_ipi_runs": pooled["censored_ipi_runs"],
            "mann_whitney_u": pooled["mann_whitney_u"],
            "mann_whitney_two_sided_p": pooled[
                "mann_whitney_two_sided_p"
            ],
            "mann_whitney_method": "exact",
            "mann_whitney_library": "stdlib",
            "mann_whitney_sample_order": ["spectral", "ipi"],
        }
    result = {
        "campaign": header["campaign"],
        "arm_label": header["arm_label"],
        "temperature_K": temperature_K,
        "quartiles": "Hyndman-Fan type 7",
        "judge_reference_ln_kappa": bench.REF_LN_KAPPA,
        "ln_kappa_bar": bench.LN_KAPPA_BAR,
        "total_steps": bench.TOTAL_STEPS,
        "wall_budget_s": bench.WALL_BUDGET_S,
        "bead_interval": list(BEAD_INTERVAL),
        "bench_b_150_ipi": bench_b_audit(),
        "spectral": spec,
        "ipi": ipi_sum,
        "ipi_interval_check": ln_check,
        "wall_ratio_ipi_over_spectral": ratio,
        "ratio_is_lower_bound": lower,
        "censored_ipi_runs": censored,
        "mann_whitney_u": u_stat,
        "mann_whitney_two_sided_p": p_val,
        "mann_whitney_method": "exact",
        "mann_whitney_library": "stdlib",
        "mann_whitney_sample_order": ["spectral", "ipi"],
        "predates_fix": predates,
        "headline_run_order_index": [
            row["run_order_index"] for row in post
        ],
        "per_run": per_run,
        "log_sha256": logs or [],
    }
    if sensitivity is not None:
        result["sensitivity"] = sensitivity
    noted = long_calendar_rows(samples, marked)
    if noted:
        result["calendar_span_sentence"] = calendar_sentence(
            noted
        )
        result["calendar_span_label_at"] = noted[0][
            "run_order_index"
        ]
    result["unscored_logs"] = unscored_log_notes(logs, samples)
    return result


def _csv(rows, fields):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(fields)
    for row in rows:
        writer.writerow(
            [
                "" if row.get(key) is None else row.get(key)
                for key in fields
            ]
        )
    return buf.getvalue()


def runs_csv(summary):
    fields = [
        "run_order_index",
        "cycle",
        "arm",
        "wall_s",
        "converged_ln_kappa",
        "ln_kappa_error",
        "meets_bar",
        "bar_verdict",
        "ladder_stop_reason",
        "optimization_converged",
    ]
    return _csv(summary["per_run"], fields)


def rungs_csv(summary):
    fields = [
        "run_order_index",
        "cycle",
        "factor",
        "half_beads",
        "steps_used",
        "steps_cap",
        "optimization_converged",
        "ln_kappa",
        "wall_s",
        "server_rss_after_exec_kib",
        "server_peak_rss_anon_kib",
        "driver_rss_after_exec_kib",
        "driver_peak_rss_anon_kib",
        "server_exit_status",
        "server_signal",
        "driver_exit_status",
        "driver_signal",
        "cgroup_oom",
        "cgroup_oom_kill",
        "rung_stop",
    ]
    flat = []
    for run in summary["per_run"]:
        if run["arm"] != "ipi":
            continue
        for rung in run.get("rungs") or []:
            item = {
                "run_order_index": run["run_order_index"],
                "cycle": run["cycle"],
            }
            item.update(rung)
            flat.append(item)
    return _csv(flat, fields)


def quartile_lines(block):
    spec = block["spectral"]
    ipi = block["ipi"]
    walls = spec.get("wall_s") or {}
    if "q1_type7" not in walls:
        return []
    return [
        "Spectral walls, type 7:",
        show(spec["wall_s"]),
        f"meets {spec['meets']} misses {spec['misses']}.",
        "Spectral ln kappa, type 7:",
        show(spec["ln_kappa"]),
        "",
        "i-PI walls, type 7:",
        show(ipi["wall_s"]),
        f"meets {ipi['meets']} misses {ipi['misses']}.",
        *(
            [
                "i-PI ln kappa:",
                "unclassified because the ladder is open.",
            ]
            if ipi.get("ladder_open")
            else [
                "i-PI ln kappa, type 7 "
                "(only when six values exist):",
                show(ipi["ln_kappa"]),
                "i-PI ln kappa values:",
                show(ipi["ln_kappa_values"]),
            ]
        ),
        "",
        "i-PI over spectral median wall ratio:",
        show(block["wall_ratio_ipi_over_spectral"]),
        (
            "lower bound (i-PI censored at the wall budget)."
            if block["ratio_is_lower_bound"]
            else "not a lower bound."
        ),
        f"censored i-PI runs: {block['censored_ipi_runs']}.",
        "Exact Mann-Whitney U, spectral then i-PI:",
        f"U {show(block['mann_whitney_u'])}",
        f"two-sided p {show(block['mann_whitney_two_sided_p'])}",
    ]


def headline_lines(summary):
    spec = summary["spectral"]
    ipi = summary["ipi"]
    if summary.get("predates_fix"):
        title = (
            f"Headline, post-fix only, n={spec['n']} per arm."
        )
    else:
        title = f"Headline, n={spec['n']} per arm."
    ipi_name = (
        "i-PI censored median wall"
        if summary["censored_ipi_runs"]
        else "i-PI median wall"
    )
    shown = show(summary["wall_ratio_ipi_over_spectral"])
    p_text = show(summary["mann_whitney_two_sided_p"])
    if summary["ratio_is_lower_bound"]:
        ratio_lines = [
            f"Ratio {shown} is a",
            "lower bound (i-PI censored at the wall budget).",
            f"Exact two-sided p {p_text}.",
        ]
    else:
        ratio_lines = [
            f"Ratio {shown} is not a lower bound.",
            f"Exact two-sided p {p_text}.",
        ]
    return [
        title,
        f"Spectral median wall {show(spec['wall_s']['median'])}.",
        f"{ipi_name} {show(ipi['wall_s']['median'])}.",
        *ratio_lines,
    ]


def sensitivity_lines(summary):
    sens = summary.get("sensitivity")
    if sens is None:
        return quartile_lines(summary)
    listed = ", ".join(str(item) for item in sens["predates_fix"])
    lines = [
        f"Sensitivity, pooled n={sens['spectral']['n']} per arm.",
        (
            f"Rows {listed} predate the harness/judge fix."
        ),
    ]
    note = summary.get("calendar_span_sentence")
    if note:
        lines.append(note)
    lines.extend(quartile_lines(sens))
    return lines


def render_report(summary):
    audit = summary["bench_b_150_ipi"]
    lines = [
        "# Bench-f nichols results",
        "",
        "Arm: presub11-bench-f-nichols. "
        f"Temperature {show(summary['temperature_K'])} K.",
        f"total_steps {summary['total_steps']}. "
        f"Wall budget {summary['wall_budget_s']} s.",
        f"Judge reference {show(summary['judge_reference_ln_kappa'])} "
        f"with bar {show(summary['ln_kappa_bar'])}.",
        "It is not an independent referee value.",
        "Note 2026-11-28: the sentence that this is not an "
        "independent referee value was added after the runs. "
        "The last sample started 2026-11-27T18:03:38+00:00. "
        "It changes no threshold.",
        "An i-PI extrapolation is a miss while its own bar is open.",
        "",
        *headline_lines(summary),
        "",
        *sensitivity_lines(summary),
        "",
        "Bench-b 150 K i-PI check from the committed samples:",
        f"runs {audit['runs']}, rungs {audit['rungs']}, "
        f"converged {audit['converged']}.",
        f"Orders: {audit['orders']}.",
        "",
        "Independent bead interval check on the i-PI median:",
        *(
            [
                "unclassified because the ladder is open.",
                "An inside/outside classification is not reported.",
            ]
            if summary["ipi_interval_check"].get("status")
            == "unclassified"
            else [show(summary["ipi_interval_check"])]
        ),
        "",
        *[
            item["note"]
            for item in summary.get("unscored_logs") or []
            if item.get("note")
        ],
        "",
        "Per run",
    ]
    for run in summary["per_run"]:
        lines.append(
            f"run {run['run_order_index']} cycle {run['cycle']} "
            f"{run['arm']}"
        )
        lines.append(
            f"wall {show(run['wall_s'])} "
            f"ln {show(run['converged_ln_kappa'])}"
        )
        if run.get("row_label"):
            lines.append(f"label {run['row_label']}")
            note = summary.get("calendar_span_sentence")
            if (
                note
                and run["run_order_index"]
                == summary.get("calendar_span_label_at")
            ):
                lines.append(note)
        lines.append(
            f"verdict {run['bar_verdict']} "
            f"stop {show(run['ladder_stop_reason'])}"
        )
        for rung in run.get("rungs") or []:
            lines.append(
                f"factor {rung['factor']} "
                f"steps {show(rung['steps_used'])} "
                f"conv {str(rung['optimization_converged']).lower()}"
            )
            lines.append(
                f"ln {show(rung['ln_kappa'])} "
                f"wall {show(rung['wall_s'])}"
            )
            lines.append(
                "server rss after "
                f"{show(rung['server_rss_after_exec_kib'])} "
                f"peak {show(rung['server_peak_rss_anon_kib'])}"
            )
            lines.append(
                "driver rss after "
                f"{show(rung['driver_rss_after_exec_kib'])} "
                f"peak {show(rung['driver_peak_rss_anon_kib'])}"
            )
            lines.append(
                f"exit {show(rung['server_exit_status'])}/"
                f"{show(rung['driver_exit_status'])} "
                f"sig {show(rung['server_signal'])}/"
                f"{show(rung['driver_signal'])} "
                f"oom {show(rung['cgroup_oom_kill'])} "
                f"stop {show(rung['rung_stop'])}"
            )
        lines.append("")
    text = wrap_text("\n".join(lines))
    for lineno, line in enumerate(text.splitlines(), 1):
        if len(line) > 72:
            raise RuntimeError(
                f"report line {lineno} is {len(line)} cols"
            )
    return text
