#!/usr/bin/env python3
"""Checks for the bench-f nichols runner. No i-PI process is started."""
import csv
import datetime
import hashlib
import io
import json
import math
import os
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent / "si" / "src"
sys.path.insert(0, str(SRC))

import analyze_presub11_f as az  # noqa: E402
import bench_presub11 as shared  # noqa: E402
import bench_presub11_f as bench  # noqa: E402


def fail(message):
    raise SystemExit(message)


def same_paragraph(text, left, right):
    for block in text.split("\n\n"):
        flat = " ".join(block.split())
        if left in flat and right in flat:
            return True
    return False


PRE_FIX_NOTE = (
    "The pre-fix label for runs 1-6 is recorded here. "
    "The deposited sample lines are unchanged."
)
LOG_MANIFEST = (
    "201fe366911b119010163c6c2d582faa"
    "eacdfdca848f1a3c7475659a33b8a4e0"
)


def pre_fix_row(row):
    return (
        row.get("row_label") == "pre-fix"
        and row.get("date") == "2026-11-28"
        and row.get("note") == PRE_FIX_NOTE
    )


def log_manifest_digest(rows):
    payload = json.dumps(
        rows, separators=(",", ":"), sort_keys=True
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def test_protocol_constants():
    if bench.TOTAL_STEPS != 200:
        fail("total_steps")
    if bench.BENCH_B_STEPS != 20:
        fail("bench-b steps")
    if bench.WALL_BUDGET_S != 36000:
        fail("wall budget")
    if bench.CYCLES != 6 or bench.CORE != 0:
        fail("n or core")
    if bench.LN_KAPPA_BAR != 1e-4:
        fail("bar")
    if bench.REF_LN_KAPPA != 11.450226187272166:
        fail("reference")
    if bench.MAX_FORCES != 1_000_000:
        fail("force cap")
    if bench.START_FACTOR != 16 or bench.MAX_FACTOR != 2048:
        fail("ladder")
    if bench.TEMPERATURE != 150.0:
        fail("temperature")
    if bench.TEMPERATURE_STR != "150":
        fail("temperature")


def test_schedule_is_abba():
    plan = bench.schedule(6)
    arms = [step["arm"] for step in plan]
    # SI IS SI IS SI IS, which is ABBA repeated.
    expect = []
    for cycle in range(1, 7):
        pair = ["spectral", "ipi"] if cycle % 2 else ["ipi", "spectral"]
        expect.extend(pair)
    if arms != expect or len(plan) != 12:
        fail(f"schedule {arms}")
    cycles = [step["cycle"] for step in plan]
    expect_cycles = [c for c in range(1, 7) for _ in range(2)]
    if cycles != expect_cycles:
        fail("cycles")
    if any(step["temperature"] != "150" for step in plan):
        fail("temperature")


def test_only_total_steps_changes():
    before = "a\n" + bench.OLD_STEPS + "\nb\n"
    after = bench.raise_steps(before)
    bench.only_steps_differ(before, after)
    if bench.NEW_STEPS not in after or bench.OLD_STEPS in after:
        fail("replacement")
    try:
        bench.raise_steps("no cap\n")
    except RuntimeError:
        return
    fail("missing cap was accepted")


def test_steps_count_is_not_the_last_index():
    text = "\n".join(
        f" Instanton optimization STEP {i}" for i in range(20)
    )
    if bench.steps_used(text) != 20:
        fail("step count")


def test_bench_b_records_are_zero_of_48():
    audit = az.bench_b_audit()
    if audit["runs"] != 6 or audit["rungs"] != 48:
        fail(f"counts {audit}")
    if audit["converged"] != 0 or audit["with_ln_kappa"] != 0:
        fail(f"converged {audit}")
    if audit["orders"] != [2, 33, 36, 37, 40, 41]:
        fail(f"orders {audit['orders']}")


def test_decode_signal():
    row = bench.decode_exit(-9)
    if row["exit_status"] is not None or row["terminating_signal"] != 9:
        fail(f"signal {row}")
    if bench.decode_exit(0)["exit_status"] != 0:
        fail("status")


def test_dmesg_oom_record_is_ints():
    lines = [
        "oom-kill /aa/bb/cc",
        "note /aa bb/cc tail",
        "oom-kill C:\\aa\\bb",
        "oom-kill \u2215aa\u2215bb \uff0fcc",
        "https://example.com/oom-kill/unit",
        "oom-kill: cpuset=/ task_memcg=/system.slice/unit.service",
        (
            "Killed process 4321 (/aa bb/cc) total-vm:10kB, "
            "anon-rss:2048kB, file-rss:0kB"
        ),
        "memory cgroup limit",
        "Killed process nope (worker) anon-rss:9kB",
    ]
    row = shared.dmesg_oom_fields(lines)
    if set(row) != {"dmesg_oom_count", "dmesg_oom_killed"}:
        fail("dmesg fields")
    if row["dmesg_oom_killed"] != [
        {"pid": 4321, "anon_rss_kb": 2048}
    ]:
        fail("dmesg killed")
    if row["dmesg_oom_count"] != 8:
        fail("dmesg count")

    def walk(value):
        if isinstance(value, str):
            fail("dmesg string")
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif type(value) is not int:
            fail("dmesg type")

    walk(row)
    for name in ("bench_presub11_f.py", "bench_presub11_lean.py"):
        source = (SRC / name).read_text(encoding="utf-8")
        if (
            "sanitize_dmesg_line" in source
            or "dmesg_oom_lines" in source
        ):
            fail("dmesg text")
        if "dmesg_oom_fields" not in source:
            fail("dmesg helper")


def test_overlong_oom_digits_are_skipped():
    line = "Killed process " + ("9" * 4301) + " (x) anon-rss:2kB"
    row = shared.dmesg_oom_fields([line])
    if row["dmesg_oom_killed"] != []:
        fail("overlong killed")
    if row["dmesg_oom_count"] != 1:
        fail("overlong count")


def test_undecodable_dmesg_stays_decoded():
    import bench_presub11_lean as lean

    folder = Path(tempfile.mkdtemp())
    script = folder / "dmesg"
    script.write_text("#!/bin/sh\nprintf '\\377'\n", encoding="ascii")
    script.chmod(0o755)
    old = os.environ.get("PATH", "")
    os.environ["PATH"] = str(folder) + os.pathsep + old
    try:
        for reader in (bench.read_dmesg_lines, lean.read_dmesg_lines):
            got = reader()
            if got is None:
                continue
            if not isinstance(got, list):
                fail("dmesg return")
            for item in got:
                if not isinstance(item, str):
                    fail("dmesg raw")
                if "\xff" in item:
                    fail("dmesg raw")
                item.encode("utf-8")
    finally:
        os.environ["PATH"] = old


def test_csv_and_exact_mwu():
    header = {
        "record_type": "campaign_header",
        "campaign": "presub11-bench-f-nichols",
        "arm_label": "nichols, converged",
    }
    records = [header]
    for index, wall in enumerate([1, 2, 3, 4, 5, 6], start=1):
        records.append(
            {
                "record_type": "sample",
                "run_order_index": index,
                "cycle": index,
                "arm": "spectral",
                "temperature_K": 150,
                "wall_s": float(wall),
                "converged_ln_kappa": 11.450226187272166,
                "ln_kappa_error": 0.0,
                "meets_bar": True,
                "bar_verdict": "meets",
                "ladder_stop_reason": None,
                "optimization_converged": True,
                "outer_process": {
                    "rss_anon_after_exec_kib": 10,
                    "peak_rss_anon_kib": 12,
                },
            }
        )
    for index, wall in enumerate([10, 20, 30, 40, 50, 60], start=7):
        records.append(
            {
                "record_type": "sample",
                "run_order_index": index,
                "cycle": index - 6,
                "arm": "ipi",
                "temperature_K": 150,
                "wall_s": float(wall),
                "converged_ln_kappa": None,
                "ln_kappa_error": None,
                "meets_bar": False,
                "bar_verdict": "misses",
                "ladder_stop_reason": "wall_budget",
                "optimization_converged": False,
                "ladder": [
                    {
                        "factor": 16,
                        "half_beads": 32,
                        "full_beads": 64,
                        "steps_used": 200,
                        "steps_cap": 200,
                        "hit_step_cap": True,
                        "forces": 1,
                        "wall_s": float(wall),
                        "ln_kappa": None,
                        "optimization_converged": False,
                        "rung_stop": "wall_budget",
                        "server": {
                            "exit_status": None,
                            "terminating_signal": 15,
                            "rss_anon_after_exec_kib": 100,
                            "peak_rss_anon_kib": 200,
                        },
                        "driver": {
                            "exit_status": None,
                            "terminating_signal": 15,
                            "rss_anon_after_exec_kib": 50,
                            "peak_rss_anon_kib": 80,
                        },
                        "cgroup_events_delta": {
                            "oom": 0,
                            "oom_kill": 0,
                            "oom_group_kill": 0,
                        },
                    }
                ],
            }
        )
    summary = az.build_summary(records, [])
    if summary["spectral"]["wall_s"]["median"] != 3.5:
        fail("spectral median")
    if summary["ipi"]["wall_s"]["median"] != 35.0:
        fail("ipi median")
    if summary["wall_ratio_ipi_over_spectral"] != 10.0:
        fail("ratio")
    if summary["mann_whitney_u"] != 0:
        fail(f"U {summary['mann_whitney_u']}")
    if summary["mann_whitney_method"] != "exact":
        fail("method")
    if abs(summary["mann_whitney_two_sided_p"] - (2 / 924)) > 1e-15:
        fail(f"p {summary['mann_whitney_two_sided_p']}")
    if summary["ipi"]["meets"] != 0 or summary["ipi"]["misses"] != 6:
        fail("verdicts")
    if summary["ratio_is_lower_bound"] is not True:
        fail("lower bound")
    text = az.rungs_csv(summary)
    if "\r" in text or not text.endswith("\n"):
        fail("csv newlines")
    reader = csv.reader(io.StringIO(text, newline=""))
    header_row = next(reader)
    if "steps_used" not in header_row:
        fail("csv header")
    if "server_peak_rss_anon_kib" not in header_row:
        fail("csv header")
    report = az.render_report(summary)
    if "Headline, n=6 per arm." not in report.splitlines():
        fail("empty marker headline")
    if "\r" in report:
        fail("report cr")
    for lineno, line in enumerate(report.splitlines(), 1):
        if len(line) > 72:
            fail(f"report {lineno} {len(line)}")


def test_two_converged_rungs_and_open_ladder():
    if shared.bar() != 1e-4:
        fail("shared bar")
    got = float(shared.reference("150")["log_kappa"])
    if got != bench.REF_LN_KAPPA:
        fail("shared reference")
    if hasattr(shared, "REF_LN_KAPPA_150"):
        fail("hardcoded 150 reference")
    shared_src = (SRC / "bench_presub11.py").read_text(
        encoding="utf-8"
    )
    if "from constants import LN_KAPPA_BAR" not in shared_src:
        fail("constants import")
    if "LN_KAPPA_BAR = 1e-4" in shared_src:
        fail("hardcoded bar")
    if bench.on_own_bar(bench.LN_KAPPA_BAR, 0.0, None) is not None:
        fail("exact bar")
    if bench.on_own_bar(9.999e-5, 0.0, None) != "p2":
        fail("inside bar")
    if shared.on_own_bar(shared.bar(), 0.0, None) is not None:
        fail("shared exact bar")
    if bench.on_own_bar(1e-4, 1.0, 0.0) is not None:
        fail("quartic exact bar")
    if bench.on_own_bar(9.999e-5, 1.0, 0.0) != "p4":
        fail("quartic inside bar")
    if shared.on_own_bar(1e-4, 1.0, 0.0) is not None:
        fail("shared quartic exact bar")
    if shared.on_own_bar(9.999e-5, 1.0, 0.0) != "p4":
        fail("shared quartic inside bar")
    previous = math.nextafter(1e-4, 0.0)
    for fn, tag in (
        (bench.on_own_bar, ""),
        (shared.on_own_bar, "shared "),
    ):
        if fn(previous, 0.0, None) != "p2":
            fail(f"{tag}predecessor p2")
        if fn(previous, 1.0, 0.0) != "p4":
            fail(f"{tag}predecessor p4")
        if fn(0.0, 1.0, 1e-4) is not None:
            fail(f"{tag}quartic sign")
        if fn(0.0, 1.0, -1e-4) is not None:
            fail(f"{tag}quartic sign")
        if fn(0.0, 0.0, 0.0) != "p2":
            fail(f"{tag}origin p2")
    ref = bench.REF_LN_KAPPA
    bar = bench.LN_KAPPA_BAR
    outside = math.nextafter(ref + bar, math.inf)

    def require_judge(fn, tag):
        if fn(ref + bar)["meets_bar"] is not True:
            fail(f"{tag}reference edge")
        if fn(outside)["meets_bar"] is not False:
            fail(f"{tag}reference outside")
        if fn(ref - 1.0)["meets_bar"] is not False:
            fail(f"{tag}reference low")

    require_judge(bench.judge, "")
    require_judge(lambda value: shared.judge(value, "150"), "shared ")
    closed_rows = [
        {
            "optimization_converged": True,
            "full_beads": 64,
            "ln_kappa": ref,
        },
        {
            "optimization_converged": True,
            "full_beads": 128,
            "ln_kappa": ref,
        },
    ]
    _quadratic, _quartic, model, reached = shared.fit_status(
        closed_rows
    )
    if model != "p2" or reached != 64:
        fail(f"two rungs {model} {reached}")
    closed = shared.ladder_result(
        closed_rows, "150", "own_bar", 2
    )
    if not closed["ladder_meets_own_bar"] or not closed["meets_bar"]:
        fail("closed ladder")
    open_rows = [
        {
            "optimization_converged": True,
            "full_beads": 64,
            "ln_kappa": ref + 0.5,
        },
        {
            "optimization_converged": True,
            "full_beads": 128,
            "ln_kappa": ref + 0.125,
        },
    ]
    opened = bench.finish_ipi(open_rows, 2, "factor_cap")
    if opened["ladder_meets_own_bar"]:
        fail("open own bar")
    gap = abs(opened["converged_ln_kappa"] - ref)
    if gap > 1e-8:
        fail(f"extrapolation {opened['converged_ln_kappa']}")
    if opened["meets_bar"]:
        fail("open meet")
    try:
        shared.ladder_result(open_rows, "150", "factor_cap", 2)
    except ValueError as exc:
        if "missing ladder model" not in str(exc):
            fail("missing ladder model")
    else:
        fail("open ladder cleared")
    source = (SRC / "analyze_presub11_f.py").read_text(encoding="utf-8")
    if "scipy" in source:
        fail("scipy import")


def test_missing_ladder_model_does_not_update_result():
    ref = bench.REF_LN_KAPPA
    rows = [
        {
            "optimization_converged": True,
            "full_beads": 64,
            "ln_kappa": ref + 0.5,
        },
        {
            "optimization_converged": True,
            "full_beads": 128,
            "ln_kappa": ref + 0.125,
        },
    ]
    updated = []
    real = shared.judge

    def spy(reported, temperature):
        updated.append(True)
        return real(reported, temperature)

    shared.judge = spy
    try:
        try:
            shared.ladder_result(rows, "150", "factor_cap", 2)
        except ValueError as exc:
            if str(exc) != "missing ladder model":
                fail("missing ladder model")
        else:
            fail("missing ladder model")
        if updated:
            fail("result updated")
    finally:
        shared.judge = real


def test_absent_ladder_flag_is_unclassified():
    header = {
        "record_type": "campaign_header",
        "campaign": "presub11-bench-f-nichols",
        "arm_label": "nichols, converged",
    }
    spectral = {
        "record_type": "sample",
        "run_order_index": 1,
        "cycle": 1,
        "arm": "spectral",
        "temperature_K": 150,
        "wall_s": 1.0,
        "converged_ln_kappa": bench.REF_LN_KAPPA,
        "ln_kappa_error": 0.0,
        "meets_bar": True,
        "bar_verdict": "meets",
        "optimization_converged": True,
    }
    ipi = {
        "record_type": "sample",
        "run_order_index": 2,
        "cycle": 1,
        "arm": "ipi",
        "temperature_K": 150,
        "wall_s": 36000.0,
        "converged_ln_kappa": 11.450373624996415,
        "ln_kappa_error": 0.00014743772424807844,
        "meets_bar": False,
        "bar_verdict": "misses",
        "ladder_stop_reason": "wall_budget",
        "optimization_converged": False,
    }
    if "ladder_meets_own_bar" in ipi:
        fail("flag present")
    summary = az.build_summary([header, spectral, ipi], [])
    if summary["ipi_interval_check"]["status"] != "unclassified":
        fail("unclassified")


def test_synthetic_open_ladder_keeps_stored_verdict():
    header = {
        "record_type": "campaign_header",
        "campaign": "presub11-bench-f-nichols",
        "arm_label": "nichols, converged",
    }
    stored = {
        "record_type": "sample",
        "run_order_index": 1,
        "cycle": 1,
        "arm": "ipi",
        "temperature_K": 150,
        "wall_s": 1.0,
        "converged_ln_kappa": bench.REF_LN_KAPPA,
        "ln_kappa_error": 0.0,
        "meets_bar": True,
        "bar_verdict": "meets",
        "ladder_meets_own_bar": False,
        "ladder_stop_reason": "wall_budget",
        "optimization_converged": False,
        "ladder": [
            {
                "optimization_converged": False,
                "ln_kappa": None,
                "wall_s": 1.0,
            }
        ],
    }
    try:
        az.build_summary([header, stored], [])
    except ValueError as exc:
        text = str(exc)
    else:
        fail("open ladder overwritten")
    if "mismatch" not in text or "recompute disagrees" not in text:
        fail("mismatch")
    if (
        stored["bar_verdict"] != "meets"
        or stored["meets_bar"] is not True
    ):
        fail("stored verdict replaced")
    kept = dict(stored)
    kept["meets_bar"] = False
    kept["bar_verdict"] = "misses"
    summary = az.build_summary([header, kept], [])
    if summary["per_run"][0]["bar_verdict"] != "misses":
        fail("stored miss replaced")
    if summary["per_run"][0]["meets_bar"] is not False:
        fail("stored miss replaced")
    if summary["ipi"]["meets"] != 0:
        fail("stored miss count")
    if summary["ipi_interval_check"]["status"] != "unclassified":
        fail("open interval")
    agreed = dict(stored)
    agreed["ladder_meets_own_bar"] = True
    summary = az.build_summary([header, agreed], [])
    if summary["per_run"][0]["bar_verdict"] != "meets":
        fail("stored meet replaced")
    if summary["per_run"][0]["meets_bar"] is not True:
        fail("stored meet replaced")
    if summary["ipi"]["meets"] != 1:
        fail("stored meet count")
    if agreed["bar_verdict"] != "meets":
        fail("stored verdict replaced")
    crossed = dict(stored)
    crossed["ladder_meets_own_bar"] = True
    crossed["meets_bar"] = True
    crossed["bar_verdict"] = "misses"
    try:
        az.build_summary([header, crossed], [])
    except ValueError as exc:
        if "stored meets_bar and bar_verdict disagree" not in str(exc):
            fail("disagree")
    else:
        fail("disagree")
    numeric = dict(stored)
    numeric["ladder_meets_own_bar"] = True
    numeric["meets_bar"] = 1
    numeric["bar_verdict"] = "meets"
    try:
        az.build_summary([header, numeric], [])
    except ValueError as exc:
        text = str(exc)
    else:
        fail("verdict mismatch run 1")
    if "verdict mismatch run 1" not in text or text.count("disagree"):
        fail("verdict mismatch run 1")
    omitted = dict(stored)
    omitted.pop("ladder_meets_own_bar")
    omitted["meets_bar"] = True
    omitted["bar_verdict"] = "meets"
    try:
        az.build_summary([header, omitted], [])
    except ValueError as exc:
        if "recompute disagrees" not in str(exc):
            fail("recompute disagrees")
    else:
        fail("recompute disagrees")


def test_compare_arms_censor_edges():
    def row(**extra):
        item = {
            "arm": "ipi",
            "run_order_index": 1,
            "wall_s": 1.0,
            "meets_bar": True,
            "bar_verdict": "meets",
            "ladder_meets_own_bar": True,
            "ladder_stop_reason": None,
            "outer_killed_for_budget": False,
            "converged_ln_kappa": bench.REF_LN_KAPPA,
        }
        item.update(extra)
        return item

    def check(item, censored, lower, label):
        got = az.compare_arms([], [item])
        if (
            got["censored_ipi_runs"] != censored
            or got["ratio_is_lower_bound"] is not lower
        ):
            fail(label)

    check(
        row(ladder_stop_reason="oom"),
        1,
        True,
        "oom censored",
    )
    check(
        row(outer_killed_for_budget=True),
        1,
        True,
        "killed censored",
    )
    check(
        row(meets_bar=False, bar_verdict="misses"),
        0,
        True,
        "miss lower",
    )
    check(row(), 0, False, "meet lower")
    check(
        row(ladder_stop_reason="wall_budget"),
        1,
        True,
        "wall budget censored",
    )


def test_calendar_span_cut():
    header = {
        "record_type": "campaign_header",
        "campaign": "presub11-bench-f-nichols",
        "arm_label": "nichols, converged",
    }
    wall = 10.0
    start = datetime.datetime(
        2026, 11, 27, tzinfo=datetime.timezone.utc
    )

    def row(index, span, pre_fix):
        end = start + datetime.timedelta(seconds=span)
        item = {
            "record_type": "sample",
            "run_order_index": index,
            "cycle": 1,
            "arm": "ipi",
            "temperature_K": 150,
            "wall_s": wall,
            "meets_bar": False,
            "bar_verdict": "misses",
            "ladder_meets_own_bar": False,
            "started_at": start.isoformat(),
            "ended_at": end.isoformat(),
            "ladder": [{"wall_s": wall}],
        }
        if pre_fix:
            item["row_label"] = "pre-fix"
        return item

    rows = [
        row(2, wall + 3600.0, True),
        row(3, wall + 3600.0 + 1.0, True),
        row(4, wall + 3600.0 + 1.0, False),
    ]
    summary = az.build_summary([header, *rows], [])
    sentence = summary.get("calendar_span_sentence") or ""
    if "row 3" not in sentence:
        fail("calendar cut")
    if "row 2" in sentence or "row 4" in sentence:
        fail("calendar cut")


def test_bead_interval_endpoints():
    checks = (
        (11.450226, "inside"),
        (11.4502262, "inside"),
        (11.450225999999999, "outside below"),
        (11.450226200000001, "outside above"),
    )
    for value, status in checks:
        got = az.interval_check(value)["status"]
        if got != status:
            fail(f"interval {status}")


def test_wall_group_of_five_is_not_summarized():
    rows = [
        {
            "arm": "ipi",
            "run_order_index": index,
            "wall_s": float(index),
            "meets_bar": False,
            "bar_verdict": "misses",
            "ladder_meets_own_bar": False,
        }
        for index in range(1, 6)
    ]
    got = az.arm_rows(rows)
    if got["n"] != 5 or got["wall_s"] is not None:
        fail("wall n")


def median_of(values):
    order = sorted(float(value) for value in values)
    count = len(order)
    if count % 2 == 1:
        return order[count // 2]
    left = order[count // 2 - 1]
    right = order[count // 2]
    return (left + right) / 2.0


def separated_p(left, right):
    if max(left) < min(right) or max(right) < min(left):
        total = math.comb(len(left) + len(right), len(left))
        return 2.0 / total
    fail("walls overlap")


def check_printed_blocks(samples, summary, report):
    marked = set(summary["predates_fix"])
    post = [
        row
        for row in samples
        if row["run_order_index"] not in marked
        and row.get("row_label") != "pre-fix"
    ]

    def walls(rows, arm):
        return [row["wall_s"] for row in rows if row["arm"] == arm]

    def verdicts(rows, arm):
        chosen = [row for row in rows if row["arm"] == arm]
        meets = sum(row["bar_verdict"] == "meets" for row in chosen)
        return meets, len(chosen) - meets

    spec = walls(post, "spectral")
    ipi = walls(post, "ipi")
    if len(spec) != 3 or len(ipi) != 3:
        fail("headline n")
    spec_med = median_of(spec)
    ipi_med = median_of(ipi)
    ratio = ipi_med / spec_med
    p_val = separated_p(spec, ipi)
    expected = [
        f"Headline, post-fix only, n={len(spec)} per arm.",
        f"Spectral median wall {json.dumps(spec_med)}.",
        f"i-PI censored median wall {json.dumps(ipi_med)}.",
        f"Ratio {json.dumps(ratio)} is a",
        "lower bound (i-PI censored at the wall budget).",
        f"Exact two-sided p {json.dumps(p_val)}.",
    ]
    for line in expected:
        if line not in report:
            fail("headline text")
    if "no lower bound" in report:
        fail("no lower bound")
    spec6 = walls(samples, "spectral")
    ipi6 = walls(samples, "ipi")
    if len(spec6) != 6 or len(ipi6) != 6:
        fail("pooled n")
    meets, misses = verdicts(samples, "spectral")
    ipi_meets, ipi_misses = verdicts(samples, "ipi")
    if f"meets {meets} misses {misses}." not in report:
        fail("spectral meets")
    if f"meets {ipi_meets} misses {ipi_misses}." not in report:
        fail("ipi meets")
    pooled_ratio = median_of(ipi6) / median_of(spec6)
    pooled_p = separated_p(spec6, ipi6)
    if json.dumps(median_of(spec6)) not in report:
        fail("sensitivity median")
    if json.dumps(pooled_ratio) not in report:
        fail("sensitivity ratio")
    if f"two-sided p {json.dumps(pooled_p)}" not in report:
        fail("sensitivity p")
    sens_n = f"Sensitivity, pooled n={len(spec6)} per arm."
    if sens_n not in report:
        fail("sensitivity n")
    run8 = next(
        row for row in samples if row["run_order_index"] == 8
    )
    if run8["temperature_K"] != 150:
        fail("temperature")
    if any(row["temperature_K"] != 150 for row in samples):
        fail("temperature")
    if f"Temperature {run8['temperature_K']} K." not in report:
        fail("temperature")
    if summary["temperature_K"] != run8["temperature_K"]:
        fail("temperature")


def test_committed_headline_excludes_pre_fix_rows():
    path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "records"
        / "presub11-bench-f-nichols-samples.jsonl"
    )
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    samples = [
        row for row in records if row.get("record_type") == "sample"
    ]
    payload = json.dumps(
        [
            (
                row["run_order_index"],
                row["wall_s"],
                row["bar_verdict"],
                row["meets_bar"],
            )
            for row in samples
        ],
        separators=(",", ":"),
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()
    if digest != (
        "ac872bac166cc5d1a65c5ce5bb8d962e"
        "efcd16c2fb84f9c8e2dd56257ac0b2e7"
    ):
        fail("committed verdict or wall flipped")
    summary = az.build_summary(records, [])
    for row in samples:
        got = next(
            item
            for item in summary["per_run"]
            if item["run_order_index"] == row["run_order_index"]
        )
        if (
            got["wall_s"] != row["wall_s"]
            or got["bar_verdict"] != row["bar_verdict"]
        ):
            fail(f"flipped {row['run_order_index']}")
    labels = {}
    pinned = None
    for row in records:
        if row.get("record_type") != "CORRECTED":
            continue
        if row.get("spectral_instanton_sha") and not row.get(
            "row_label"
        ):
            continue
        if not pre_fix_row(row):
            fail("corrected record")
        pinned = row
        for index in row.get("run_order_index") or []:
            labels[index] = row["row_label"]
    if pinned is None:
        fail("corrected record")
    dated = dict(pinned)
    dated["date"] = "1999-01-01"
    if pre_fix_row(dated):
        fail("old date")
    rewritten = dict(pinned)
    rewritten["note"] = (
        "Runs 1-6 are the headline and were measured after the fix."
    )
    if pre_fix_row(rewritten):
        fail("rewritten note")
    for row in samples:
        got = next(
            item
            for item in summary["per_run"]
            if item["run_order_index"] == row["run_order_index"]
        )
        if labels.get(row["run_order_index"]) == "pre-fix" and (
            got.get("row_label") != "pre-fix"
        ):
            fail(f"label {row['run_order_index']}")
        if "row_label" in row:
            fail(f"rewritten sample {row['run_order_index']}")
    headline = summary.get("headline_run_order_index")
    if not headline:
        fail("headline missing")
    predates = set(summary["predates_fix"])
    if set(headline) & predates:
        fail("headline includes pre-fix rows")
    if summary["spectral"]["n"] != 3 or summary["ipi"]["n"] != 3:
        fail("headline n")
    if set(labels) != predates:
        fail("corrected indexes")
    for index in predates:
        row = next(
            item for item in samples if item["run_order_index"] == index
        )
        if "row_label" in row:
            fail(f"deposited label {index}")
    report = az.render_report(summary)
    if "significant" in report.lower():
        fail("significant")
    ratio = az.show(summary["wall_ratio_ipi_over_spectral"])
    head_p = az.show(summary["mann_whitney_two_sided_p"])
    adjacent = False
    lines = report.splitlines()
    phrase = "lower bound (i-PI censored at the wall budget)"
    for lineno, line in enumerate(lines):
        if ratio not in line:
            continue
        window = " ".join(lines[lineno : lineno + 3])
        if head_p in window and phrase in window:
            adjacent = True
    if not adjacent:
        fail("headline p is not next to the ratio")
    flat = " ".join(report.split())
    if flat.count(phrase) < 2:
        fail("ratio qualifier")
    if summary.get("judge_reference_ln_kappa") != bench.REF_LN_KAPPA:
        fail("judge reference label")
    if "reference_ln_kappa" in summary:
        fail("Reference label")
    if "Judge reference" not in report:
        fail("judge reference")
    referee = "It is not an independent referee value."
    dated = "Note 2026-11-28"
    if not same_paragraph(report, referee, dated):
        fail("referee")
    if "Reference " in report:
        fail("called Reference")
    protocol = (
        path.parent / "presub11-bench-f-nichols.md"
    ).read_text(encoding="utf-8")
    if (
        "Both are lower bounds "
        "(i-PI censored at the wall budget)."
    ) not in protocol:
        fail("protocol ratio")
    if "lower bounds, each" in protocol:
        fail("protocol duplicate bound")
    if "Judge reference" not in protocol:
        fail("protocol judge reference")
    if not same_paragraph(protocol, referee, dated):
        fail("protocol referee")
    if "2026-11-28" not in protocol or "after the runs" not in protocol:
        fail("protocol date")
    if "2026-11-27T18:03:38+00:00" not in protocol:
        fail("protocol sample start")
    if "changes no value" in protocol:
        fail("protocol value")
    note = (
        "CORRECTED 2026-11-29: "
        "The six-row median ratio is not the headline."
    )
    if note not in protocol:
        fail("protocol correction")
    if "post-fix n=3" not in protocol or "pooled n=6" not in protocol:
        fail("protocol headline")
    if "sensitivity only" not in protocol:
        fail("protocol sensitivity")
    flat_protocol = " ".join(protocol.split())
    if (
        "The headline is the post-fix n=3 median ratio, "
        "and the pooled n=6 ratio is sensitivity only."
    ) not in flat_protocol:
        fail("protocol headline")
    if (
        "- Temperature: 150 K. No thermostat. No timestep."
        not in protocol
    ):
        fail("protocol temperature")
    if hashlib.sha256(protocol.encode()).hexdigest() != (
        "81a6f3da630b5599d85ce49cd742d990"
        "7ced541a15854bf536788d8dc783b431"
    ):
        fail("protocol bytes")
    if "ratio of those medians" in protocol:
        fail("protocol six-row ratio")
    if "Reference " in protocol:
        fail("protocol Reference")
    shared_src = (SRC / "bench_presub11.py").read_text(
        encoding="utf-8"
    )
    if "150 K reference" in shared_src:
        fail("pin called reference")
    if "judge reference" not in shared_src:
        fail("judge reference pin")
    if "not an independent referee value" not in shared_src:
        fail("pin referee")
    bench_b = (
        path.parent / "presub11-bench-b-r2.md"
    ).read_text(encoding="utf-8")
    lease = (
        "## Reference interpretation\n"
        "\n"
        "The 150 K protocol reference `11.450226187272166` "
        "is spectral-instanton's own\n"
        "value. Therefore, a 150 K i-PI miss against it "
        "is a code-vs-code disagreement.\n"
        "It is not an independent validation result.\n"
    )
    corrected = (
        "CORRECTED 2026-11-29: the paragraph above stays "
        "as first written. The figure 11.450226187272166 "
        "is a judge reference: it is spectral-instanton's "
        "own value, not an independent referee value, so "
        "a 150 K i-PI miss against it is a code-vs-code "
        "disagreement, not an independent validation result."
    )
    if lease not in bench_b:
        fail("bench-b lease paragraph")
    if corrected not in bench_b:
        fail("bench-b correction")
    if "judge reference" not in bench_b:
        fail("bench-b judge reference")
    if "not an independent referee value" not in bench_b:
        fail("bench-b referee")
    if hashlib.sha256(bench_b.encode()).hexdigest() != (
        "3f54e0a93ea192ac4caa67889556b1b8"
        "028fa84bd83c2a58236d3742a666f28a"
    ):
        fail("bench-b bytes")
    source = (SRC / "analyze_presub11_f.py").read_text(
        encoding="utf-8"
    )
    body = source.split("def build_summary", 1)[1]
    body = body.split("\ndef ", 1)[0]
    if "headline_samples(" not in body:
        fail("headline filter is not in the analyzer")
    post = az.headline_samples(samples, summary["predates_fix"])
    if any(row["run_order_index"] in predates for row in post):
        fail("headline filter keeps pre-fix rows")
    rebuilt = az.compare_arms(
        [row for row in post if row["arm"] == "spectral"],
        [row for row in post if row["arm"] == "ipi"],
    )
    pooled = az.compare_arms(
        [row for row in samples if row["arm"] == "spectral"],
        [row for row in samples if row["arm"] == "ipi"],
    )
    if (
        summary["wall_ratio_ipi_over_spectral"]
        != rebuilt["wall_ratio_ipi_over_spectral"]
        or summary["mann_whitney_two_sided_p"]
        != rebuilt["mann_whitney_two_sided_p"]
        or summary["spectral"]["wall_s"]["median"]
        != rebuilt["spectral"]["wall_s"]["median"]
    ):
        fail("headline filter is not in the analyzer")
    if (
        summary["wall_ratio_ipi_over_spectral"]
        == pooled["wall_ratio_ipi_over_spectral"]
    ):
        fail("headline keeps every sample")
    sens = summary.get("sensitivity")
    if sens is None:
        fail("sensitivity missing")
    if "Sensitivity" not in report or "predate" not in report:
        fail("sensitivity label")
    sens_p = az.show(sens["mann_whitney_two_sided_p"])
    if sens_p not in report:
        fail("sensitivity p")
    spans = []
    for row in samples:
        if row.get("arm") != "ipi" or "ladder" not in row:
            continue
        total = sum(rung["wall_s"] for rung in row["ladder"])
        gap = row["wall_s"] - total
        if not (1.0 < gap < 4000.0):
            fail(f"rung sum {row['run_order_index']}")
        if labels.get(row["run_order_index"]) != "pre-fix":
            continue
        start = datetime.datetime.fromisoformat(row["started_at"])
        end = datetime.datetime.fromisoformat(row["ended_at"])
        span = (end - start).total_seconds()
        if span <= row["wall_s"] + 3600.0:
            continue
        spans.append(span)
        if az.show(span) not in report:
            fail(f"span {row['run_order_index']}")
    if len(spans) != 3:
        fail("calendar rows")
    if report.count("perf_counter") < 2:
        fail("perf_counter")
    if "about 36005" not in report:
        fail("about wall")
    named_gaps = []
    global_gaps = []
    for row in samples:
        if row.get("arm") != "ipi":
            continue
        total = sum(rung["wall_s"] for rung in row["ladder"])
        gap = row["wall_s"] - total
        global_gaps.append(gap)
        if row["run_order_index"] in (2, 3, 6):
            named_gaps.append(gap)
    named = (
        f"{az.show(min(named_gaps))}-{az.show(max(named_gaps))}"
    )
    overall = (
        f"{az.show(min(global_gaps))}-"
        f"{az.show(max(global_gaps))}"
    )
    if named != "2151.650938012004-2314.527617083004":
        fail("named endpoints")
    # Both copies come from calendar_sentence: the sensitivity
    # block and the run 2 label.
    if report.count(named) != 2:
        fail("rung gap")
    if overall in report or overall == named:
        fail("global rung gap")
    if "unclassified because the ladder is open" not in report:
        fail("open ladder interval")
    if "outside above" in report:
        fail("outside above")
    if "11.450373624996415" in report.split("Per run")[0]:
        fail("open ladder median")
    if "order.size == 6" in (
        SRC / "analyze_presub11_f.py"
    ).read_text(encoding="utf-8"):
        fail("dead median branch")
    check_printed_blocks(samples, summary, report)
    committed = json.loads(
        (
            path.parent / "presub11-bench-f-nichols-summary.json"
        ).read_text(encoding="utf-8")
    )
    if log_manifest_digest(committed["log_sha256"]) != LOG_MANIFEST:
        fail("log manifest")
    built = az.build_summary(records, committed.get("log_sha256"))
    if built != committed:
        fail("FULL_MATCH")


def test_every_log_prefix_is_scored_or_listed():
    path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "records"
        / "presub11-bench-f-nichols-samples.jsonl"
    )
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    samples = [
        row for row in records if row.get("record_type") == "sample"
    ]
    header = next(
        row
        for row in records
        if row.get("record_type") == "campaign_header"
    )
    if header.get("campaign") != "presub11-bench-f-nichols":
        fail("campaign")
    summary = json.loads(
        (
            path.parent / "presub11-bench-f-nichols-summary.json"
        ).read_text(encoding="utf-8")
    )
    report = (
        path.parent / "presub11-bench-f-nichols-report.md"
    ).read_text(encoding="utf-8")
    protocol = (
        path.parent / "presub11-bench-f-nichols.md"
    ).read_text(encoding="utf-8")
    scored = {
        f"run-{row['run_order_index']:03d}"
        for row in samples
        if row.get("arm") == "ipi"
    }
    listed = []
    for item in summary.get("unscored_logs") or []:
        prefix = item.get("prefix")
        if not prefix or item.get("scored") is not False:
            fail("unscored entry")
        if prefix in scored:
            fail(f"scored listed {prefix}")
        listed.append(prefix)
    seen = []
    stopped_hashes = {}
    scored_hashes = {prefix: {} for prefix in scored}
    for row in summary["log_sha256"]:
        parts = row["name"].split("/")
        prefix = parts[0]
        if prefix not in seen:
            seen.append(prefix)
        if (
            len(parts) == 3
            and parts[2] == "ipi.out"
            and prefix == "run-007-stopped"
        ):
            stopped_hashes[parts[1]] = row["sha256"]
        if (
            len(parts) == 3
            and parts[2] == "ipi.out"
            and prefix in scored_hashes
        ):
            scored_hashes[prefix][parts[1]] = row["sha256"]
    if not stopped_hashes:
        fail("stopped hashes")
    for prefix, hashes in scored_hashes.items():
        shared = [
            bead
            for bead, digest in stopped_hashes.items()
            if hashes.get(bead) == digest
        ]
        if shared:
            fail(f"stopped matches {prefix}")
    for prefix in seen:
        if prefix not in scored and prefix not in listed:
            fail(f"unlisted log {prefix}")
    if "run-007-stopped" not in listed:
        fail("stopped unlisted")
    note = next(
        item["note"]
        for item in summary["unscored_logs"]
        if item["prefix"] == "run-007-stopped"
    )
    for phrase in (
        "run-007-stopped",
        "not scored",
        "2026-11-26T11:55:45+00:00",
        "not retried",
        "later retry",
        "n=3 median",
    ):
        if phrase not in note or phrase not in report:
            fail(f"note phrase {phrase}")
        if phrase not in protocol:
            fail(f"protocol {phrase}")
    if log_manifest_digest(summary["log_sha256"]) != LOG_MANIFEST:
        fail("log manifest")
    built = az.build_summary(records, summary.get("log_sha256"))
    if built["spectral"]["wall_s"]["median"] != (
        summary["spectral"]["wall_s"]["median"]
    ):
        fail("n=3 median changed")
    if "Spectral median wall 87.08725511599914." not in report:
        fail("printed median")
    if built["unscored_logs"] != summary["unscored_logs"]:
        fail("unscored note")


def test_deposited_outputs_match_analyzer():
    root = (
        Path(__file__).resolve().parents[1] / "data" / "records"
    )
    names = {
        "summary": "presub11-bench-f-nichols-summary.json",
        "report": "presub11-bench-f-nichols-report.md",
        "runs": "presub11-bench-f-nichols-runs.csv",
        "rungs": "presub11-bench-f-nichols-rungs.csv",
        "jsonl": "presub11-bench-f-nichols-samples.jsonl",
    }
    paths = {}
    for key, name in names.items():
        path = root / name
        if not path.is_file():
            fail(f"missing {name}")
        paths[key] = path
    records = [
        json.loads(line)
        for line in paths["jsonl"].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    committed = json.loads(
        paths["summary"].read_text(encoding="utf-8")
    )
    logs = committed["log_sha256"]
    if log_manifest_digest(logs) != LOG_MANIFEST:
        fail("log manifest")
    replaced = []
    for index, row in enumerate(logs):
        item = dict(row)
        item["sha256"] = f"{index:064x}"
        replaced.append(item)
    if log_manifest_digest(replaced) == LOG_MANIFEST:
        fail("replaced digests")
    drivers = [
        index
        for index, row in enumerate(logs)
        if str(row.get("name", "")).endswith("driver.out")
    ]
    if len(drivers) < 2:
        fail("driver rows")
    dropped = [
        row for index, row in enumerate(logs) if index != drivers[0]
    ]
    if log_manifest_digest(dropped) == LOG_MANIFEST:
        fail("dropped driver row")
    swapped = [dict(row) for row in logs]
    first, second = drivers[0], drivers[1]
    swapped[first], swapped[second] = swapped[second], swapped[first]
    if log_manifest_digest(swapped) == LOG_MANIFEST:
        fail("swapped driver rows")
    deleted = [dict(row) for row in logs]
    deleted[drivers[0]].pop("sha256")
    if log_manifest_digest(deleted) == LOG_MANIFEST:
        fail("deleted sha256")
    built = az.build_summary(records, logs)
    generated = {
        "summary": json.dumps(built, indent=2) + "\n",
        "report": az.render_report(built),
        "runs": az.runs_csv(built),
        "rungs": az.rungs_csv(built),
    }
    for key, text in generated.items():
        deposited = paths[key].read_text(encoding="utf-8")
        if deposited != text:
            fail(f"deposited {paths[key].name}")
    # Replacing the deposited headline ratio
    # 413.43205978094295 with 900.0 fails the report byte compare.
    edited = generated["report"].replace(
        "413.43205978094295", "900.0", 1
    )
    if (
        edited == generated["report"]
        or "900.0" not in edited
        or edited == paths["report"].read_text(encoding="utf-8")
    ):
        fail("900.0 edit")


def test_deposited_sample_prefix():
    path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "records"
        / "presub11-bench-f-nichols-samples.jsonl"
    )
    text = path.read_bytes()
    lines = text.splitlines(keepends=True)
    if len(lines) < 14:
        fail("deposited prefix short")
    prefix = b"".join(lines[:14])
    digest = hashlib.sha256(prefix).hexdigest()
    if digest != (
        "9227e0ec701422c7f669eeb001db9870"
        "8505ed336f8a2aa06a99eeca8b930860"
    ):
        fail("deposited prefix")
    if not text.startswith(prefix):
        fail("deposited prefix")
    if len(lines) == 14:
        fail("corrected line missing")
    extra = json.loads(lines[-1])
    if extra.get("record_type") != "CORRECTED":
        fail("campaign pin")
    if extra.get("date") != "2026-11-28":
        fail("campaign pin")
    if extra.get("spectral_instanton_sha") != (
        "c76afc5ee7a8a8cf2a0c201eb88505ddea227099"
    ):
        fail("campaign pin")
    note = extra.get("note") or ""
    if note != (
        "This sha is the campaign-start pin outside this history. "
        "Runs 7-12 have no per-sample revision."
    ):
        fail("campaign pin")


def test_resume_notes_a_different_tree_sha():
    header = "c76afc5ee7a8a8cf2a0c201eb88505ddea227099"
    if (
        bench.note_tree_change(header, header, "2026-11-28")
        is not None
    ):
        fail("same tree")
    tree = "0123456789abcdef0123456789abcdef01234567"
    change = bench.note_tree_change(header, tree, "2026-11-28")
    if (
        change is None
        or change.get("spectral_instanton_sha") != tree
        or change.get("date") != "2026-11-28"
        or change.get("record_type") != "CORRECTED"
    ):
        fail("tree change")
    folder = Path(tempfile.mkdtemp())
    path = folder / "samples.jsonl"
    try:
        prior = [
            {
                "record_type": "campaign_header",
                "spectral_instanton_sha": header,
            },
            {"record_type": "sample", "run_order_index": 1},
        ]
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in prior),
            encoding="utf-8",
        )
        bench.append_jsonl(path, change)
        bench.append_jsonl(
            path, {"record_type": "sample", "run_order_index": 2}
        )
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    finally:
        for child in folder.iterdir():
            child.unlink()
        folder.rmdir()
    if [row["record_type"] for row in rows] != [
        "campaign_header",
        "sample",
        "CORRECTED",
        "sample",
    ]:
        fail("tree order")
    if rows[2]["date"] != "2026-11-28":
        fail("tree order")
    if rows[2]["spectral_instanton_sha"] != tree:
        fail("tree order")


def test_live_input_when_ipi_is_set():
    root = os.environ.get("IPI")
    if not root:
        return
    ipi = bench.load_ipi(Path(root))
    before = bench.bench_b_xml(ipi, 32, "protocol", True)
    after = bench.raise_steps(before)
    if "<opt> nichols" not in after:
        fail("nichols missing")
    if "<total_steps> 200 </total_steps>" not in after:
        fail("steps missing")
    if "> 150.0 <" not in after and "> 150 <" not in after:
        fail("temperature changed")
    got = float(bench.reference_150()["log_kappa"])
    if got != bench.REF_LN_KAPPA:
        fail(f"reference {got}")


def main():
    test_protocol_constants()
    test_schedule_is_abba()
    test_only_total_steps_changes()
    test_steps_count_is_not_the_last_index()
    test_bench_b_records_are_zero_of_48()
    test_decode_signal()
    test_dmesg_oom_record_is_ints()
    test_overlong_oom_digits_are_skipped()
    test_undecodable_dmesg_stays_decoded()
    test_csv_and_exact_mwu()
    test_two_converged_rungs_and_open_ladder()
    test_missing_ladder_model_does_not_update_result()
    test_absent_ladder_flag_is_unclassified()
    test_synthetic_open_ladder_keeps_stored_verdict()
    test_compare_arms_censor_edges()
    test_calendar_span_cut()
    test_bead_interval_endpoints()
    test_wall_group_of_five_is_not_summarized()
    test_committed_headline_excludes_pre_fix_rows()
    test_every_log_prefix_is_scored_or_listed()
    test_deposited_sample_prefix()
    test_resume_notes_a_different_tree_sha()
    test_deposited_outputs_match_analyzer()
    test_live_input_when_ipi_is_set()
    print("ok")


if __name__ == "__main__":
    main()
