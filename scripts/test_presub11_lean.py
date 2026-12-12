"""Tests for presub11-bench-d-ipi-lean fixes."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "scripts" / "si" / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _fake_rung(factor, half_beads, ln_kappa, converged=True, forces=100):
    return {
        "factor": factor,
        "half_beads": half_beads,
        "full_beads": 2 * half_beads,
        "forces": forces,
        "wall_s": 0.1,
        "ln_kappa": ln_kappa,
        "optimization_converged": converged,
        "refusal": False,
        "refusal_reason": None,
        "server": {"exit_status": 0, "terminating_signal": None},
        "driver": {"exit_status": 0, "terminating_signal": None},
        "cgroup_events_delta": {},
        "dmesg_oom_lines": [],
        "dmesg_readable": False,
        "journal_note": "test",
    }


class TestPresub11Lean(unittest.TestCase):
    def test_shared_bar_and_two_converged_rungs_stop(self):
        import analyze_presub11_lean as az
        import bench_presub11 as bp
        import bench_presub11_lean as lean

        self.assertEqual(bp.bar(), 1e-4)
        self.assertEqual(lean.LN_KAPPA_BAR, 1e-4)
        self.assertEqual(az.LN_KAPPA_BAR, 1e-4)
        target = float(lean.reference_150()["log_kappa"])
        self.assertAlmostEqual(target, 11.450226187272166, places=15)

        rungs = [
            (_fake_rung(16, 32, target + 3.6e-4), Path("r1")),
            (_fake_rung(32, 64, target + 0.9e-4), Path("r2")),
        ]
        calls = iter(rungs)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with mock.patch.object(
                lean, "run_rung", side_effect=lambda *a, **kw: next(calls)
            ):
                res = lean.once_ipi(
                    tmp_path, tmp_path / "scratch", 1, 0, max_factor=2048
                )
        self.assertEqual(len(res["ladder"]), 2)
        self.assertEqual(res["ladder_stop_reason"], "own_bar")
        self.assertTrue(res["ladder_meets_own_bar"])
        self.assertEqual(res["ladder_model"], "p2")
        self.assertEqual(res["ladder_reached_full_beads"], 128)
        self.assertTrue(res["meets_bar"])
        self.assertAlmostEqual(res["converged_ln_kappa"], target, places=12)

    def test_snakefile_and_asv_register_lean_arm(self):
        import inspect
        import re

        snake_text = (ROOT / "Snakefile").read_text(encoding="utf-8")
        match = re.search(
            r"(?ms)^rule\s+(\w*lean\w*):\n(.*?)(?=^rule\s|\Z)",
            snake_text,
        )
        self.assertIsNotNone(match, "Snakefile missing bench-d lean rule")
        body = match.group(2)
        for needle in (
            "bench_presub11_lean.py",
            "--ipi-root",
            "--scratch",
            "--samples-output",
            "--summary-output",
            "--core",
            "--cycles",
        ):
            self.assertIn(needle, body)

        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        import benchmarks.rate as rate_mod

        cls = getattr(rate_mod, "Presub11BenchDIpiLean", None)
        self.assertIsNotNone(cls, "benchmarks/rate.py missing lean class")
        self.assertEqual(cls.repeat, 6)
        self.assertEqual(cls.rounds, 1)
        self.assertEqual(cls.number, 1)
        self.assertEqual(cls.min_run_count, 6)
        self.assertEqual(cls.processes, 1)
        self.assertEqual(cls.warmup_time, 0)
        time_methods = [
            name for name in dir(cls) if name.startswith("time_")
        ]
        self.assertIn("time_spectral", time_methods)
        self.assertIn("time_ipi_lean", time_methods)
        self.assertIn("bench_presub11_lean.py", inspect.getsource(cls))

    def test_analyzer_is_stdlib_only_and_reproduces_p(self):
        import json
        import analyze_presub11_lean as az

        samples_path = (
            ROOT / "data" / "records" / "presub11-bench-d-ipi-lean-samples.jsonl"
        )
        records = [
            json.loads(line)
            for line in samples_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        blocked = {
            "scipy": None,
            "scipy.stats": None,
            "numpy": None,
            "stats": None,
        }
        with mock.patch.dict(sys.modules, blocked):
            summary = az.build_summary(records)

        self.assertEqual(summary["mann_whitney_u"], 0.0)
        self.assertAlmostEqual(
            summary["mann_whitney_two_sided_p"],
            2.0 / 924.0,
            places=15,
        )
        self.assertAlmostEqual(
            summary["mann_whitney_two_sided_p"], 0.0022, places=4
        )
        self.assertAlmostEqual(
            summary["wall_ratio_ipi_lean_over_spectral"],
            86.28935812589567,
            places=12,
        )

        u_tie, p_tie = az.exact_mann_whitney_u(
            [1.0, 2.0, 3.0], [3.0, 4.0, 5.0]
        )
        self.assertEqual(u_tie, 0.5)
        self.assertGreater(p_tie, 0.0)
        self.assertLessEqual(p_tie, 1.0)
        u_eq, p_eq = az.exact_mann_whitney_u(
            [1.0, 3.0, 5.0, 7.0, 9.0, 11.0],
            [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        )
        self.assertEqual(u_eq, 15.0)
        self.assertAlmostEqual(p_eq, 2.0 * 323.0 / 924.0, places=15)

    def test_bench_d_doc_lists_exact_differences_from_bench_b(self):
        import re

        doc_path = (
            ROOT / "data" / "records" / "presub11-bench-d-ipi-lean.md"
        )
        text = doc_path.read_text(encoding="utf-8")
        self.assertNotIn(
            "All physical and algorithmic settings remain identical to bench-b",
            text,
        )
        match = re.search(
            r"(?ms)^## Differences from bench-b.*?(?=^## |\Z)",
            text,
        )
        self.assertIsNotNone(
            match, "missing Differences from bench-b section"
        )
        section = match.group(0)
        diff_block = section.split("What remains unchanged from bench-b:")[0]
        for token in (
            "lanczos",
            "nichols",
            "safe_stride='20'",
            "threading='False'",
            "mode='static'",
            "<output prefix='{prefix}'/>",
            "<alt_out> -1 </alt_out>",
        ):
            self.assertIn(token, diff_block)

    def test_extrapolated_miss_without_ladder_convergence_fails(self):
        import analyze_presub11_lean as az
        import bench_presub11_lean as lean

        target = float(lean.reference_150()["log_kappa"])
        rungs = [
            (_fake_rung(16, 32, target + 4.0e-3), Path("r1")),
            (_fake_rung(32, 64, target + 1.0e-3), Path("r2")),
        ]
        calls = iter(rungs)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            with mock.patch.object(
                lean, "run_rung", side_effect=lambda *a, **kw: next(calls)
            ):
                res = lean.once_ipi(
                    tmp_path, tmp_path / "scratch", 1, 0, max_factor=32
                )
        self.assertFalse(res["ladder_meets_own_bar"])
        self.assertEqual(res["ladder_stop_reason"], "factor_cap")
        self.assertAlmostEqual(res["quadratic_limit"], target, places=12)
        self.assertIsNone(res["converged_ln_kappa"])
        self.assertIsNone(res["ln_kappa_error"])
        self.assertFalse(res["meets_bar"])

        fake_rows = [
            {
                "arm": "ipi",
                "wall_s": 100.0 + i,
                "converged_ln_kappa": target,
                "meets_bar": True,
                "ladder_meets_own_bar": False,
                "run_refusal": False,
            }
            for i in range(6)
        ]
        summary = az.summarize_arm_rows(fake_rows)
        self.assertEqual(summary["meets"], 0)
        self.assertEqual(summary["misses"], 6)
        self.assertIsNone(summary["ln_kappa"])


if __name__ == "__main__":
    unittest.main()
