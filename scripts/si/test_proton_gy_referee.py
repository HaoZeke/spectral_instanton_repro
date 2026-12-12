#!/usr/bin/env python3
"""Unit tests for the pure-mpmath GY referee."""

import inspect
import re
import tempfile
import unittest
from pathlib import Path

import mpmath as mp

import proton_gy_referee as gy


class TestBracketIsolation(unittest.TestCase):
    def test_early_exact_zero_never_returns_open_bracket(self) -> None:
        mp.mp.dps = 100
        root = mp.mpf("-4.0177617925073078223e-23")
        lo = root * mp.mpf("1.0001")
        hi = root * mp.mpf("0.9999")
        rel_tol = mp.mpf("1e-50")

        # Force fn(mid) == 0 on the very first bisection / secant probe while
        # remaining strictly monotone and nonzero away from the root.
        mid_first = (lo + hi) / 2

        def fn(x: mp.mpf) -> mp.mpf:
            if x == mid_first or abs(x - root) < abs(root) * mp.mpf("1e-80"):
                return mp.mpf(0)
            return x - root

        lam, out_lo, out_hi = gy.isolate_bracketed_root(fn, lo, hi, rel_tol)
        self.assertLess(out_lo, out_hi)
        self.assertLess(fn(out_lo) * fn(out_hi), 0)
        self.assertLessEqual(out_hi - out_lo, abs(lam) * rel_tol)

    def test_exact_midpoint_hit_tightens_bracket(self) -> None:
        mp.mp.dps = 120
        root = mp.mpf("-7.0713702438906668817e-12")
        lo = root * mp.mpf("1.0002")
        hi = root * mp.mpf("0.9998")
        rel_tol = mp.mpf("1e-60")

        def fn(x: mp.mpf) -> mp.mpf:
            if x == root:
                return mp.mpf(0)
            return x - root

        lam, out_lo, out_hi = gy.isolate_bracketed_root(fn, lo, hi, rel_tol)
        self.assertLess(out_lo, out_hi)
        self.assertLess(fn(out_lo) * fn(out_hi), 0)
        self.assertLessEqual(out_hi - out_lo, abs(lam) * rel_tol)

    def test_display_output_path_handles_paths_outside_root(self) -> None:
        inside = gy.ROOT / "docs" / "measurements" / "proton-gy-referee-summary.csv"
        self.assertEqual(
            gy.display_output_path(inside),
            Path("docs/measurements/proton-gy-referee-summary.csv"),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            outside = Path(tmpdir) / "proton-gy-referee-summary.csv"
            self.assertEqual(gy.display_output_path(outside), outside)


class TestBracketNegativeMode(unittest.TestCase):
    """`bracket_negative_mode` against a determinant with one known root."""

    ROOT = mp.mpf("-0.0123")
    MAX_ABS_W = mp.mpf("3.5")
    N_PANELS = 24

    def setUp(self) -> None:
        mp.mp.dps = 60

    def det(self, x: mp.mpf) -> mp.mpf:
        return x - self.ROOT

    def rel_tol(self, anchor: mp.mpf) -> mp.mpf:
        return mp.mpf(self.N_PANELS) * mp.mpf(64) * mp.eps * (self.MAX_ABS_W / abs(anchor))

    def check_widened_bracket(self, bracket) -> None:
        lam0 = self.ROOT * mp.mpf("1.3")
        lo, hi, rel_tol = bracket(self.det, lam0, self.MAX_ABS_W, self.N_PANELS)
        self.assertLess(lo, self.ROOT)
        self.assertGreater(hi, self.ROOT)
        self.assertLess(self.det(lo) * self.det(hi), 0)
        self.assertEqual(rel_tol, self.rel_tol(lam0))

    def check_bracket_from_zero(self, bracket, lam0: mp.mpf) -> None:
        lo, hi, rel_tol = bracket(self.det, lam0, self.MAX_ABS_W, self.N_PANELS)
        first = -mp.mpf(2) ** (-10)
        self.assertEqual(hi, 0)
        self.assertLess(lo, hi)
        self.assertLess(self.det(lo) * self.det(hi), 0)
        # The leftward doubling stops at the first power-of-two multiple of the
        # seed that changes sign, so half of that endpoint does not.
        self.assertEqual(lo / first, 2 ** round(mp.log(lo / first, 2)))
        self.assertGreater(self.det(lo / 2) * self.det(hi), 0)
        self.assertEqual(rel_tol, self.rel_tol(lo))

    def test_a_negative_estimate_is_widened_around_itself(self) -> None:
        self.check_widened_bracket(gy.bracket_negative_mode)

    def test_a_positive_estimate_is_bracketed_from_zero(self) -> None:
        self.check_bracket_from_zero(gy.bracket_negative_mode, mp.mpf("0.004"))

    def test_a_zero_estimate_is_bracketed_from_zero(self) -> None:
        self.check_bracket_from_zero(gy.bracket_negative_mode, mp.mpf(0))

    def test_a_determinant_without_a_negative_root_is_refused(self) -> None:
        def positive(_x: mp.mpf) -> mp.mpf:
            return mp.mpf(1)

        for lam0 in (mp.mpf("-0.02"), mp.mpf("0.004")):
            with self.assertRaises(RuntimeError):
                gy.bracket_negative_mode(positive, lam0, self.MAX_ABS_W, self.N_PANELS)

    def bad_values(self):
        return (mp.mpf("nan"), mp.inf, -mp.inf)

    def poisoned(self, call: int, bad: mp.mpf):
        """The true determinant, except that evaluation number `call` (from 1) is `bad`."""
        calls = [0]

        def det(x: mp.mpf) -> mp.mpf:
            calls[0] += 1
            return bad if calls[0] == call else self.det(x)

        return det

    def check_non_finite_refused(self, bracket) -> None:
        """Every determinant value the helper reads must be finite.

        The widening branch evaluates the determinant eight times and the
        branch from zero six times on this fixture, so poisoning one of the
        first six evaluations reaches every read in both branches.
        """
        for lam0 in (self.ROOT * mp.mpf("1.3"), mp.mpf("0.004")):
            for bad in self.bad_values():
                for call in range(1, 7):
                    try:
                        result = bracket(self.poisoned(call, bad), lam0, self.MAX_ABS_W, self.N_PANELS)
                    except gy.NonFiniteValue:
                        continue
                    except RuntimeError as error:
                        self.fail(f"lam0 {lam0}, {bad} at evaluation {call} raised {error!r}")
                    self.fail(f"lam0 {lam0}, {bad} at evaluation {call} returned {result}")

    def check_non_finite_inputs_refused(self, bracket) -> None:
        for bad in self.bad_values():
            for lam0, max_abs_w in ((bad, self.MAX_ABS_W), (self.ROOT * 2, bad), (mp.mpf("0.004"), bad)):
                try:
                    result = bracket(self.det, lam0, max_abs_w, self.N_PANELS)
                except gy.NonFiniteValue:
                    continue
                except RuntimeError as error:
                    self.fail(f"lam0 {lam0}, scale {max_abs_w} raised {error!r}")
                self.fail(f"lam0 {lam0}, scale {max_abs_w} returned {result}")

    def test_a_non_finite_determinant_is_refused(self) -> None:
        self.check_non_finite_refused(gy.bracket_negative_mode)

    def test_a_non_finite_estimate_or_scale_is_refused(self) -> None:
        self.check_non_finite_inputs_refused(gy.bracket_negative_mode)

    def plateau(self, x: mp.mpf) -> mp.mpf:
        """The determinant with a dead zone around the root, so no sign change is found near it."""
        if abs(x - self.ROOT) < abs(self.ROOT) / 3:
            return mp.mpf(0)
        return self.det(x)

    def evaluations_until_done(self, isolate, fn, lo: mp.mpf, hi: mp.mpf, rel_tol: mp.mpf) -> int:
        calls = [0]

        def counted(x: mp.mpf) -> mp.mpf:
            calls[0] += 1
            return fn(x)

        try:
            isolate(counted, lo, hi, rel_tol)
        except gy.NonFiniteValue:
            self.fail("the clean function was refused as non-finite")
        except RuntimeError:
            pass
        return calls[0]

    def check_isolation_refuses_non_finite(self, isolate) -> None:
        lo, hi = self.ROOT * mp.mpf("1.5"), self.ROOT * mp.mpf("0.5")
        rel_tol = mp.mpf("1e-30")
        for name, fn in (("linear", self.det), ("with a dead zone", self.plateau)):
            total = self.evaluations_until_done(isolate, fn, lo, hi, rel_tol)
            self.assertGreater(total, 2, name)
            for bad in self.bad_values():
                for call in range(1, total + 1):
                    calls = [0]

                    def poisoned(x: mp.mpf) -> mp.mpf:
                        calls[0] += 1
                        return bad if calls[0] == call else fn(x)

                    with self.assertRaises(gy.NonFiniteValue, msg=f"{name}: {bad} at evaluation {call}"):
                        isolate(poisoned, lo, hi, rel_tol)

    def test_isolation_refuses_a_non_finite_function(self) -> None:
        self.check_isolation_refuses_non_finite(gy.isolate_bracketed_root)

    def test_every_isolation_guard_is_needed(self) -> None:
        source = inspect.getsource(gy.isolate_bracketed_root)
        guards = re.findall(r"require_finite\((fn\([^)]*\)), \"[^\"]*\"\)", source)
        self.assertGreater(len(guards), 0)
        for guard in re.finditer(r"require_finite\((fn\([^)]*\)), \"[^\"]*\"\)", source):
            mutated = source.replace(guard.group(0), guard.group(1))
            namespace = dict(vars(gy))
            exec(mutated, namespace)
            with self.subTest(unguarded=guard.group(0)):
                try:
                    self.check_isolation_refuses_non_finite(namespace["isolate_bracketed_root"])
                except (AssertionError, RuntimeError):
                    continue
                self.fail(f"`{guard.group(0)}` can be removed without a test noticing")

    def mutant(self, old: str, new: str):
        source = inspect.getsource(gy.bracket_negative_mode)
        self.assertEqual(source.count(old), 1, f"`{old}` is not in the helper once")
        namespace = dict(vars(gy))
        exec(source.replace(old, new), namespace)
        return namespace["bracket_negative_mode"]

    def killed(self, mutant, check, *args) -> bool:
        try:
            check(mutant, *args)
        except (AssertionError, RuntimeError):
            return True
        return False

    def test_the_checks_kill_one_mutant_per_branch(self) -> None:
        cases = [
            ("leftward step 2 -> 3", "left *= 2", "left *= 3", self.check_bracket_from_zero, mp.mpf("0.004")),
            ("zero estimate takes the widened branch", "if lam0 < 0:", "if lam0 <= 0:", self.check_bracket_from_zero, mp.mpf(0)),
            ("endpoints returned in the wrong order", "return left, mp.mpf(0),", "return mp.mpf(0), left,", self.check_bracket_from_zero, mp.mpf("0.004")),
            ("widening on the wrong side", "lam0 * (mp.mpf(1) - expand)", "lam0 * (mp.mpf(1) + expand)", self.check_widened_bracket),
            (
                "determinant at zero unchecked",
                'require_finite(eval_neumann_det(mp.mpf(0)), "determinant at zero")',
                "eval_neumann_det(mp.mpf(0))",
                self.check_non_finite_refused,
            ),
            (
                "seed determinant unchecked",
                'require_finite(eval_neumann_det(left), "determinant at the seed point")',
                "eval_neumann_det(left)",
                self.check_non_finite_refused,
            ),
            (
                "doubled determinant unchecked",
                'require_finite(eval_neumann_det(left), "determinant at the doubled point")',
                "eval_neumann_det(left)",
                self.check_non_finite_refused,
            ),
            (
                "initial lower determinant unchecked",
                '\n        flo = require_finite(eval_neumann_det(lo), "determinant at the lower end")',
                "\n        flo = eval_neumann_det(lo)",
                self.check_non_finite_refused,
            ),
            (
                "initial upper determinant unchecked",
                '\n        fhi = require_finite(eval_neumann_det(hi), "determinant at the upper end")',
                "\n        fhi = eval_neumann_det(hi)",
                self.check_non_finite_refused,
            ),
            (
                "widened lower determinant unchecked",
                'require_finite(eval_neumann_det(lo), "determinant at the widened lower end")',
                "eval_neumann_det(lo)",
                self.check_non_finite_refused,
            ),
            (
                "widened upper determinant unchecked",
                'require_finite(eval_neumann_det(hi), "determinant at the widened upper end")',
                "eval_neumann_det(hi)",
                self.check_non_finite_refused,
            ),
            (
                "estimate unchecked",
                'require_finite(lam0, "linear estimate of the negative mode")',
                "lam0",
                self.check_non_finite_inputs_refused,
            ),
            (
                "scale unchecked",
                'require_finite(max_abs_w, "largest frequency")',
                "max_abs_w",
                self.check_non_finite_inputs_refused,
            ),
        ]
        for name, old, new, check, *args in cases:
            with self.subTest(mutant=name):
                self.assertTrue(self.killed(self.mutant(old, new), check, *args), name)
        for check in (self.check_widened_bracket, self.check_non_finite_refused, self.check_non_finite_inputs_refused):
            with self.subTest(unmutated=check.__name__):
                self.assertFalse(self.killed(gy.bracket_negative_mode, check))


if __name__ == "__main__":
    unittest.main()
