#!/usr/bin/env python3
"""Tests of the certification flags in certify_anharm.py.

Run from this directory: ``python3 -m unittest test_certify_anharm``.
"""

import unittest

import certify_anharm as ca


def row(bar_instanton):
    return {"ln_instanton": 1.0, "bar_instanton": bar_instanton,
            "ln_linear": 1.0, "linear_refusal": None,
            "ln_cumulant": 1.0, "cumulant_refusal": None,
            "uniform": {"ln_kappa": 1.0}}


class InstantonCertificate(unittest.TestCase):
    def test_the_flag_reads_the_instanton_bar_against_the_ln_kappa_bar(self):
        for bar, certified in ((0.0, True), (1e-4, True),
                               (2e-4, False), (float("inf"), False), (float("nan"), False)):
            gap, ok = ca.estimates(row(bar), 0.75)["inst"]
            self.assertEqual(gap, 0.25)
            self.assertIs(ok, certified, bar)

    def test_an_uncertified_instanton_leaves_the_common_rows(self):
        e = ca.estimates(row(1e-3), 0.0)
        self.assertEqual(ca.cell(e["inst"]), "(+1.0000) not certified")
        self.assertEqual(ca.summary([(0.5, e, 0.0)], ("inst",))["inst"], (None, 0))

    def test_the_bar_is_the_crates(self):
        self.assertEqual(ca.LN_KAPPA_CERTIFICATION_BAR, 1e-4)


if __name__ == "__main__":
    unittest.main()
