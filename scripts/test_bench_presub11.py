"""Tests for the extended presubmission benchmark ladder."""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "si" / "src"))

import bench_presub11 as bench


def test_bar_matches_deposited_benchmark_threshold():
    from constants import LN_KAPPA_BAR

    assert LN_KAPPA_BAR == 1e-4
    assert bench.bar() == LN_KAPPA_BAR


def test_continued_xml_uses_shared_boltzmann_constant(monkeypatch):
    matched = types.ModuleType("retime_matched")
    seen = {}

    def doc_input_xml(temperature, nbeads, prefix):
        seen["temperature"] = temperature
        return "<simulation/>\n"

    matched.doc_input_xml = doc_input_xml
    driver = types.ModuleType("run_ipi_cbe")
    driver.KB = 2.0
    monkeypatch.setitem(sys.modules, "retime_matched", matched)
    monkeypatch.setitem(sys.modules, "run_ipi_cbe", driver)

    bench.continued_xml(300.0, 8, "sample", True)

    from spectral import KB_DEFAULT

    assert seen["temperature"] == 300.0 * KB_DEFAULT / driver.KB


def test_unconverged_rung_seeds_doubled_rung(monkeypatch, tmp_path):
    interpolation = types.ModuleType("ipi.utils.tools.instanton_interpolation")
    calls = []

    def interpolate_instanton(chk, input_geo, input_hess, nbeadsNew):
        calls.append((chk, nbeadsNew))
        Path("new_instanton.xyz").write_text("geometry\n")
        Path("new_hessian.dat").write_text("hessian\n")

    interpolation.interpolate_instanton = interpolate_instanton
    monkeypatch.setitem(sys.modules, "ipi", types.ModuleType("ipi"))
    monkeypatch.setitem(sys.modules, "ipi.utils", types.ModuleType("ipi.utils"))
    monkeypatch.setitem(
        sys.modules, "ipi.utils.tools", types.ModuleType("ipi.utils.tools")
    )
    monkeypatch.setitem(
        sys.modules, "ipi.utils.tools.instanton_interpolation", interpolation
    )

    driver = types.ModuleType("run_ipi_cbe")

    def run_one(work, temperature, nbeads, steps, tag):
        (work / "RESTART").write_text("restart\n")
        return {"converged_marker": False, "seconds": 1.0}

    driver.run_one = run_one
    monkeypatch.setitem(sys.modules, "run_ipi_cbe", driver)
    monkeypatch.setattr(bench, "continued_xml", lambda *args: "<simulation/>\n")

    initial = tmp_path / "initial.restart"
    initial.write_text("restart\n")
    first_work = tmp_path / "first"
    first, restart = bench.run_rung(first_work, 300.0, 8, initial, 16)
    second_work = tmp_path / "second"
    second, _ = bench.run_rung(second_work, 300.0, 16, restart, 32)

    assert not first["optimization_converged"]
    assert not second["optimization_converged"]
    assert restart == first_work / "RESTART"
    assert calls == [(str(initial), 8), (str(restart), 16)]


def test_bar_outcome_meets():
    assert bench.bar_outcome([{"meets_bar": True}, {"meets_bar": True}]) == "meets"


def test_bar_outcome_misses():
    assert bench.bar_outcome([{"meets_bar": False}, {"meets_bar": False}]) == "misses"


def test_bar_outcome_mixed():
    assert bench.bar_outcome([{"meets_bar": True}, {"meets_bar": False}]) == "mixed"


def test_ratio_lower_bound_uses_ladder_budget():
    exhausted = {
        "meets_bar": True,
        "ladder_meets_own_bar": False,
        "ladder_stop_reason": "force_cap",
    }
    completed = {
        "meets_bar": False,
        "ladder_meets_own_bar": True,
        "ladder_stop_reason": "own_bar",
    }

    assert bench.ratio_is_lower_bound([exhausted])
    assert not bench.ratio_is_lower_bound([completed])


def test_ratio_lower_bound_accepts_factor_cap():
    exhausted = {
        "meets_bar": True,
        "ladder_meets_own_bar": False,
        "ladder_stop_reason": "factor_cap",
    }

    assert bench.ratio_is_lower_bound([exhausted])
