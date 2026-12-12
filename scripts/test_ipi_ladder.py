"""The deposited 100 K ladder and the Vanilla input substitution."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "si" / "src"))

from ipi_documented import (  # noqa: E402
    cooling_temperatures,
    deposited_100k,
    even_power_limit,
    retarget,
)


def test_n64_prints_as_the_deposited_ladder():
    point = deposited_100k()
    rung = next(row for row in point["rungs"] if row["N"] == 64)
    shown = f"{rung['log_kappa']:.3f}"
    if shown != "30.986":
        raise SystemExit(f"N=64 prints as {shown}")
    limit = math.log(point["kappa_inf"])
    shown_limit = f"{limit:.14f}"
    if shown_limit != "28.54390380707691":
        raise SystemExit(f"the extrapolated logarithm prints as {shown_limit}")


def test_even_power_limit_lies_inside_the_deposited_interval():
    point = deposited_100k()
    last = point["rungs"][-3:]
    limit = even_power_limit([row["N"] for row in last], [row["log_kappa"] for row in last])
    low = math.log(point["kappa_low"])
    high = math.log(point["kappa_high"])
    if not (low < limit < high):
        raise SystemExit(f"even-power limit {limit} is outside [{low}, {high}]")


def test_cooling_keeps_the_example_and_stops_at_the_target():
    cooled = [int(value) for value in cooling_temperatures(100)]
    if cooled[0] != 300 or cooled[-1] != 100:
        raise SystemExit(f"unexpected schedule {cooled}")
    if 50 in cooled:
        raise SystemExit("100 K cooling included 50 K")


def test_analytic_step_is_the_batch_parameter():
    from ipi_documented import analytic_step

    step = analytic_step()
    text = (
        Path(__file__).resolve().parent / "si" / "pes" / "cbe_batch.f90"
    ).read_text(encoding="utf-8")
    shown = f"{step:.1e}".replace("e-0", "d-").replace("e-", "d-")
    if shown not in text and f"{step:.1e}" not in text.replace("d", "e").replace("D", "e"):
        raise SystemExit(f"parsed step {step} is not the batch parameter")


def test_retarget_keeps_the_tolerance_line():
    xml = "\n".join(
        [
            "<initialize nbeads='20'>",
            "<address> localhost </address>",
            "<temperature units=\"kelvin\">300</temperature>",
            "<total_steps>20</total_steps>",
            "<energy> KEEP </energy>",
            "<hessian mode='file' shape='(18, 18)' >hessian.dat</hessian>",
        ]
    )
    out = retarget(xml, 32, 100, "cbe100")
    if "nbeads='32'" not in out or ">100<" not in out or "cbe100" not in out:
        raise SystemExit("retarget did not apply the bead count, temperature and socket")
    if "<energy> KEEP </energy>" not in out:
        raise SystemExit("retarget changed a tolerance line")
    if "localhost" in out or "nbeads='20'" in out:
        raise SystemExit("retarget left the example bead count or socket in place")


if __name__ == "__main__":
    test_n64_prints_as_the_deposited_ladder()
    test_even_power_limit_lies_inside_the_deposited_interval()
    test_cooling_keeps_the_example_and_stops_at_the_target()
    test_analytic_step_is_the_batch_parameter()
    test_retarget_keeps_the_tolerance_line()
