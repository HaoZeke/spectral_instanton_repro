#!/usr/bin/env python3
"""Pure-mpmath Gel'fand-Yaglom referee for CoupledWell at 450 K.

Reuses `scripts/si/proton_gy_referee.py`: the same Taylor multiple-shooting orbit
and parity-separated Dirichlet/Neumann propagation, with no binary64 arithmetic
in the solve. Temperature enters only through β = 1/(k_B T), and k_B is the
CODATA 2018 Hartree value pinned by `rgpot` `units::KB_HARTREE`
(`f64::from_bits(0x3eca90ad11890cbc)`).

Just below the crossover the Neumann determinant at λ = 0 is already negative
and the referee's linear eigenvalue estimate is not negative. The referee's
`bracket_negative_mode` then brackets the root from zero, doubling leftwards
until the determinant changes sign, and `isolate_bracketed_root` refines it.
The retained value is the N = 64, 60-digit rung. N = 128 is printed as the
convergence check. The script prints no wall time.

With a path argument the script also writes the record that
`cold::tests::coupled_well_at_450k_matches_the_mpmath_referee` reads, so the
test compares against this referee and not against a literal in the source:
`python3 certify/coupled_well_450k_gy.py Software/spectral-instanton/crates/spectral-instanton/testdata/coupled_well_450k_gy.txt`.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "si"))
import proton_gy_referee as gy  # noqa: E402

KB_BITS = 0x3ECA90AD11890CBC
REFERENCE_N = 64
REFERENCE_DPS = 60
CHECK_N = 128
CHECK_DPS = 60
SHOOT = 32


def kelvin_beta(temperature: str) -> mp.mpf:
    kb = mp.mpf(struct.unpack(">d", struct.pack(">Q", KB_BITS))[0])
    return mp.mpf(1) / (kb * mp.mpf(temperature))


def install_codata_beta() -> None:
    original = gy.setup_constants

    def setup_constants(temperature_str: str) -> dict:
        consts = original(temperature_str)
        consts["beta"] = kelvin_beta(temperature_str)
        return consts

    gy.setup_constants = setup_constants


def rung(panels: int, dps: int) -> dict:
    nodes, residual, _degree = gy.solve_orbit_staged("450", dps, panels, SHOOT)
    row = gy.evaluate_rung("450", dps, panels, SHOOT, nodes, residual)
    if row["status"] != "converged":
        raise RuntimeError(f"N={panels} did not converge: shift {row['translation_shift']}")
    return row


def main() -> None:
    install_codata_beta()
    print(f"mpmath {mp.__version__} backend {mp.libmp.BACKEND}")
    print(f"k_B bits 0x{KB_BITS:016x} beta {mp.nstr(kelvin_beta('450'), 20)}")
    reference = rung(REFERENCE_N, REFERENCE_DPS)
    check = rung(CHECK_N, CHECK_DPS)
    gap = abs(reference["ln_kappa"] - check["ln_kappa"])
    print(f"reference_ln_kappa {mp.nstr(reference['ln_kappa'], 20)}")
    print(f"negative_eigenvalue {mp.nstr(reference['negative_eigenvalue'], 12)}")
    print(f"check_N_{CHECK_N}_ln_kappa {mp.nstr(check['ln_kappa'], 20)}")
    print(f"panel_gap {mp.nstr(gap, 6)}")
    if len(sys.argv) > 1:
        record = (
            "# written by certify/coupled_well_450k_gy.py\n"
            "system = CoupledWell\n"
            "temperature_k = 450\n"
            f"kb_bits = 0x{KB_BITS:016x}\n"
            f"reference_panels = {REFERENCE_N}\n"
            f"check_panels = {CHECK_N}\n"
            f"digits = {REFERENCE_DPS}\n"
            f"ln_kappa = {mp.nstr(reference['ln_kappa'], 25)}\n"
            f"check_ln_kappa = {mp.nstr(check['ln_kappa'], 25)}\n"
            f"panel_gap = {mp.nstr(gap, 6)}\n"
        )
        Path(sys.argv[1]).write_text(record)


if __name__ == "__main__":
    main()
