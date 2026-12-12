"""i-PI driver for the vendored Stark–Werner surface.

The force is minus the Cartesian gradient. A call past the force budget
exits with status 2 so an over-budget optimization is not a success.
"""
import os
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from ipi.pes.dummy import Dummy_driver  # noqa: E402
from pes_sw import stark_werner_fh2  # noqa: E402

__DRIVER_NAME__ = "stark-werner"
__DRIVER_CLASS__ = "StarkWernerDriver"

_CALLS = Path(os.environ.get("SW_CALLS", "sw-calls.txt"))
_BUDGET = int(os.environ.get("SW_FORCE_BUDGET", "0"))


class StarkWernerDriver(Dummy_driver):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.problem = stark_werner_fh2()
        self.pes = self.problem["pes"]
        _CALLS.write_text("0\n")

    def compute_structure(self, cell, pos):
        del cell
        count = int(_CALLS.read_text().strip() or "0") + 1
        _CALLS.write_text(f"{count}\n")
        if _BUDGET and count > _BUDGET:
            raise SystemExit(2)
        point = np.asarray(pos, dtype=np.float64).reshape(1, -1)
        energy, gradient, _hessian = self.pes(point, 1)
        force = -np.asarray(gradient, dtype=np.float64).reshape(np.shape(pos))
        return float(energy[0]), force, np.zeros((3, 3)), ""
