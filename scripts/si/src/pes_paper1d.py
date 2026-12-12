"""i-PI socket potential for the paper Eckart barrier and quartic double well.

The reaction coordinate is x. y and z are stiff springs so the instanton
stays on the line. The count file records one energy and one gradient per call.
"""
from pathlib import Path

import numpy as np
from ipi.pes.dummy import Dummy_driver

__DRIVER_NAME__ = "paper1d"
__DRIVER_CLASS__ = "PaperDriver"

# Stiff transverse spring, in the same units as the barrier.
K_TRANS = 20.0


class PaperDriver(Dummy_driver):
    def __init__(self, kind="eckart", ratio=2, v0=1.0, count="var/ipi-calls.txt", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kind = str(kind)
        self.v0 = float(v0)
        self.count_path = Path(str(count))
        self.n = 0

    def _potential(self, x):
        if self.kind == "eckart":
            u = x
            sech = 1.0 / np.cosh(u)
            tanh = np.tanh(u)
            energy = self.v0 * sech * sech
            grad = self.v0 * (-2.0) * sech * sech * tanh
            return energy, grad
        x0 = 5.0 * np.sqrt(self.v0)
        u = x / x0
        energy = self.v0 * (u * u - 1.0) ** 2
        grad = 4.0 * self.v0 * u * (u * u - 1.0) / x0
        return energy, grad

    def __call__(self, cell, pos):
        self.n += 1
        self.count_path.parent.mkdir(parents=True, exist_ok=True)
        self.count_path.write_text(f"{self.n}\n")
        pos3 = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
        energy = 0.0
        force = np.zeros_like(pos3)
        for i, (x, y, z) in enumerate(pos3):
            e, gx = self._potential(x)
            energy += float(e)
            force[i, 0] = -gx
            energy += 0.5 * K_TRANS * (y * y + z * z)
            force[i, 1] = -K_TRANS * y
            force[i, 2] = -K_TRANS * z
        vir = np.zeros_like(cell)
        return energy, force.reshape(np.shape(pos)), vir, " "
