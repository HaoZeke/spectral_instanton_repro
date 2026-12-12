"""i-PI ring-polymer instanton on H + CH4 / CBE, climbed to an infinite-bead kappa.

The driver returns the analytic NDER=1 gradient (force = -dV/dx), the same
derivative the spectral factor uses. Kappa is the ring-polymer expression
scored on the doubled i-PI orbit. A 1/N^2 ladder gives kappa(infinity).
"""
import inspect
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

# IPI is an i-PI 3.3.1 checkout with drivers/f90/driver.x built.
if "IPI" not in os.environ:
    raise SystemExit("set IPI to an i-PI 3.3.1 checkout")
IPI_ROOT = Path(os.environ["IPI"]).resolve()
sys.path.insert(0, str(IPI_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ipi.interfaces.sockets import InterfaceSocket  # noqa: E402
from ipi.utils.instools import red2comp  # noqa: E402
from ipi.utils.units import unit_to_internal, unit_to_user  # noqa: E402
from bead import kappa_beads  # noqa: E402
from pes_cbe import MASSES  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
WORK = Path(os.environ.get("IPI_WORK", REPO / "build" / "ipi"))
SADDLE = Path(__file__).resolve().parents[1] / "data" / "cbe_saddle.npz"
DRIVER = IPI_ROOT / "drivers" / "f90" / "driver.x"
IPI = IPI_ROOT / "bin" / "i-pi"
KB = unit_to_internal("temperature", "kelvin", 1.0)
SOCKET_PREFIX = inspect.signature(InterfaceSocket.__init__).parameters["sockets_prefix"].default
# __SO_ACCEPTCON in include/linux/net.h: set once the socket has called listen().
SO_ACCEPTCON = 1 << 16
# The driver connects at most this long after i-PI starts listening.
POLL_S = 0.05


def write_ts(directory, x_bohr, hessian):
    directory.mkdir(parents=True, exist_ok=True)
    names = ["H", "C", "H", "H", "H", "H"]
    xyz = directory / "ts.xyz"
    lines = ["6", "# positions{angstrom}"]
    for name, (x, y, z) in zip(names, x_bohr.reshape(6, 3)):
        xa = unit_to_user("length", "angstrom", float(x))
        ya = unit_to_user("length", "angstrom", float(y))
        za = unit_to_user("length", "angstrom", float(z))
        lines.append(f"{name}  {xa:.12e}  {ya:.12e}  {za:.12e}")
    xyz.write_text("\n".join(lines) + "\n")
    flat = np.asarray(hessian, dtype=np.float64).reshape(-1)
    np.savetxt(directory / "hessian.dat", flat.reshape(1, -1))
    return xyz


def input_xml(temperature, nbeads, steps, prefix):
    end_tag = "<" + "/" + "opt>"
    return f"""<simulation verbosity='low'>
  <output prefix='{prefix}'>
    <properties stride='1' filename='out'> [ step, potential ] </properties>
    <trajectory filename='pos' stride='1000' format='xyz' bead='0'> positions{{angstrom}} </trajectory>
  </output>
  <total_steps> {steps} </total_steps>
  <ffsocket name='cbe' mode='unix'>
    <address> {prefix} </address>
  </ffsocket>
  <system>
    <initialize nbeads='{nbeads}'>
      <file mode='xyz'> ts.xyz </file>
      <cell mode='abc'> [200.0, 200.0, 200.0] </cell>
      <velocities mode='thermal' units='kelvin'> 0.0 </velocities>
    </initialize>
    <forces>
      <force forcefield='cbe'> </force>
    </forces>
    <ensemble>
      <temperature units='kelvin'> {temperature} </temperature>
    </ensemble>
    <motion mode='instanton'>
      <instanton mode='rate'>
        <alt_out> 100000 </alt_out>
        <tolerances>
          <energy> 1e-8 </energy>
          <force> 1e-6 </force>
          <position> 1e-5 </position>
        </tolerances>
        <delta> 0.25 </delta>
        <opt> nichols {end_tag}
        <hessian_update> powell </hessian_update>
        <hessian_asr> poly </hessian_asr>
        <hessian_final> True </hessian_final>
        <biggest_step> 0.05 </biggest_step>
        <hessian mode='file' shape='(18, 18)'> hessian.dat </hessian>
      </instanton>
    </motion>
  </system>
</simulation>
"""


def listening(address):
    """Whether the kernel lists the i-PI socket for address as accepting connections."""
    path = SOCKET_PREFIX + address
    with open("/proc/net/unix", encoding="ascii") as handle:
        next(handle)
        for line in handle:
            fields = line.split()
            if len(fields) == 8 and fields[7] == path and int(fields[3], 16) & SO_ACCEPTCON:
                return True
    return False


def run_one(directory, temperature, nbeads, steps, prefix):
    """Run one i-PI optimization with the CBE driver as its only client.

    i-PI binds the socket file before it listens, and driver.x exits on a
    refused connection, so the driver starts only once the socket accepts.
    A driver that exits with an error stops i-PI, which would otherwise wait
    for a client forever.
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = str(IPI_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    stale = Path(SOCKET_PREFIX + prefix)
    if stale.is_socket() and not listening(prefix):
        stale.unlink()
    ipi_log = open(directory / "ipi.out", "w")
    drv_log = open(directory / "driver.out", "w")
    t0 = time.perf_counter()
    ipi = subprocess.Popen(
        [sys.executable, str(IPI), "input.xml"],
        cwd=directory, env=env, stdout=ipi_log, stderr=subprocess.STDOUT,
    )
    while ipi.poll() is None and not listening(prefix):
        time.sleep(POLL_S)
    drv = subprocess.Popen(
        [str(DRIVER), "-u", "-a", prefix, "-m", "ch4hcbe"],
        cwd=directory, env=env, stdout=drv_log, stderr=subprocess.STDOUT,
    )
    driver_rc = []

    def stop_server_on_driver_error():
        driver_rc.append(drv.wait())
        if driver_rc[0] != 0:
            ipi.terminate()

    watcher = threading.Thread(target=stop_server_on_driver_error)
    watcher.start()
    rc = ipi.wait()
    watcher.join()
    seconds = time.perf_counter() - t0
    ipi_log.close()
    drv_log.close()
    text = (directory / "ipi.out").read_text(errors="replace")
    converged = rc == 0 and ("We are going to compute the final hessian" in text or "FINAL" in text)
    return {
        "returncode": rc,
        "driver_returncode": driver_rc[0],
        "seconds": seconds,
        "converged_marker": converged,
        "tail": text[-1500:] + (directory / "driver.out").read_text(errors="replace")[-500:],
    }


def score(directory, temperature):
    """Read the final geometry and hessian i-PI wrote and return finite-N kappa."""
    # final xyz: prefix_FINAL_<step>.xyz may be several; take the restart instead
    restart = directory / "RESTART"
    if not restart.exists():
        raise FileNotFoundError(restart)
    from ipi.engine.simulation import Simulation
    sim = Simulation.load_from_xml(open(restart), custom_verbosity="quiet", request_banner=False, read_only=True)
    beads = sim.syslist[0].motion.beads
    q = np.array(beads.q, dtype=np.float64)  # (half, 18) bohr
    pots = np.array(sim.syslist[0].motion.optarrays["old_u"], dtype=np.float64)
    hess = np.array(sim.syslist[0].motion.optarrays["hessian"], dtype=np.float64)
    n_half = q.shape[0]
    nat = 6
    h_half = red2comp(hess, n_half, nat)
    # double the open half the way the i-PI post-processor does
    q_full = np.concatenate([q, np.flipud(q)], axis=0)
    n_full = 2 * n_half
    ii = 3 * nat
    iii = ii * n_half
    h_full_big = np.zeros((iii * 2, iii * 2))
    h_full_big[:iii, :iii] = h_half
    for i in range(n_half):
        x = i * ii + iii
        y = (n_half - 1 - i) * ii
        h_full_big[x:x + ii, x:x + ii] = h_half[y:y + ii, y:y + ii]
    hess_beads = np.zeros((n_full, ii, ii))
    for i in range(n_full):
        sl = slice(i * ii, (i + 1) * ii)
        hess_beads[i] = h_full_big[sl, sl]
    energy = np.concatenate([pots, pots[::-1]])
    z = np.load(SADDLE)
    beta = 1.0 / (KB * temperature)
    kap = kappa_beads(q_full, energy, hess_beads, MASSES, beta, z["x"], float(z["e"]), z["h"], True)
    kap["half_beads"] = int(n_half)
    kap["full_beads"] = int(n_full)
    return kap


def extrapolate(rows):
    """kappa = L + c2/N^2 + c4/N^4 on the three finest full-bead counts."""
    use = rows[-3:]
    n = np.array([r["full_beads"] for r in use], dtype=np.float64)
    y = np.array([r["log_kappa"] for r in use], dtype=np.float64)
    x2 = 1.0 / n ** 2
    x4 = x2 ** 2
    a = np.column_stack([np.ones_like(x2), x2, x4])
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    return {"log_kappa_inf": float(coef[0]), "kappa_inf": float(math.exp(coef[0])), "n": [int(v) for v in n]}

