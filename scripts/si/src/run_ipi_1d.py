"""i-PI instanton on the paper Eckart barrier and the quartic double well.

Eckart uses the documented 1D rate input: 32 beads, nichols, Powell updates,
tolerances 5e-6, 5e-6 and 1e-3, delta 0.1, largest step 0.05, at most 100 steps.
The double well uses the documented splitting input: 32 beads, nichols,
tolerances 1e-5, 1e-4 and 3e-3, delta 0.5, largest step 0.3, at most 200 steps.
The mass and the potential are those of the spectral check.
The factor is scored on the x coordinates with the ring-polymer expression.
"""
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from bead import kappa_beads  # noqa: E402
from run_eckart import ALPHA_H, V0 as ECK_V0, WIDTH, mass_of, pes_factory  # noqa: E402
from run_doublewell import half_length, well  # noqa: E402


def _ipi():
    import run_ipi_cbe as r

    return r


def _xml(mode, nbeads, steps, prefix, mass, temperature, energy, force, position, delta, biggest):
    end = "<" + "/" + "opt>"
    return f"""<simulation verbosity='low'>
  <output prefix='{prefix}'>
    <properties stride='1' filename='out'> [ step, potential ] </properties>
  </output>
  <total_steps> {steps} </total_steps>
  <ffsocket name='paper' mode='unix'>
    <address> {prefix} </address>
  </ffsocket>
  <system>
    <initialize nbeads='{nbeads}'>
      <file mode='xyz'> ts.xyz </file>
      <masses mode='manual' units='electronmass'> [ {mass:.12e} ] </masses>
      <cell mode='abc'> [100.0, 100.0, 100.0] </cell>
      <velocities mode='thermal' units='kelvin'> 0.0 </velocities>
    </initialize>
    <forces>
      <force forcefield='paper'> </force>
    </forces>
    <ensemble>
      <temperature units='kelvin'> {temperature:.8e} </temperature>
    </ensemble>
    <motion mode='instanton'>
      <instanton mode='{mode}'>
        <alt_out> 10 </alt_out>
        <tolerances>
          <energy> {energy} </energy>
          <force> {force} </force>
          <position> {position} </position>
        </tolerances>
        <delta> {delta} </delta>
        <opt> nichols {end}
        <hessian_update> powell </hessian_update>
        <hessian_asr> none </hessian_asr>
        <hessian_final> True </hessian_final>
        <hessian mode='file' shape='(3, 3)'> hessian.dat </hessian>
        <biggest_step> {biggest} </biggest_step>
      </instanton>
    </motion>
  </system>
</simulation>
"""


def _xyz(path):
    path.write_text("1\n# positions{angstrom}\nH  0.0  0.0  0.0\n")


def _hessian(path, curv):
    row = [curv, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 20.0]
    path.write_text(" ".join(f"{v:.8e}" for v in row) + "\n")


def _beta_temperature(beta):
    r = _ipi()
    return 1.0 / (r.KB * beta)


def setup_case(family, key):
    if family == "ipi-eck":
        ratio = int(key)
        mass = mass_of(ALPHA_H)
        beta = ratio * ALPHA_H / ECK_V0
        return {
            "kind": "eckart",
            "ratio": ratio,
            "v0": ECK_V0,
            "mass": mass,
            "beta": beta,
            "temperature": _beta_temperature(beta),
            "mode": "rate",
            "nbeads": 32,
            "steps": 100,
            "tol": (5e-6, 5e-6, 1e-3),
            "delta": 0.1,
            "biggest": 0.05,
            "width": WIDTH,
        }
    info = well(float(key))
    beta = 2.0 * half_length(info) / info["omega"]
    return {
        "kind": "well",
        "ratio": 0,
        "v0": float(key),
        "mass": 1.0,
        "beta": beta,
        "temperature": _beta_temperature(beta),
        "mode": "splitting",
        "nbeads": 32,
        "steps": 200,
        "tol": (1e-5, 1e-4, 3e-3),
        "delta": 0.5,
        "biggest": 0.3,
        "info": info,
    }


def _close_transit(x):
    """A rate instanton stored as a one-way transit is closed by its return."""
    step = float(np.median(np.abs(np.diff(x))))
    if step == 0.0 or abs(float(x[0] - x[-1])) <= 5.0 * step:
        return x
    return np.concatenate([x, x[-2:0:-1]])


def _load_q(work):
    import contextlib
    import io

    from ipi.engine.simulation import Simulation

    restart = work / "RESTART"
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        sim = Simulation.load_from_xml(
            open(restart), custom_verbosity="quiet", request_banner=False, read_only=True
        )
    return np.array(sim.syslist[0].motion.beads.q, dtype=np.float64)


def _splitting_from_kink(x, case):
    """Tunnel splitting of a bead kink, with the same phi ratio as the spectral check."""
    import math

    from hill import SamplesTooCoarse, hill_log_ratio
    from run_doublewell import splitting

    info = case["info"]
    beta = case["beta"]
    xx = np.concatenate([x, x[:1]])
    tt = np.linspace(0.0, beta, x.size + 1)
    nq = max(64, x.size)
    last = None
    while nq <= 4096:
        grid = np.linspace(0.0, beta, nq, endpoint=False)
        xs = np.interp(grid, tt, xx)
        x0 = info["x0"]
        uu = xs / x0
        curv = ((4.0 * info["V0"] / x0 ** 2) * (3.0 * uu * uu - 1.0)).reshape(nq, 1, 1)
        try:
            kink = hill_log_ratio(curv, beta, 1)
            well = hill_log_ratio(np.full_like(curv, info["omega2"]), beta, 0, modes=kink["modes"])
            phi2 = math.exp((kink["logdet_inst"] + kink["tail"]) - (well["logdet_inst"] + well["tail"]))
            return splitting(math.sqrt(phi2), info["action"]), info["action"]
        except SamplesTooCoarse as exc:
            last = exc
            nq *= 2
    raise RuntimeError(f"kink samples stayed coarse: {last}")


def _score(work, case):
    q = _load_q(work)
    x = _close_transit(q[:, 0]) if case["kind"] == "eckart" else q[:, 0]
    if case["kind"] == "well":
        delta, action = _splitting_from_kink(q[:, 0], case)
        return {"kappa": float(delta), "action": float(action), "log_kappa": None, "beads": int(q.shape[0])}
    if case["kind"] == "eckart":
        pes = pes_factory(ECK_V0, WIDTH)
        energy, _, hess = pes(x[:, None], 2)
        e_ts = ECK_V0
        h_ts = np.array([[-2.0 * ECK_V0 / WIDTH ** 2]])
        x_ts = np.zeros(1)
    else:
        info = case["info"]
        x0 = info["x0"]
        v0 = info["V0"]
        u = x / x0
        energy = v0 * (u * u - 1.0) ** 2
        # Second derivative of V = V0 (x^2/x0^2 - 1)^2.
        curv = (4.0 * v0 / x0 ** 2) * (3.0 * u * u - 1.0)
        hess = curv.reshape(-1, 1, 1)
        e_ts = v0
        h_ts = np.array([[-4.0 * v0 / x0 ** 2]])
        x_ts = np.zeros(1)
    masses = np.array([case["mass"]])
    return kappa_beads(x[:, None], energy, hess, masses, case["beta"], x_ts, e_ts, h_ts, False)


def once(family, key):
    r = _ipi()
    case = setup_case(family, key)
    work = r.WORK / "paper1d" / family / str(key)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    _xyz(work / "ts.xyz")
    if case["kind"] == "eckart":
        curv = -2.0 * ECK_V0 / WIDTH ** 2
    else:
        info = case["info"]
        curv = -4.0 * info["V0"] / info["x0"] ** 2
    _hessian(work / "hessian.dat", curv)
    tag = f"p{family[-3:]}{str(key).replace('.', '')}{os.getpid()}"
    energy, force, position = case["tol"]
    xml = _xml(
        case["mode"], case["nbeads"], case["steps"], tag, case["mass"], case["temperature"],
        energy, force, position, case["delta"], case["biggest"],
    )
    (work / "input.xml").write_text(xml)
    count = (work / "calls.txt").resolve()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(r.IPI_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["OMP_NUM_THREADS"] = "1"
    driver = [
        sys.executable, str(r.IPI_ROOT / "drivers" / "py" / "driver.py"),
        "-u", "-a", tag, "-m", "custom",
        "-P", str(SRC / "pes_paper1d.py"),
        "-o", f"kind={case['kind']},v0={case['v0']},count={count}",
    ]
    ipi_log = open(work / "ipi.out", "w")
    drv_log = open(work / "driver.out", "w")
    t0 = time.perf_counter()
    ipi = subprocess.Popen(
        [sys.executable, str(r.IPI), "input.xml"],
        cwd=work, env=env, stdout=ipi_log, stderr=subprocess.STDOUT,
    )
    while ipi.poll() is None and not r.listening(tag):
        time.sleep(r.POLL_S)
    drv = subprocess.Popen(driver, cwd=work, env=env, stdout=drv_log, stderr=subprocess.STDOUT)
    driver_rc = []

    def watch():
        driver_rc.append(drv.wait())
        if driver_rc[0] != 0 and ipi.poll() is None:
            ipi.terminate()

    thread = threading.Thread(target=watch)
    thread.start()
    rc = ipi.wait()
    thread.join()
    seconds = time.perf_counter() - t0
    ipi_log.close()
    drv_log.close()
    text = (work / "ipi.out").read_text(errors="replace")
    calls = int(count.read_text().strip()) if count.exists() else 0
    hess = text.count("We are going to compute the final hessian")
    converged = rc == 0 and "We are going to compute the final hessian" in text
    payload = {
        "seconds": seconds,
        "kappa": None,
        "action": None,
        "gradient": calls,
        "hessian": hess,
        "energy": calls,
        "force_calls": calls,
        "converged": converged,
        "returncode": rc,
        "nbeads": case["nbeads"],
        "temperature": case["temperature"],
    }
    if converged and (work / "RESTART").exists():
        try:
            kap = _score(work, case)
            payload["kappa"] = kap["kappa"]
            payload["action"] = kap["action"]
            payload["log_kappa"] = kap["log_kappa"]
        except Exception as exc:  # the geometry is still a converged optimization
            payload["score_error"] = str(exc)
    return payload
