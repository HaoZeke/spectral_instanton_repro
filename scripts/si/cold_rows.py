"""Stark–Werner rows at 8, 7, 6 and 5 K, and an i-PI instanton at each.

One sample is one serial call of `rate`. The force tolerance is the
gradient ladder noise on the saddle, in hartree per bohr. The position
tolerance is the displacement where that noise appears, and the energy
tolerance is the noise times that displacement. i-PI is given that same
criterion and at most as many force evaluations as the spectral call used.
A run that exceeds the budget or misses the tolerance is a failure.

The output path is the first argument. `--samples N` repeats the spectral
timing N times on one core; the i-PI comparison uses the first sample's
force budget. Nothing here is a published rate.
"""
import json
import math
import os
import shutil
import site
import subprocess
import sys
import threading
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

from algo_mapped import force_resolution  # noqa: E402
from generic_instanton import rate  # noqa: E402
from pes_sw import stark_werner_fh2  # noqa: E402
from spectral import CallCounter, KB_DEFAULT  # noqa: E402

TEMPERATURES = (8.0, 7.0, 6.0, 5.0)


def _resolution(problem):
    frame = np.asarray(problem["saddle"]["x"], dtype=np.float64)
    return force_resolution(problem["pes"], frame, CallCounter())


def _spectral(problem, temperature):
    started = time.perf_counter()
    out = rate(problem["pes"], problem["saddle"], problem["minima"], [temperature])
    elapsed = time.perf_counter() - started
    row = out["points"][0]
    calls = row["calls"] or {}
    return {
        "temperature_K": float(temperature),
        "log_kappa": row["log_kappa"],
        "error": row["error"],
        "gradients": int(calls.get("gradient", 0)),
        "wall_s": float(elapsed),
        "success": row["log_kappa"] is not None and row["error"] is None,
    }


def _beads(problem, temperature):
    masses = np.asarray(problem["masses"], dtype=np.float64)
    hessian = np.asarray(problem["saddle"]["hessian"], dtype=np.float64)
    weighted = hessian / np.sqrt(masses)[:, None]
    weighted = weighted / np.sqrt(masses)[None, :]
    values = np.linalg.eigvalsh(0.5 * (weighted + weighted.T))
    stable = [float(v) for v in values if v > 0.0]
    omega = math.sqrt(max(stable)) if stable else 1.0
    beta = 1.0 / (KB_DEFAULT * float(temperature))
    # A bead spring (2π / β)² P² has to sit above the stiffest physical mode.
    count = int(math.ceil(beta * omega / (2.0 * math.pi)))
    return max(count, 4)


def _tool(name):
    found = shutil.which(name)
    if found:
        return found
    candidate = Path(site.getuserbase()) / "bin" / name
    return str(candidate) if candidate.exists() else None


def _socket_prefix():
    import inspect
    from ipi.interfaces.sockets import InterfaceSocket

    return inspect.signature(InterfaceSocket.__init__).parameters["sockets_prefix"].default


def _accepting(prefix):
    """Whether i-PI's unix socket for `prefix` is accepting connections."""
    path = _socket_prefix() + prefix
    with open("/proc/net/unix", encoding="ascii") as handle:
        next(handle)
        for line in handle:
            fields = line.split()
            if len(fields) == 8 and fields[-1] == path and int(fields[3], 16) & (1 << 16):
                return True
    return False


def _ipi(problem, temperature, budget, resolution, work):
    ipi_bin = _tool("i-pi")
    driver_bin = _tool("i-pi-py_driver")
    if ipi_bin is None or driver_bin is None:
        return {"success": False, "error": "i-PI is not installed"}
    if budget <= 0:
        return {"success": False, "error": "the spectral call used no forces, so there is no shared budget"}
    beads = _beads(problem, temperature)
    steps = max(int(budget) // int(beads), 1)
    directory = (work / f"t{temperature:.0f}").resolve()
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    masses = np.asarray(problem["masses"], dtype=np.float64).reshape(-1, 3)[:, 0]
    # The stored masses are in electron masses.
    mass_text = ", ".join(f"{float(m):.8e}" for m in masses)
    hessian = np.asarray(problem["saddle"]["hessian"], dtype=np.float64).reshape(-1)
    np.savetxt(directory / "hessian.dat", hessian.reshape(1, -1))
    from ipi.utils.units import unit_to_user

    coords = np.asarray(problem["saddle"]["x"], dtype=np.float64).reshape(3, 3)
    lines = ["3", "# positions{angstrom}"]
    for name, xyz in zip(("F", "H", "H"), coords):
        converted = [unit_to_user("length", "angstrom", float(v)) for v in xyz]
        lines.append(" ".join([name] + [f"{v:.12e}" for v in converted]))
    (directory / "ts.xyz").write_text("\n".join(lines) + "\n")
    prefix = f"fh2{int(temperature)}"
    force = float(resolution["noise"])
    position = float(resolution["length"])
    energy = max(float(resolution.get("energy", 0.0)), float(resolution.get("measured_energy", 0.0)))
    end_tag = "<" + "/" + "opt>"
    xml = f"""<simulation verbosity='low'>
  <output prefix='{prefix}'>
    <properties stride='1' filename='out'> [ step, potential ] </properties>
  </output>
  <total_steps> {steps} </total_steps>
  <ffsocket name='sw' mode='unix'>
    <address> {prefix} </address>
  </ffsocket>
  <system>
    <initialize nbeads='{beads}'>
      <file mode='xyz'> ts.xyz </file>
      <masses mode='manual' units='electronmass'> [ {mass_text} ] </masses>
      <cell mode='abc'> [100.0, 100.0, 100.0] </cell>
      <velocities mode='thermal' units='kelvin'> 0.0 </velocities>
    </initialize>
    <forces>
      <force forcefield='sw'> </force>
    </forces>
    <ensemble>
      <temperature units='kelvin'> {temperature:.8e} </temperature>
    </ensemble>
    <motion mode='instanton'>
      <instanton mode='rate'>
        <alt_out> 100000 </alt_out>
        <tolerances>
          <energy> {energy:.8e} </energy>
          <force> {force:.8e} </force>
          <position> {position:.8e} </position>
        </tolerances>
        <delta> 0.1 </delta>
        <opt> nichols {end_tag}
        <hessian_update> powell </hessian_update>
        <hessian_asr> none </hessian_asr>
        <hessian_final> True </hessian_final>
        <biggest_step> 0.05 </biggest_step>
        <hessian mode='file' shape='(9, 9)'> hessian.dat </hessian>
      </instanton>
    </motion>
  </system>
</simulation>
"""
    (directory / "input.xml").write_text(xml)
    calls = directory / "sw-calls.txt"
    env = os.environ.copy()
    env["SW_FORCE_BUDGET"] = str(int(budget))
    env["SW_CALLS"] = str(calls)
    env["OMP_NUM_THREADS"] = "1"
    driver = Path(__file__).resolve().parent / "pes" / "sw_driver.py"
    started = time.perf_counter()
    server_log = open(directory / "ipi.out", "w")
    driver_log = open(directory / "driver.out", "w")
    server = subprocess.Popen(
        [ipi_bin, "input.xml"],
        cwd=directory, env=env, stdout=server_log, stderr=subprocess.STDOUT,
    )
    while server.poll() is None and not _accepting(prefix):
        time.sleep(0.05)
    if server.poll() is not None:
        server_log.close()
        driver_log.close()
        text = (directory / "ipi.out").read_text(errors="replace")
        return {
            "temperature_K": float(temperature),
            "success": False,
            "error": "i-PI exited before accepting a force client",
            "tail": text[-800:],
            "budget": int(budget),
        }
    client = subprocess.Popen(
        [driver_bin, "-u", "-a", prefix, "-m", "custom", "-P", str(driver)],
        cwd=directory, env=env, stdout=driver_log, stderr=subprocess.STDOUT,
    )

    def _stop_if_the_driver_fails():
        if client.wait() != 0 and server.poll() is None:
            server.terminate()

    watcher = threading.Thread(target=_stop_if_the_driver_fails)
    watcher.start()
    server_rc = server.wait()
    if client.poll() is None:
        client.terminate()
    client_rc = client.wait()
    watcher.join()
    elapsed = time.perf_counter() - started
    server_log.close()
    driver_log.close()
    log = (directory / "ipi.out").read_text(errors="replace")
    used = int(calls.read_text().strip()) if calls.exists() else 0
    converged = "FINAL" in log or "converged" in log.lower()
    within_budget = used <= int(budget)
    return {
        "temperature_K": float(temperature),
        "beads": int(beads),
        "steps_cap": int(steps),
        "force_tolerance_ha_per_bohr": force,
        "position_tolerance_bohr": position,
        "energy_tolerance_ha": energy,
        "gradients": int(used),
        "budget": int(budget),
        "wall_s": float(elapsed),
        "returncode": int(server_rc),
        "driver_returncode": int(client_rc),
        "success": bool(converged and within_budget and client_rc == 0),
    }


def _write(path, samples, resolution, spectral, ipi_rows):
    first = {}
    for row in spectral:
        first.setdefault(row["temperature_K"], row)
    grouped = []
    for temperature in TEMPERATURES:
        times = [row["wall_s"] for row in spectral if row["temperature_K"] == float(temperature)]
        if not times:
            continue
        ordered = sorted(times)
        if len(ordered) >= 2:
            mid = len(ordered) // 2
            median = 0.5 * (ordered[mid - 1] + ordered[mid]) if len(ordered) % 2 == 0 else ordered[mid]
        else:
            median = ordered[0]
        grouped.append({
            "temperature_K": float(temperature),
            "samples_s": times,
            "median_s": float(median),
            "gradients": [row["gradients"] for row in spectral if row["temperature_K"] == float(temperature)],
            "log_kappa": first[float(temperature)]["log_kappa"],
            "error": first[float(temperature)]["error"],
            "success": first[float(temperature)]["success"],
        })
    payload = {
        "temperatures_K": list(TEMPERATURES),
        "samples": int(samples),
        "force_resolution": {
            "noise_ha_per_bohr": float(resolution["noise"]),
            "length_bohr": float(resolution["length"]),
        },
        "spectral": grouped,
        "ipi": ipi_rows,
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n")
    return grouped


def main(path, samples):
    problem = stark_werner_fh2()
    resolution = _resolution(problem)
    spectral = []
    for _sample in range(int(samples)):
        for temperature in TEMPERATURES:
            spectral.append(_spectral(problem, temperature))
            _write(path, samples, resolution, spectral, [])
    first = {}
    for row in spectral:
        first.setdefault(row["temperature_K"], row)
    work = Path(path).resolve().parent / "ipi-fh2"
    ipi_rows = []
    for temperature in TEMPERATURES:
        budget = int(first[float(temperature)]["gradients"])
        ipi_rows.append(_ipi(problem, temperature, budget, resolution, work))
        _write(path, samples, resolution, spectral, ipi_rows)
    grouped = _write(path, samples, resolution, spectral, ipi_rows)
    failed = [row for row in grouped if not row["success"]]
    if failed:
        raise SystemExit("spectral row did not converge: " + ", ".join(str(row["temperature_K"]) for row in failed))


if __name__ == "__main__":
    samples = 1
    args = sys.argv[1:]
    if "--samples" in args:
        slot = args.index("--samples")
        samples = int(args[slot + 1])
        del args[slot:slot + 2]
    main(args[0], samples)
