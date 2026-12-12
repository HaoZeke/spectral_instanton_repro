"""i-PI ring-polymer instanton on the documented CH4+H input.

The input is the Vanilla optimization shipped with i-PI 3.3.1. The client
is that tree's ``driver.x -m ch4hcbe``. Temperatures below the example are
reached by cooling a converged instanton, which is the procedure in the
i-PI instanton cookbook. A doubled bead count starts from
``interpolate_instanton``. The rate uses the Hessian i-PI wrote. This module
does not difference the potential.
"""

import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SRC = Path(__file__).resolve().parent

# Comparison budget: a competitor may spend this many times our force count.
FORCE_BUDGET_MULTIPLE = 10

VANILLA = (
    "examples/features/ring_polymer_instanton/rates_multiD_CH4_H/"
    "instanton/Vanilla_optimization"
)
TS_EXAMPLE = "examples/features/ring_polymer_instanton/rates_multiD_CH4_H/TS"
REACTANT = "examples/features/ring_polymer_instanton/rates_multiD_CH4_H/reactant/minization"
PROTON_U = 1.00782503
# i-PI stores one atom in three Cartesian slots. The coupled well uses x and y.
# The third slot is the well's own transverse spring, so the layout is non-singular.
WELL_V0 = 1.0


def ipi_root():
    if "IPI" not in os.environ:
        raise RuntimeError("set IPI to an i-PI 3.3.1 checkout")
    root = Path(os.environ["IPI"]).resolve()
    driver = root / "bin" / "i-pi-driver"
    if not driver.is_file():
        raise RuntimeError(f"the i-PI driver is not built at {driver.name}")
    return root


def _example_text(root):
    path = root / VANILLA / "input.xml"
    text = path.read_text(encoding="utf-8")
    for needle in ("nbeads='20'", ">300<", "localhost", "hessian.dat", "<total_steps>20"):
        if needle not in text:
            raise RuntimeError(f"the Vanilla input no longer contains {needle}")
    return text


def retarget(xml, nbeads, temperature, address):
    """Substitute bead count, temperature and socket name. Tolerances stay."""
    text = xml.replace("nbeads='20'", f"nbeads='{int(nbeads)}'", 1)
    text = text.replace(">300<", f">{temperature}<", 1)
    text = text.replace("localhost", address, 1)
    text = text.replace("ch4h.xyz", "init.xyz")
    if f"nbeads='{int(nbeads)}'" not in text or address not in text:
        raise RuntimeError("the Vanilla input did not take the bead count and the socket")
    return text


def continued_input(xml, nbeads, temperature, address):
    """Same optimizer, with i-PI rebuilding the physical Hessian at the new path."""
    text = retarget(xml, nbeads, temperature, address)
    old = "<hessian mode='file' shape='(18, 18)' >hessian.dat</hessian>"
    if old not in text:
        raise RuntimeError("the Vanilla input has no file Hessian to replace")
    return text.replace(old, "<hessian_init>true</hessian_init>", 1)


def _threads(env):
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    return env


def analytic_step():
    """Central-difference step of the analytic gradient, from the CBE batch source."""
    text = (REPO / "scripts" / "si" / "pes" / "cbe_batch.f90").read_text(encoding="utf-8")
    marker = "parameter :: step = "
    start = text.find(marker)
    if start < 0:
        raise RuntimeError("the CBE batch source has no gradient step")
    start += len(marker)
    end = text.find("\n", start)
    token = text[start:end].strip().rstrip("!").strip()
    if token.endswith("d0") or "d" in token[1:]:
        token = token.replace("d", "e").replace("D", "e")
    return float(token)


def cbe_library():
    path = REPO / "scripts" / "si" / "src" / "libcbe.so"
    if not path.is_file():
        raise RuntimeError("libcbe.so is not built")
    return path


def run_ipi(directory, address, driver_args, timeout_s, client, force_budget=None):
    """One i-PI server and its driver. The socket lives in the work directory.

    `client` is `driver` for the Fortran energy difference, or `analytic`
    for the NDER=1 gradient. The analytic server also differences that
    gradient at the batch source's step when it builds a Hessian.
    """
    root = ipi_root()
    directory = Path(directory).resolve()
    prefix = str(directory / "ipc") + os.sep
    (directory / "ipc").mkdir(parents=True, exist_ok=True)
    env = _threads(os.environ.copy())
    env["PYTHONPATH"] = str(root) + os.pathsep + str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    ipi_log = open(directory / "ipi.out", "w", encoding="utf-8")
    drv_log = open(directory / "driver.out", "w", encoding="utf-8")
    started = time.perf_counter()
    if client == "analytic":
        step = analytic_step()
        (directory / "hessian-step.txt").write_text(f"{step:.16e}\n", encoding="utf-8")
        server_script = directory / "run_server.py"
        server_script.write_text(
            "import runpy\n"
            "import sys\n"
            "import ipi.engine.motion.instanton as instanton\n"
            "import ipi.utils.hesstools as hesstools\n"
            "step = float(open('hessian-step.txt', encoding='utf-8').read())\n"
            "original = hesstools.get_hessian\n"
            "def get_hessian(*args, **kwargs):\n"
            "    kwargs['d'] = step\n"
            "    return original(*args, **kwargs)\n"
            "instanton.get_hessian = get_hessian\n"
            "hesstools.get_hessian = get_hessian\n"
            f"sys.argv = ['i-pi', '-S', {prefix!r}, 'input.xml']\n"
            "runpy.run_path(" + repr(str(root / "bin" / "i-pi")) + ", run_name='__main__')\n",
            encoding="utf-8",
        )
        server_cmd = ["python3", str(server_script)]
    elif client == "driver":
        server_cmd = ["python3", str(root / "bin" / "i-pi"), "-S", prefix, "input.xml"]
    else:
        raise RuntimeError(f"unknown i-PI client {client}")
    server = subprocess.Popen(
        server_cmd,
        cwd=directory,
        env=env,
        stdout=ipi_log,
        stderr=subprocess.STDOUT,
    )
    socket_path = Path(prefix + address)
    deadline = time.perf_counter() + 60
    while server.poll() is None and not socket_path.exists():
        if time.perf_counter() > deadline:
            server.kill()
            raise RuntimeError("i-PI did not open its socket")
        time.sleep(0.05)
    if server.poll() is not None and not socket_path.exists():
        raise RuntimeError("i-PI exited before opening its socket")
    if client == "analytic":
        client_cmd = [
            "python3",
            "-c",
            "import os,sys; sys.path[:0]=os.environ['PYTHONPATH'].split(os.pathsep); "
            "from ipi_documented import serve_analytic; "
            f"serve_analytic({prefix!r}, {address!r}, {str(cbe_library())!r}, 'force.count')",
        ]
    else:
        client_cmd = [str(root / "bin" / "i-pi-driver"), "-u", "-S", prefix, "-a", address, *driver_args]
    client_proc = subprocess.Popen(
        client_cmd,
        cwd=directory,
        env=env,
        stdout=drv_log,
        stderr=subprocess.STDOUT,
    )
    capped = False
    deadline = time.perf_counter() + timeout_s
    code = None
    while server.poll() is None:
        if time.perf_counter() > deadline:
            server.kill()
            client_proc.kill()
            raise RuntimeError(f"i-PI did not finish within {timeout_s} seconds")
        if force_budget is not None and client == "analytic":
            counted = directory / "force.count"
            if counted.is_file():
                text_count = counted.read_text(encoding="utf-8").strip()
                if text_count and int(text_count) > force_budget:
                    capped = True
                    server.terminate()
                    client_proc.terminate()
                    break
        try:
            code = server.wait(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            continue
    if not capped:
        client_proc.wait(timeout=60)
    wall = time.perf_counter() - started
    ipi_log.close()
    drv_log.close()
    text = (directory / "ipi.out").read_text(encoding="utf-8", errors="replace")
    if code != 0 and not capped:
        tail = "\n".join(text.splitlines()[-12:])
        raise RuntimeError(f"i-PI exit {code}\n{tail}")
    counted = directory / "force.count"
    if client == "analytic":
        if not counted.is_file():
            raise RuntimeError("the analytic client did not record its force count")
        forces = int(counted.read_text(encoding="utf-8"))
    else:
        forces = force_count(text, bead_count(directory), coordinate_count(directory))
    return {
        "wall_s": wall,
        "converged": (not capped) and "Geometry optimization converged" in text,
        "capped": capped,
        "log": text,
        "forces": forces,
    }


def serve_analytic(prefix, address, library, count_name):
    """i-PI client. The force is minus the NDER=1 gradient."""
    import sys

    root = ipi_root()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "drivers" / "py"))
    import importlib

    import numpy as np

    driver_mod = importlib.import_module("driver")
    from ipi.pes.dummy import Dummy_driver

    class Analytic(Dummy_driver):
        def __init__(self):
            super().__init__(verbose=False)
            self.calls = 0
            self._eval = _cbe_eval(library)

        def compute_structure(self, cell, pos):
            self.calls += 1
            Path(count_name).write_text(f"{self.calls}\n", encoding="utf-8")
            flat = np.ascontiguousarray(pos, dtype=np.float64).reshape(-1)
            energy, grad = self._eval(flat)
            force = -grad.reshape(pos.shape)
            return energy, force, np.zeros_like(cell), ""

    client = Analytic()
    try:
        driver_mod.run_driver(unix=True, address=address, driver=client, sockets_prefix=prefix)
    finally:
        Path(count_name).write_text(f"{client.calls}\n", encoding="utf-8")


def _cbe_eval(library):
    import ctypes

    lib = ctypes.CDLL(library)
    lib.cbe_init.restype = None
    lib.cbe_eval.restype = None
    lib.cbe_init()

    def evaluate(flat):
        import numpy as np

        n = 1
        x = np.asfortranarray(np.asarray(flat, dtype=np.float64).reshape(18, n))
        energy = np.zeros(n)
        grad = np.zeros((18, n), order="F")
        lib.cbe_eval(
            ctypes.c_int(n),
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            energy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            grad.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(1),
        )
        return float(energy[0]), np.ascontiguousarray(grad[:, 0])

    return evaluate


def bead_count(directory):
    text = (Path(directory) / "input.xml").read_text(encoding="utf-8")
    return bead_count_text(text)


def bead_count_text(text):
    marker = "nbeads='"
    start = text.find(marker)
    if start < 0:
        raise RuntimeError("the input does not set a bead count")
    start += len(marker)
    end = text.find("'", start)
    return int(text[start:end])


def coordinate_count(directory):
    text = (Path(directory) / "init.xyz").read_text(encoding="utf-8")
    first = text.splitlines()[0].strip()
    atoms = int(first)
    if atoms < 1:
        raise RuntimeError("the geometry has no atoms")
    return 3 * atoms


def force_count(log, nbeads, n_coord):
    """Geometry evaluations: one per bead per step, and the central Hessian builds."""
    steps = log.count("Instanton optimization STEP")
    builds = log.count("@get_hessian: Computing hessian: 1 of")
    # Each active coordinate is a central pair, then the mapper is restored.
    per_build = (n_coord * 2 + 1) * nbeads
    return steps * nbeads + builds * per_build


def latest_geometry(directory):
    paths = sorted(
        path
        for path in Path(directory).glob("inst.instanton_*.xyz")
        if "forces" not in path.name and "FINAL" not in path.name
    )
    finals = sorted(
        path
        for path in Path(directory).glob("inst.instanton_FINAL_*.xyz")
        if "forces" not in path.name
    )
    if finals:
        return finals[-1].resolve()
    if paths:
        return paths[-1].resolve()
    raise RuntimeError("i-PI wrote no geometry")


def prepare_run(directory, xml, geometry, hessian=None):
    directory = Path(directory)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    (directory / "input.xml").write_text(xml, encoding="utf-8")
    shutil.copy(geometry, directory / "init.xyz")
    if hessian is not None:
        shutil.copy(hessian, directory / "hessian.dat")


def optimize(directory, address, driver_args, timeout_s, client, force_budget=None):
    first = run_ipi(directory, address, driver_args, timeout_s, client, force_budget)
    if first["converged"] or first["capped"]:
        return first
    geometry = latest_geometry(directory)
    restart = directory / "again"
    prepare_run(restart, (directory / "input.xml").read_text(encoding="utf-8"), geometry)
    remaining = None if force_budget is None else force_budget - first["forces"]
    second = run_ipi(restart, address, driver_args, timeout_s, client, remaining)
    second["forces"] += first["forces"]
    second["wall_s"] += first["wall_s"]
    second["log"] = first["log"] + second["log"]
    second["capped"] = first["capped"] or second["capped"]
    if second["capped"]:
        return second
    if not second["converged"]:
        tail = "\n".join(second["log"].splitlines()[-8:])
        raise RuntimeError(f"i-PI did not meet its tolerances\n{tail}")
    # The converged restart is what the scorer reads. Keep it in the requested directory.
    for name in ("RESTART",):
        source = restart / name
        if source.exists():
            shutil.copy(source, directory / name)
    for path in restart.glob("inst.instanton_FINAL_*"):
        shutil.copy(path, directory / path.name)
    return second


def load_simulation(path):
    root = ipi_root()
    os.environ["PYTHONPATH"] = str(root) + os.pathsep + os.environ.get("PYTHONPATH", "")
    import sys

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from ipi.engine.simulation import Simulation

    return Simulation.load_from_xml(
        open(path, encoding="utf-8"),
        custom_verbosity="quiet",
        request_banner=False,
        read_only=True,
    )


def saddle_reference(work):
    """One-bead instanton on the documented transition-state input."""
    root = ipi_root()
    work = Path(work)
    xml = (root / TS_EXAMPLE / "input.xml").read_text(encoding="utf-8")
    xml = xml.replace("localhost", "saddle")
    xml = xml.replace("init.xyz", "init.xyz")
    prepare_run(work, xml, root / VANILLA / "ch4h.xyz")
    ran = optimize(work, "saddle", ["-m", "ch4hcbe"], 600, "analytic")
    sim = load_simulation(work / "RESTART")
    hessian = np.array(sim.syslist[0].motion.optarrays["hessian"], dtype=np.float64)
    if hessian.size != 18 * 18:
        raise RuntimeError("the saddle Hessian does not have 18 by 18 entries")
    energy = np.array(sim.syslist[0].motion.optarrays["old_u"], dtype=np.float64)
    coords = np.array(sim.syslist[0].motion.beads.q, dtype=np.float64).reshape(-1)
    if energy.size != 1 or coords.size != 18:
        raise RuntimeError("the saddle restart does not describe one CH4+H geometry")
    return {
        "x": coords,
        "energy": float(energy[0]),
        "hessian": hessian.reshape(18, 18),
        "forces": ran["forces"],
        "wall_s": ran["wall_s"],
    }


def score_cbe(restart, temperature, saddle):
    """Ring-polymer ln kappa from the Hessian stored in an i-PI restart."""
    import sys

    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    from ipi.utils.instools import red2comp
    from ipi.utils.units import unit_to_internal
    from bead import kappa_beads
    from pes_cbe import MASSES

    sim = load_simulation(restart)
    q = np.array(sim.syslist[0].motion.beads.q, dtype=np.float64)
    pots = np.array(sim.syslist[0].motion.optarrays["old_u"], dtype=np.float64)
    hess = np.array(sim.syslist[0].motion.optarrays["hessian"], dtype=np.float64)
    n_half = q.shape[0]
    nat = 6
    width = 3 * nat
    half = red2comp(hess, n_half, nat)
    full_q = np.concatenate([q, np.flipud(q)], axis=0)
    n_full = 2 * n_half
    block = width * n_half
    big = np.zeros((block * 2, block * 2))
    big[:block, :block] = half
    for i in range(n_half):
        x = i * width + block
        y = (n_half - 1 - i) * width
        big[x : x + width, x : x + width] = half[y : y + width, y : y + width]
    per_bead = np.zeros((n_full, width, width))
    for i in range(n_full):
        sl = slice(i * width, (i + 1) * width)
        per_bead[i] = big[sl, sl]
    energy = np.concatenate([pots, pots[::-1]])
    beta = 1.0 / (unit_to_internal("temperature", "kelvin", 1.0) * temperature)
    scored = kappa_beads(
        full_q,
        energy,
        per_bead,
        MASSES,
        beta,
        saddle["x"],
        saddle["energy"],
        saddle["hessian"],
        True,
    )
    return {
        "beads": int(n_full),
        "ln_kappa": float(scored["log_kappa"]),
        "negatives": int(scored["n_negative"]),
    }


def interpolate(source_xyz, dest, nbeads):
    root = ipi_root()
    import sys

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from ipi.utils.tools.instanton_interpolation import interpolate_instanton

    source_xyz = Path(source_xyz).resolve()
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    previous = os.getcwd()
    os.chdir(dest)
    try:
        interpolate_instanton(
            chk="None",
            input_geo=str(source_xyz),
            input_hess="None",
            nbeadsNew=int(nbeads),
            manual=True,
        )
    finally:
        os.chdir(previous)
    produced = dest / "new_instanton.xyz"
    if not produced.is_file():
        raise RuntimeError("i-PI interpolation did not write a geometry")
    return produced


def even_power_limit(beads, log_kappa):
    """ln kappa = L + c2/N^2 + c4/N^4 on three full-bead counts."""
    if len(beads) != 3 or len(log_kappa) != 3:
        raise RuntimeError("the even-power limit takes three rungs")
    n = np.asarray(beads, dtype=np.float64)
    y = np.asarray(log_kappa, dtype=np.float64)
    x2 = 1.0 / n**2
    design = np.column_stack([np.ones_like(x2), x2, x2**2])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return float(coef[0])


def deposited_100k():
    import json

    path = REPO / "records" / "data" / "cbe_curve_inf.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    point = next(item for item in document["points"] if item["T"] == 100.0)
    return point


def cooling_temperatures(target_k):
    """The documented 300 K example, then the deposited temperatures down to `target_k`."""
    labels = (300, 200, 150, 100, 50)
    ladder = (300.0, 200.0, 150.0, 100.0, 50.0)
    label = int(target_k)
    if label not in labels:
        raise RuntimeError(f"{label} K is outside the cooling schedule")
    return [value for value, name in zip(ladder, labels) if name >= label]


def cbe_at_temperature(work, temperature, half_beads, saddle, timeout_s, force_budget=None):
    """Cool from the Vanilla example, then optimize `half_beads` at `temperature`."""
    root = ipi_root()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    xml = _example_text(root)
    example_xyz = root / VANILLA / "ch4h.xyz"
    example_hess = root / VANILLA / "hessian.dat"
    schedule = cooling_temperatures(temperature)
    geometry = example_xyz
    hessian = example_hess
    spent = 0
    wall = 0.0
    example_half = bead_count_text(xml)
    used = example_half
    for index, current in enumerate(schedule):
        half = example_half if index == 0 else half_beads
        used = half
        dest = work / f"cool-{int(current)}"
        address = f"c{int(current)}"
        if index == 0:
            prepare_run(dest, retarget(xml, half, int(current), address), geometry, hessian)
        else:
            produced = interpolate(geometry, work / f"seed-{int(current)}", half)
            prepare_run(dest, continued_input(xml, half, int(current), address), produced)
        ran = optimize(dest, address, ["-m", "ch4hcbe"], timeout_s, "analytic", force_budget if force_budget is None else force_budget - spent)
        if ran["capped"]:
            ran["forces"] += spent
            ran["wall_s"] += wall
            return ran
        spent += ran["forces"]
        wall += ran["wall_s"]
        geometry = latest_geometry(dest)
    scored = score_cbe(work / f"cool-{int(temperature)}" / "RESTART", temperature, saddle)
    if scored["beads"] != 2 * used:
        raise RuntimeError("the cooled ring does not have the requested bead count")
    scored["forces"] = spent
    scored["wall_s"] = wall
    scored["geometry"] = str(geometry)
    return scored


def double_rung(work, temperature, half_beads, geometry, saddle, timeout_s, force_budget=None):
    """One doubled half-ring, started from i-PI's interpolation of `geometry`."""
    root = ipi_root()
    xml = _example_text(root)
    dest = Path(work) / f"n{half_beads}"
    address = f"n{half_beads}"
    produced = interpolate(geometry, Path(work) / f"seed-n{half_beads}", half_beads)
    prepare_run(dest, continued_input(xml, half_beads, int(temperature), address), produced)
    ran = optimize(dest, address, ["-m", "ch4hcbe"], timeout_s, "analytic", force_budget)
    if ran["capped"]:
        return ran
    scored = score_cbe(dest / "RESTART", temperature, saddle)
    if scored["beads"] != 2 * half_beads:
        raise RuntimeError("the doubled ring does not have the requested bead count")
    scored["forces"] = ran["forces"]
    scored["wall_s"] = ran["wall_s"]
    scored["geometry"] = str(latest_geometry(dest))
    return scored


def cbe_ladder(work, temperature, half_beads, timeout_s):
    """Cool to `temperature` at the first half-ring, then double through `half_beads`."""
    work = Path(work)
    saddle = saddle_reference(work / "saddle")
    rows = []
    current = cbe_at_temperature(work, temperature, half_beads[0], saddle, timeout_s)
    current["ln_change"] = None
    rows.append(current)
    print(
        f"full {current['beads']} ln {current['ln_kappa']:.12f} forces {current['forces']} wall {current['wall_s']:.1f}",
        flush=True,
    )
    geometry = current["geometry"]
    for half in half_beads[1:]:
        current = double_rung(work, temperature, half, geometry, saddle, timeout_s)
        current["ln_change"] = abs(current["ln_kappa"] - rows[-1]["ln_kappa"])
        rows.append(current)
        geometry = current["geometry"]
        print(
            f"full {current['beads']} ln {current['ln_kappa']:.12f} forces {current['forces']} wall {current['wall_s']:.1f}",
            flush=True,
        )
    limit = None
    if len(rows) >= 3:
        limit = even_power_limit(
            [row["beads"] for row in rows[-3:]],
            [row["ln_kappa"] for row in rows[-3:]],
        )
    return {
        "temperature": temperature,
        "saddle_energy": saddle["energy"],
        "masses": "i-PI element table on the Vanilla geometry",
        "rows": rows,
        "ln_kappa_limit": limit,
        "deposited": _deposited_view(),
    }


def _deposited_view():
    import math

    point = deposited_100k()
    rung = next(row for row in point["rungs"] if row["N"] == 64)
    return {
        "ln_kappa_n64": rung["log_kappa"],
        "ln_kappa_limit": math.log(point["kappa_inf"]),
        "ln_low": math.log(point["kappa_low"]),
        "ln_high": math.log(point["kappa_high"]),
    }


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--half", type=int, nargs="+", required=True)
    parser.add_argument("--timeout", type=int, required=True)
    args = parser.parse_args()
    work = Path(args.output).resolve().parent / "work"
    report = cbe_ladder(work, args.temperature, args.half, args.timeout)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report) + "\n", encoding="utf-8")
    for row in report["rows"]:
        print(
            f"full {row['beads']} ln {row['ln_kappa']:.12f} forces {row['forces']} wall {row['wall_s']:.1f}",
            flush=True,
        )
    if report["ln_kappa_limit"] is not None:
        print(f"limit {report['ln_kappa_limit']:.14f}", flush=True)


if __name__ == "__main__":
    main()
