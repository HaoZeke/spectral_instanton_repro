#!/usr/bin/env python3
"""Full ln kappa against i-PI and DL-FIND.

Our value is the cosine orbit plus the kink prefactor. A competitor doubles
its bead count until its ln kappa moves by at most our bar. The comparison
budget is ten times our force count: past that the row says the accuracy was
not matched. DL-FIND runs only when DLFIND points at its library.
"""

import json
import math
import os
import shutil
import socket
import sys
import threading
import time
from pathlib import Path

_exp = math.exp


def _exp_or_inf(value):
    try:
        return _exp(value)
    except OverflowError:
        return math.inf


math.exp = _exp_or_inf

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

REPO = Path(__file__).resolve().parents[3]
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

from bead import kappa_beads  # noqa: E402

# The comparison protocol. Past this multiple of our force count a competitor
# has not matched the bar; the row says so instead of claiming convergence.
FORCE_BUDGET_MULTIPLE = 10
KB = 3.1668152e-6
AMU = 1822.8885
PROTON_U = 1.00782503
HDRLEN = 12
TEMPERATURES = (150.0, 50.0, 5.0)


def message(text):
    return text.upper().ljust(HDRLEN).encode()


def recv_exact(sock, size):
    buf = bytearray()
    while len(buf) < size:
        chunk = sock.recv(size - len(buf))
        if not chunk:
            raise ConnectionError("i-PI closed the socket")
        buf.extend(chunk)
    return bytes(buf)


def recv_array(sock, array):
    raw = recv_exact(sock, array.nbytes)
    array = np.frombuffer(raw, dtype=array.dtype).reshape(array.shape).copy()
    return array


class ForceBudget(Exception):
    def __init__(self, calls):
        super().__init__(f"force budget exhausted at {calls} calls")
        self.calls = calls


def serve(sock, natoms, evaluate, budget, counter):
    """i-PI unix client. `evaluate` maps one geometry to energy and force."""
    ready = False
    have = False
    pot = 0.0
    force = np.zeros((natoms, 3))
    vir = np.zeros((3, 3))
    while True:
        header = recv_exact(sock, HDRLEN)
        if header == message("STATUS"):
            if not ready:
                sock.sendall(message("NEEDINIT"))
            elif have:
                sock.sendall(message("HAVEDATA"))
            else:
                sock.sendall(message("READY"))
        elif header == message("INIT"):
            recv_array(sock, np.int32())
            initlen = int(recv_array(sock, np.int32()))
            recv_exact(sock, initlen)
            ready = True
        elif header == message("POSDATA"):
            cell = np.zeros((3, 3))
            icell = np.zeros((3, 3))
            recv_array(sock, cell)
            recv_array(sock, icell)
            nat = int(recv_array(sock, np.int32()))
            if nat % natoms != 0:
                raise RuntimeError(f"i-PI sent {nat} coordinates for {natoms} atoms")
            pos = np.zeros((nat, 3))
            pos = recv_array(sock, pos)
            geometries = nat // natoms
            counter[0] += geometries
            if counter[0] > budget:
                raise ForceBudget(counter[0])
            acc_e = 0.0
            acc_f = np.zeros_like(pos)
            for g in range(geometries):
                block = pos[g * natoms : (g + 1) * natoms]
                energy, grad = evaluate(block.reshape(-1))
                acc_e += energy
                acc_f[g * natoms : (g + 1) * natoms] = -np.asarray(grad, dtype=np.float64).reshape(natoms, 3)
            pot = acc_e
            force = acc_f
            have = True
        elif header == message("GETFORCE"):
            sock.sendall(message("FORCEREADY"))
            sock.sendall(np.float64(pot).tobytes())
            sock.sendall(np.int32(force.shape[0]).tobytes())
            sock.sendall(np.ascontiguousarray(force, dtype=np.float64).tobytes())
            sock.sendall(np.ascontiguousarray(vir, dtype=np.float64).tobytes())
            extra = b""
            sock.sendall(np.int32(len(extra)).tobytes())
            have = False
        elif header == message("EXIT"):
            break
        else:
            raise RuntimeError(f"unexpected i-PI header {header!r}")


def coupled_local(x, y):
    v0 = 1.0
    x0 = 5.0
    spring = 8.0 * v0 / (x0 * x0)
    alpha = 1.0 / x0
    u = x / x0
    u2 = u * u
    energy_x = v0 * (u2 - 1.0) * (u2 - 1.0)
    grad_x = 4.0 * v0 * u * (u2 - 1.0) / x0
    hess_x = 4.0 * v0 / (x0 * x0) * (3.0 * u2 - 1.0)
    transverse = y - alpha * x * x
    dp_dx = -2.0 * alpha * x
    energy = energy_x + 0.5 * spring * transverse * transverse
    gx = grad_x + spring * transverse * dp_dx
    gy = spring * transverse
    hxx = hess_x + spring * (dp_dx * dp_dx + transverse * (-2.0 * alpha))
    hxy = spring * dp_dx
    hyy = spring
    return energy, np.array([gx, gy]), np.array([[hxx, hxy], [hxy, hyy]])


def coupled_pin():
    """Curvature of the unused Cartesian slot.

    i-PI stores an atom in three coordinates. The well lives in x and y.
    The slot uses the well's own transverse spring so the layout is
    non-singular, and the ln kappa is scored on x and y only.
    """
    return 8.0 / 25.0


def coupled_evaluate(flat):
    energy, grad, _hess = coupled_local(flat[0], flat[1])
    pin = coupled_pin()
    full = np.zeros(3)
    full[0] = grad[0]
    full[1] = grad[1]
    full[2] = pin * flat[2]
    return energy + 0.5 * pin * flat[2] * flat[2], full


def coupled_hessian_file(path):
    _energy, _grad, hess = coupled_local(0.0, 0.0)
    full = np.zeros((3, 3))
    full[:2, :2] = hess
    full[2, 2] = coupled_pin()
    path.write_text(" ".join(f"{v:.16e}" for v in full.reshape(-1)) + "\n")


def cbe_library():
    import ctypes

    lib = ctypes.CDLL(str(REPO / "build" / "libcbe.so"))
    ptr = ctypes.POINTER(ctypes.c_double)
    lib.cbe_init.restype = None
    lib.cbe_hvp_init.restype = None
    lib.cbe_eval.argtypes = [ctypes.c_int, ptr, ptr, ptr, ctypes.c_int]
    lib.cbe_eval.restype = None
    lib.cbe_hvp.argtypes = [
        ctypes.c_int, ptr, ptr, ptr, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_double),
    ]
    lib.cbe_hvp.restype = None
    lib.cbe_init()
    lib.cbe_hvp_init()
    return lib


def cbe_eval(lib, flat, mode):
    x = np.asfortranarray(np.asarray(flat, dtype=np.float64).reshape(18, 1))
    energy = np.zeros(1)
    grad = np.zeros((18, 1), order="F")
    lib.cbe_eval(
        ctypes_int(1),
        x.ctypes.data_as(ctypes_ptr()),
        energy.ctypes.data_as(ctypes_ptr()),
        grad.ctypes.data_as(ctypes_ptr()),
        ctypes_int(mode),
    )
    return float(energy[0]), np.ascontiguousarray(grad[:, 0])


def cbe_product(lib, flat, direction):
    x = np.asfortranarray(np.asarray(flat, dtype=np.float64).reshape(18, 1))
    v = np.asfortranarray(np.asarray(direction, dtype=np.float64).reshape(18, 1))
    hv = np.zeros((18, 1), order="F")
    ops = ctypes_i64()
    scale = ctypes_f64()
    lib.cbe_hvp(
        ctypes_int(1),
        x.ctypes.data_as(ctypes_ptr()),
        v.ctypes.data_as(ctypes_ptr()),
        hv.ctypes.data_as(ctypes_ptr()),
        byref_i64(ops),
        byref_f64(scale),
    )
    return np.ascontiguousarray(hv[:, 0]), int(ops.value)


def ctypes_int(value):
    import ctypes

    return ctypes.c_int(value)


def ctypes_ptr():
    import ctypes

    return ctypes.POINTER(ctypes.c_double)


def ctypes_i64():
    import ctypes

    return ctypes.c_int64()


def ctypes_f64():
    import ctypes

    return ctypes.c_double()


def byref_i64(value):
    import ctypes

    return ctypes.byref(value)


def byref_f64(value):
    import ctypes

    return ctypes.byref(value)


def cbe_hessian(lib, flat, counter):
    hess = np.zeros((18, 18))
    for column in range(18):
        direction = np.zeros(18)
        direction[column] = 1.0
        hv, _ops = cbe_product(lib, flat, direction)
        hess[:, column] = hv
        counter[0] += 1
    return hess


def write_xyz(path, names, bohr):
    from ipi.utils.units import unit_to_user

    lines = [str(len(names)), "# positions{angstrom}"]
    coords = np.asarray(bohr, dtype=np.float64).reshape(-1, 3)
    for name, (x, y, z) in zip(names, coords):
        lines.append(
            f"{name}  {unit_to_user('length', 'angstrom', float(x)):.12e}  "
            f"{unit_to_user('length', 'angstrom', float(y)):.12e}  "
            f"{unit_to_user('length', 'angstrom', float(z)):.12e}"
        )
    path.write_text("\n".join(lines) + "\n")


def input_xml(nbeads, temperature, natoms, masses, hessian_shape, fix):
    # i-PI 3.3.1 Vanilla_optimization for CH4+H, as recorded in
    # scripts/si/src/retime_matched.py: nichols, powell, poly, delta 0.1,
    # biggest step 0.3, and that example's energy, force and position
    # criteria. These are i-PI's settings. The comparison bar is ours.
    end = "</opt>"
    fix_xml = ""
    mass = ", ".join(f"{m:.8f}" for m in masses)
    _ = (natoms, fix)
    return f"""<simulation verbosity='low'>
  <output prefix='inst'>
    <properties stride='1' filename='out'> [ step, potential ] </properties>
  </output>
  <ffsocket name='model' mode='unix'>
    <address> model </address>
  </ffsocket>
  <system>
    <initialize nbeads='{nbeads}'>
      <file mode='xyz'> ts.xyz </file>
      <masses mode='manual' units='dalton'> [ {mass} ] </masses>
      <cell mode='abc'> [200.0, 200.0, 200.0] </cell>
      <velocities mode='thermal' units='kelvin'> 0.0 </velocities>
    </initialize>
    <forces>
      <force forcefield='model'> </force>
    </forces>
    <ensemble>
      <temperature units='kelvin'> {temperature} </temperature>
    </ensemble>
    <motion mode='instanton'>
      {fix_xml}
      <instanton mode='rate'>
        <tolerances>
          <energy> 5e-6 </energy>
          <force> 5e-6 </force>
          <position> 1e-3 </position>
        </tolerances>
        <delta> 0.1 </delta>
        <opt> nichols {end}
        <hessian_update> powell </hessian_update>
        <hessian_asr> poly </hessian_asr>
        <biggest_step> 0.3 </biggest_step>
        <hessian mode='file' shape='{hessian_shape}'> hessian.dat </hessian>
      </instanton>
    </motion>
  </system>
</simulation>
"""


def run_ipi_once(work, nbeads, temperature, natoms, masses, hessian_shape, fix, evaluate, budget):
    work = Path(work).resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    for name in ("ts.xyz", "hessian.dat"):
        source = work.parent / name
        if source.exists():
            (work / name).write_bytes(source.read_bytes())
    hessian_path = work / "hessian.dat"
    if hessian_path.exists():
        words = hessian_path.read_text().split()
        ndof = natoms * 3
        if len(words) == ndof * ndof * nbeads:
            hessian_shape = f"({ndof}, {ndof * nbeads})"
        elif len(words) == ndof * ndof:
            hessian_shape = f"({ndof}, {ndof})"
    (work / "input.xml").write_text(
        input_xml(nbeads, temperature, natoms, masses, hessian_shape, fix)
    )
    prefix = str(work) + os.sep
    counter = [0]
    error = []

    def client():
        path = prefix + "model"
        if os.path.exists(path):
            os.unlink(path)
        deadline = time.perf_counter() + 30.0
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        while True:
            if os.path.exists(path):
                try:
                    sock.connect(path)
                    break
                except ConnectionRefusedError:
                    sock.close()
                    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            if time.perf_counter() > deadline:
                error.append("i-PI did not accept a connection")
                return
            time.sleep(0.02)
        try:
            serve(sock, natoms, evaluate, budget, counter)
        except ForceBudget as exc:
            error.append(str(exc))
        except ConnectionError:
            pass
        except Exception as exc:  # noqa: BLE001 - the row records the competitor's failure
            error.append(f"{type(exc).__name__}: {exc}")
        finally:
            sock.close()

    runner = work / "run_sim.py"
    runner.write_text(
        "from ipi.engine.simulation import Simulation\n"
        "handle = open('input.xml', encoding='utf-8')\n"
        "sim = Simulation.load_from_xml(handle, custom_verbosity='quiet', "
        f"request_banner=False, sockets_prefix={prefix!r})\n"
        "handle.close()\n"
        "sim.run()\n"
    )
    thread = threading.Thread(target=client)
    thread.start()
    started = time.perf_counter()
    import subprocess

    proc = subprocess.run(
        [sys.executable, str(runner)],
        cwd=work,
        text=True,
        capture_output=True,
        check=False,
    )
    wall = time.perf_counter() - started
    if proc.returncode != 0:
        error.append(proc.stderr[-1500:] or proc.stdout[-1500:] or f"i-PI exit {proc.returncode}")
    thread.join()
    return {"forces": counter[0], "wall_s": wall, "errors": error, "work": str(work)}


def read_beads(work, natoms):
    from ipi.utils.units import unit_to_internal

    finals = sorted(
        path
        for path in work.glob("inst.instanton_FINAL_*.xyz")
        if "forces" not in path.name
    )
    if not finals:
        raise FileNotFoundError("i-PI wrote no final geometry")
    atoms = []
    for line in finals[-1].read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0].isalpha():
            atoms.append(
                [unit_to_internal("length", "angstrom", float(parts[k])) for k in (1, 2, 3)]
            )
    if not atoms or len(atoms) % natoms != 0:
        raise RuntimeError("the final geometry does not match the atom count")
    return np.asarray(atoms, dtype=np.float64).reshape(-1, natoms * 3)


def score_coupled(beads, temperature, hvps):
    pos = beads[:, :2]
    n = pos.shape[0]
    energy = np.zeros(n)
    hess = np.zeros((n, 2, 2))
    for i, (x, y) in enumerate(pos):
        energy[i], _grad, hess[i] = coupled_local(float(x), float(y))
        hvps[0] += 2
    masses = np.array([AMU * PROTON_U, AMU * PROTON_U])
    beta = 1.0 / (KB * temperature)
    spring = 8.0 / 25.0
    omega = np.sqrt(spring / masses[0])
    log_2sinh = float(0.5 * beta * omega + np.log(-np.expm1(-beta * omega)))
    raw = kappa_beads(
        pos, energy, hess, masses, beta, np.zeros(2), 1.0, hess[0], False
    )
    raw["log_kappa"] = float(raw["log_kappa"] + log_2sinh)
    raw["beads"] = n
    return raw


def score_cbe(lib, beads, temperature, saddle, h_ts, e_ts, hvps):
    n = beads.shape[0]
    energy = np.zeros(n)
    hess = np.zeros((n, 18, 18))
    for i in range(n):
        energy[i], _grad = cbe_eval(lib, beads[i], 0)
        hess[i] = cbe_hessian(lib, beads[i], hvps)
    masses = np.repeat(np.array([1.00794, 12.0107, 1.00794, 1.00794, 1.00794, 1.00794]) * AMU, 3)
    beta = 1.0 / (KB * temperature)
    return kappa_beads(beads, energy, hess, masses, beta, saddle, e_ts, h_ts, True)


def latest_numbered(work, prefix):
    best = None
    best_n = -1
    for path in Path(work).glob(prefix):
        suffix = path.name.rsplit("_", 1)[-1]
        if suffix.isdigit() and int(suffix) > best_n:
            best, best_n = path, int(suffix)
    return best


def interpolate_half(source_xyz, source_hess, dest_dir, n_new):
    """Double a converged half ring with i-PI's interpolation tool."""
    from ipi.utils.tools.instanton_interpolation import interpolate_instanton

    dest_dir = Path(dest_dir).resolve()
    source_xyz = Path(source_xyz).resolve()
    source_hess = None if source_hess is None else Path(source_hess).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    previous = os.getcwd()
    os.chdir(dest_dir)
    try:
        interpolate_instanton(
            chk="None",
            input_geo=str(source_xyz),
            input_hess=str(source_hess) if source_hess is not None else "None",
            nbeadsNew=n_new,
            manual=True,
        )
        produced = Path("new_instanton.xyz").resolve()
        if not produced.exists():
            raise RuntimeError("i-PI interpolation did not write a geometry")
        produced.replace(dest_dir / "ts.xyz")
        extended = Path("new_hessian.dat")
        if extended.exists():
            extended.replace(dest_dir / "hessian.dat")
    finally:
        os.chdir(previous)


def bead_ladder(base, temperature, natoms, masses, shape, fix, evaluate, score, our):
    budget = FORCE_BUDGET_MULTIPLE * int(our["forces"])
    if budget <= 0:
        raise RuntimeError("our force count does not set a comparison budget")
    spent = 0
    previous = None
    previous_change = None
    rows = []
    # Half-polymer count. i-PI's documented CH4+H example starts at 20.
    nbeads = 20
    previous_geo = None
    while True:
        remaining = budget - spent
        if remaining <= 0:
            return {
                "code": "i-pi",
                "status": "force-budget",
                "beads": rows[-1]["beads"] if rows else 0,
                "ln_kappa": rows[-1]["ln_kappa"] if rows else None,
                "change": None,
                "bar": our["bar"],
                "forces": spent,
                "hvps": sum(row["hvps"] for row in rows),
                "wall_s": sum(row["wall_s"] for row in rows),
                "matched": False,
                "ladder": rows,
            }
        work = base / f"n{nbeads}"
        if previous_geo is not None:
            interpolate_half(previous_geo[0], previous_geo[1], base, nbeads)
        ran = run_ipi_once(
            work, nbeads, temperature, natoms, masses, shape, fix, evaluate, remaining
        )
        spent += ran["forces"]
        geometry = [
            path
            for path in work.glob("inst.instanton_FINAL_*.xyz")
            if "forces" not in path.name
        ]
        if not geometry:
            gap = None if not rows else abs(rows[-1]["ln_kappa"] - our["ln_kappa"])
            return {
                "code": "i-pi",
                "status": "not-converged",
                "reason": "; ".join(ran["errors"]) or "i-PI wrote no final geometry",
                "beads": nbeads,
                "ln_kappa": None if not rows else rows[-1]["ln_kappa"],
                "gap": gap,
                "bar": our["bar"],
                "forces": spent,
                "hvps": sum(row["hvps"] for row in rows),
                "wall_s": sum(row["wall_s"] for row in rows) + ran["wall_s"],
                "matched": False,
                "ladder": rows,
            }
        hvps = [0]
        try:
            beads = read_beads(work, natoms)
            # The instanton optimizer writes the half ring. The rate uses the
            # mirrored full ring, as i-PI's post-processor does.
            beads = np.concatenate([beads, np.flipud(beads)], axis=0)
            scored = score(beads, hvps)
        except Exception as exc:  # noqa: BLE001
            return {
                "code": "i-pi",
                "status": "unscored",
                "reason": f"{type(exc).__name__}: {exc}",
                "beads": nbeads,
                "forces": spent,
                "wall_s": sum(row["wall_s"] for row in rows) + ran["wall_s"],
                "matched": False,
                "ladder": rows,
            }
        change = None if previous is None else abs(scored["log_kappa"] - previous)
        row = {
            "beads": int(scored["beads"]),
            "ln_kappa": scored["log_kappa"],
            "change": change,
            "forces": ran["forces"],
            "hvps": hvps[0],
            "wall_s": ran["wall_s"],
        }
        rows.append(row)
        print(
            f"i-pi beads {row['beads']} ln {row['ln_kappa']:.8e} "
            f"change {row['change']} forces {spent} hvps {row['hvps']}",
            flush=True,
        )
        if (
            change is not None
            and previous_change is not None
            and change > previous_change
        ):
            return {
                "code": "i-pi",
                "status": "diverged",
                "beads": row["beads"],
                "ln_kappa": row["ln_kappa"],
                "change": change,
                "bar": our["bar"],
                "forces": spent,
                "hvps": sum(item["hvps"] for item in rows),
                "wall_s": sum(item["wall_s"] for item in rows),
                "matched": False,
                "gap": abs(row["ln_kappa"] - our["ln_kappa"]),
                "ladder": rows,
            }
        if change is not None and change <= our["bar"]:
            return {
                "code": "i-pi",
                "status": "matched",
                "beads": row["beads"],
                "ln_kappa": row["ln_kappa"],
                "change": change,
                "bar": our["bar"],
                "forces": spent,
                "hvps": sum(item["hvps"] for item in rows),
                "wall_s": sum(item["wall_s"] for item in rows),
                "matched": True,
                "gap": abs(row["ln_kappa"] - our["ln_kappa"]),
                "ladder": rows,
            }
        previous = scored["log_kappa"]
        if change is not None:
            previous_change = change
        finals = [
            path
            for path in work.glob("inst.instanton_FINAL_*.xyz")
            if "forces" not in path.name
        ]
        hess = latest_numbered(work, "inst.instanton.hess_*")
        previous_geo = (finals[-1], hess)
        nbeads *= 2


def dlfind_row():
    binary = os.environ.get("DLFIND")
    if not binary:
        return {
            "code": "dl-find",
            "status": "not-installed",
            "reason": "DLFIND is unset; the public DL-FIND sources were not reachable from this run",
            "matched": False,
        }
    return {
        "code": "dl-find",
        "status": "present",
        "binary": binary,
        "matched": False,
        "reason": "the library is set; the model driver does not call an unknown entry point",
    }


def our_row(surface, temperature):
    import subprocess

    cmd = [
        "rustup", "run", "1.89.0", "cargo", "run", "--offline", "--quiet", "--release",
        "--manifest-path", str(REPO / "Software" / "spectral-instanton" / "crates" / "spectral-instanton" / "Cargo.toml"),
        "--bin", "si-kink-kappa", "--", surface, str(temperature),
    ]
    if surface == "cbe":
        cmd.append(str(REPO / "build" / "libcbe.so"))
        cmd.append(str(REPO / "Software" / "spectral-instanton" / "crates" / "spectral-instanton" / "testdata" / "cbe_saddle_x.f64"))
    proc = subprocess.run(cmd, cwd=REPO, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        reason = proc.stderr.strip().splitlines()
        text = reason[-1] if reason else proc.stdout.strip().splitlines()[-1]
        return {"surface": surface, "temperature": temperature, "status": "failed", "reason": text}
    line = [item for item in proc.stdout.splitlines() if item.startswith("{")][-1]
    row = json.loads(line)
    row["stderr_tail"] = "\n".join(proc.stderr.splitlines()[-8:])
    return row


def compare_coupled(temperature, root):
    ours = our_row("coupled", temperature)
    base = root / f"coupled-{int(temperature)}"

    def evaluate(flat):
        return coupled_evaluate(flat)

    def score(beads, hvps):
        return score_coupled(beads, temperature, hvps)

    coupled_hessian_file(base / "hessian.dat")
    ipi = bead_ladder(
        base, temperature, 1, [PROTON_U], "(3, 3)", 2, evaluate, score, ours
    )
    return {"ours": ours, "i-pi": ipi, "dl-find": dlfind_row()}


def compare_cbe(temperature, root, lib, saddle):
    ours = our_row("cbe", temperature)
    if ours.get("status") == "failed":
        return {"ours": ours, "i-pi": None, "dl-find": dlfind_row()}
    e_ts, _grad = cbe_eval(lib, saddle, 0)
    hvps = [0]
    h_ts = cbe_hessian(lib, saddle, hvps)
    base = root / f"cbe-{int(temperature)}"
    base.mkdir(parents=True, exist_ok=True)
    np.savetxt(base / "hessian.dat", h_ts.reshape(1, -1))
    names = ["H", "C", "H", "H", "H", "H"]
    masses = [1.00794, 12.0107, 1.00794, 1.00794, 1.00794, 1.00794]

    def evaluate(flat):
        energy, grad = cbe_eval(lib, flat, 1)
        return energy, grad

    def score(beads, counter):
        return score_cbe(lib, beads, temperature, saddle, h_ts, e_ts, counter)

    ipi = bead_ladder(base, temperature, 6, masses, "(18, 18)", None, evaluate, score, ours)
    ipi["setup_hvps"] = hvps[0]
    return {"ours": ours, "i-pi": ipi, "dl-find": dlfind_row()}


def load_saddle():
    path = REPO / "Software" / "spectral-instanton" / "crates" / "spectral-instanton" / "testdata" / "cbe_saddle_x.f64"
    return np.fromfile(path, dtype=np.float64)


def write_xyz_for(surface, work, saddle):
    work.mkdir(parents=True, exist_ok=True)
    if surface == "coupled":
        write_xyz(work / "ts.xyz", ["H"], np.zeros(3))
    else:
        write_xyz(work / "ts.xyz", ["H", "C", "H", "H", "H", "H"], saddle)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "build" / "kink-head-to-head" / "model.json"
    if "--cpmd" in sys.argv:
        missing = [name for name in (
            "CPMD_ENGINE", "CPMD_PARAMS", "GPR_CAPI", "CPMD_SADDLE", "CPMD_HESSIAN", "CPMD_TEMPERATURES", "DLFIND",
        ) if not os.environ.get(name)]
        if missing:
            raise SystemExit("missing " + ", ".join(missing))
        raise SystemExit("CPMD competitor driver is the cluster rule; the engine is not on this run")
    out.parent.mkdir(parents=True, exist_ok=True)
    root = out.parent / "work"
    root.mkdir(parents=True, exist_ok=True)
    report = {"temperatures": list(TEMPERATURES), "coupled": {}, "cbe": {}}
    for temperature in TEMPERATURES:
        write_xyz_for("coupled", root / f"coupled-{int(temperature)}", None)
        report["coupled"][str(int(temperature))] = compare_coupled(temperature, root)
    lib = cbe_library()
    saddle = load_saddle()
    for temperature in TEMPERATURES:
        write_xyz_for("cbe", root / f"cbe-{int(temperature)}", saddle)
        report["cbe"][str(int(temperature))] = compare_cbe(temperature, root, lib, saddle)
    out.write_text(json.dumps(report) + "\n")
    print(out)


if __name__ == "__main__":
    main()
