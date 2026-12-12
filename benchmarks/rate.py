"""One timing of `rate` per acceptance system.

Six samples, one process, one core. Each sample is a single call of the
public entry point.
"""
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "scripts" / "si" / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT / "scripts"))

from generic_instanton import rate  # noqa: E402
from spectral import KB_DEFAULT  # noqa: E402
from test_generic_instanton import (  # noqa: E402
    _cbe,
    _eckart_physical,
    _muller_brown,
    _quartic,
)
from algo_surfaces import leps_h2  # noqa: E402
from pes_sw import stark_werner_fh2  # noqa: E402


def _threads():
    os.environ["OMP_NUM_THREADS"] = "1"


class SymmetricEckart:
    repeat = 6
    rounds = 1
    number = 1
    min_run_count = 6
    processes = 1
    warmup_time = 0
    timeout = 300.0

    def time_rate(self):
        _threads()
        prob = _eckart_physical()
        rate(prob["pes"], prob["saddle"], prob["minima"], [450.0, 150.0])


class MullerBrown:
    repeat = 6
    rounds = 1
    number = 1
    min_run_count = 6
    processes = 1
    warmup_time = 0
    timeout = 300.0

    def time_rate(self):
        _threads()
        pes, saddle, minima = _muller_brown(t_c=80.0)
        rate(pes, saddle, minima, [50.0, 30.0])


class QuarticDoubleWell:
    repeat = 6
    rounds = 1
    number = 1
    min_run_count = 6
    processes = 1
    warmup_time = 0
    timeout = 300.0

    def time_rate(self):
        _threads()
        pes, saddle, minima = _quartic()
        rate(pes, saddle, minima, [10000.0])


class CollinearH2:
    repeat = 6
    rounds = 1
    number = 1
    min_run_count = 6
    processes = 1
    warmup_time = 0
    timeout = 300.0

    def time_rate(self):
        _threads()
        prob = leps_h2()
        rate(prob["pes"], prob["saddle"], prob["minima"], [40000.0])


class ColdStarkWerner:
    """F + H2 at 8, 7, 6 and 5 K. Six serial calls, one core.

    The same loop is the Snakemake rule fh2_cold_serial. The median of an
    even sample is the mean of the two central wall times.
    """

    repeat = 6
    rounds = 1
    number = 1
    min_run_count = 6
    processes = 1
    warmup_time = 0
    timeout = 7200.0

    def time_rate(self):
        _threads()
        prob = stark_werner_fh2()
        rate(prob["pes"], prob["saddle"], prob["minima"], [8.0, 7.0, 6.0, 5.0])


class StarkWerner:
    """F + H2 at 70 K. Six serial calls, one core."""

    repeat = 6
    rounds = 1
    number = 1
    min_run_count = 6
    processes = 1
    warmup_time = 0
    timeout = 180.0

    def time_rate(self):
        _threads()
        prob = stark_werner_fh2()
        rate(prob["pes"], prob["saddle"], prob["minima"], [70.0])


class HCH4:
    repeat = 6
    rounds = 1
    number = 1
    min_run_count = 6
    processes = 1
    warmup_time = 0
    timeout = 600.0

    def time_rate(self):
        _threads()
        found = _cbe()
        if found is None:
            return
        pes, saddle, minima = found
        rate(pes, saddle, minima, [400.0])


class SameHostForces:
    """150 K, 100 K, and 75 K, six serial samples, one core.

    The same command is the Snakemake rule same_host_forces. Each sample
    counts every rgpot force, including finite-difference Hessian probes.
    """

    repeat = 6
    rounds = 1
    number = 1
    min_run_count = 6
    processes = 1
    warmup_time = 0
    timeout = 7200.0

    def _same_host(self, method, out_name):
        import subprocess

        _threads()
        binary = ROOT / "Software" / "spectral-instanton" / "crates" / "spectral-instanton" / "target" / "release" / "si-same-host"
        out = ROOT / "build" / out_name
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(
            [
                str(binary),
                "--cbe",
                str(ROOT / "build" / "libcbe.so"),
                "--saddle",
                str(ROOT / "Software" / "spectral-instanton" / "crates" / "spectral-instanton" / "testdata" / "cbe_saddle_x.f64"),
                "--samples",
                "1",
                "--method",
                method,
                "--out",
                str(out),
            ],
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            },
        )

    def time_forces(self):
        self.time_newton()

    def time_newton(self):
        self._same_host("newton", "asv-climb-newton.json")


class HostIpi:
    """Host against i-PI, six serial samples, one process.

    The same command is the Snakemake rule `host_ipi`. One asv repeat is one
    sample; six repeats are the head-to-head. CBE at 150 K and 100 K needs
    ``IPI`` and ``scripts/si/src/libcbe.so``.
    """

    repeat = 6
    rounds = 1
    number = 1
    min_run_count = 6
    processes = 1
    warmup_time = 0
    timeout = 7200.0

    def time_head_to_head(self):
        import subprocess

        _threads()
        out = ROOT / "build" / "host-ipi" / "asv.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(
            [
                sys.executable,
                str(ROOT / "scripts" / "si" / "src" / "host_ipi.py"),
                str(out),
                "--samples",
                "1",
                "--timeout",
                "7200",
                "--temperatures",
                "150",
                "100",
                "--surfaces",
                "cbe",
            ],
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "PYTHONPATH": str(ROOT / "scripts" / "si" / "src"),
            },
        )


class Presub11BenchDIpiLean:
    """Memory-lean i-PI 150 K ladder against spectral, six cycles.

    The full campaign command is the Snakemake rule
    `presub11_bench_d_ipi_lean`. One asv repeat runs one sample via
    `bench_presub11_lean.py --once`. The i-PI arm needs ``IPI`` and
    ``scripts/si/src/libcbe.so``.
    """

    repeat = 6
    rounds = 1
    number = 1
    min_run_count = 6
    processes = 1
    warmup_time = 0
    timeout = 14400.0

    def _run_once(self, arm):
        import subprocess

        _threads()
        out = ROOT / "build" / "presub11-bench-d-ipi-lean"
        scratch = out / "scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        ipi_root = (
            os.environ["IPI"]
            if arm == "ipi"
            else os.environ.get("IPI", str(ROOT))
        )
        subprocess.check_call(
            [
                sys.executable,
                str(ROOT / "scripts" / "si" / "src" / "bench_presub11_lean.py"),
                "--ipi-root",
                ipi_root,
                "--scratch",
                str(scratch),
                "--samples-output",
                str(out / "asv-samples.jsonl"),
                "--summary-output",
                str(out / "asv-summary.json"),
                "--core",
                os.environ.get("BENCH_CORE", "0"),
                "--once",
                arm,
                "--result",
                str(out / f"asv-{arm}.json"),
            ],
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "PYTHONPATH": str(ROOT / "scripts" / "si" / "src"),
            },
        )

    def time_spectral(self):
        self._run_once("spectral")

    def time_ipi_lean(self):
        self._run_once("ipi")


class ColdHybrid:
    """Base host, chirp-cos-1 and the cold hybrid on `--rate`.

    Six serial samples, one process, pinned to one core. The same command
    is the Snakemake rule `cold_hybrid`; the binaries come from
    `cold_hybrid_binaries`. One asv repeat is one sample.
    """

    repeat = 6
    rounds = 1
    number = 1
    min_run_count = 6
    processes = 1
    warmup_time = 0
    timeout = 7200.0

    def time_head_to_head(self):
        import subprocess

        _threads()
        build = ROOT / "build" / "cold-hybrid"
        subprocess.check_call(
            [
                sys.executable,
                str(ROOT / "scripts" / "si" / "src" / "cold_hybrid_bench.py"),
                str(build / "asv.json"),
                "--binary",
                f"base={build / 'si-base'}",
                "--binary",
                f"chirp={build / 'si-chirp'}",
                "--binary",
                f"hybrid={build / 'si-hybrid'}",
                "--inclusive",
                "base",
                "chirp",
                "--cases",
                "cbe:150",
                "cbe:100",
                "cbe:50",
                "proton:150",
                "proton:100",
                "proton:50",
                "--samples",
                "1",
                "--timeout",
                "1800",
                "--jet-cost",
                "29",
                "--cbe-library",
                str(ROOT / "build" / "libcbe.so"),
            ],
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            },
        )


class KinkHeadToHead:
    """Full ln kappa against i-PI, six serial samples, one process.

    The same command is the Snakemake rule `kink_head_to_head`. DL-FIND is
    included when DLFIND is set. The CPMD surface is `kink_head_to_head_cpmd`.
    """

    repeat = 6
    rounds = 1
    number = 1
    min_run_count = 6
    processes = 1
    warmup_time = 0
    timeout = 7200.0

    def time_model(self):
        import subprocess

        _threads()
        out = ROOT / "build" / "kink-head-to-head" / "asv.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(
            [sys.executable, str(ROOT / "scripts" / "si" / "src" / "run_kink_head_to_head.py"), str(out)],
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            },
        )


class MorseIndexProton:
    """Morse index certificate and doubled-grid oracle on the coupled proton well."""

    repeat = 6
    rounds = 1
    number = 1
    min_run_count = 6
    processes = 1
    warmup_time = 0
    timeout = 7200.0

    def setup(self):
        import subprocess

        _threads()
        subprocess.check_call(
            [
                "rustup",
                "run",
                "1.89.0",
                "cargo",
                "build",
                "--offline",
                "--quiet",
                "--release",
                "--manifest-path",
                str(ROOT / "Software" / "spectral-instanton" / "crates" / "spectral-instanton" / "Cargo.toml"),
                "--bin",
                "si-morse-index",
            ],
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
        )

    def time_150k(self):
        import subprocess

        _threads()
        subprocess.check_output(
            [
                str(
                    ROOT
                    / "Software"
                    / "spectral-instanton"
                    / "crates"
                    / "spectral-instanton"
                    / "target"
                    / "release"
                    / "si-morse-index"
                ),
                "--surface",
                "proton",
                "--temperature",
                "150",
                "--samples",
                "6",
            ],
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
        )


class CoupledWellHillPrefactor:
    """Stable-shooting prefactor against its refined-grid oracle."""

    repeat = 6
    rounds = 1
    number = 1
    min_run_count = 6
    processes = 1
    warmup_time = 0
    timeout = 7200.0

    def setup(self):
        orbit = ROOT / "build" / "coupled-hill-orbit.txt"
        orbit.parent.mkdir(parents=True, exist_ok=True)
        _hill_prefactor("solve", orbit)

    def time_production(self):
        _hill_prefactor("production", ROOT / "build" / "coupled-hill-orbit.txt")

    def time_reference(self):
        _hill_prefactor("reference", ROOT / "build" / "coupled-hill-orbit.txt")

    def track_production_products(self):
        return _hill_prefactor_row("production")["products"]

    def track_reference_products(self):
        return _hill_prefactor_row("reference")["products"]

    def track_production_log_det(self):
        return _hill_prefactor_row("production")["log_det"]

    def track_reference_log_det(self):
        return _hill_prefactor_row("reference")["log_det"]


class ExactEckartHeadToHead:
    """Exact transmission against stable and chirped-cold shooting."""

    repeat = 6
    rounds = 1
    number = 1
    min_run_count = 6
    processes = 1
    warmup_time = 0
    timeout = 7200.0

    def time_rates(self):
        import subprocess

        _threads()
        out = ROOT / "build" / "exact-eckart-cold"
        out.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(
            [
                "rustup",
                "run",
                "1.89.0",
                "cargo",
                "run",
                "--offline",
                "--release",
                "--quiet",
                "--manifest-path",
                str(ROOT / "Software" / "spectral-instanton" / "crates" / "spectral-instanton" / "Cargo.toml"),
                "--bin",
                "si-quantum-eckart",
                "--",
                "--samples",
                "6",
                "--temperatures",
                "50,20,10,5",
                "--opacity",
                "12",
                "--crossover",
                "300",
                "--summary-csv",
                str(out / "asv-summary.csv"),
                "--samples-csv",
                str(out / "asv-samples.csv"),
            ],
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            },
        )


def _hill_prefactor(command, orbit):
    import subprocess

    _threads()
    subprocess.check_call(
        [
            "rustup",
            "run",
            "1.89.0",
            "cargo",
            "run",
            "--offline",
            "--quiet",
            "--release",
            "--manifest-path",
            str(ROOT / "Software" / "spectral-instanton" / "crates" / "spectral-instanton" / "Cargo.toml"),
            "--bin",
            "si-prefactor-hill",
            "--",
            command,
            str(orbit),
        ],
        env={
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        },
    )


def _hill_prefactor_row(command):
    import json
    import subprocess

    _threads()
    out = subprocess.check_output(
        [
            "rustup",
            "run",
            "1.89.0",
            "cargo",
            "run",
            "--offline",
            "--quiet",
            "--release",
            "--manifest-path",
            str(ROOT / "Software" / "spectral-instanton" / "crates" / "spectral-instanton" / "Cargo.toml"),
            "--bin",
            "si-prefactor-hill",
            "--",
            command,
            str(ROOT / "build" / "coupled-hill-orbit.txt"),
        ],
        env={
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        },
        text=True,
    )
    return json.loads(out.strip().splitlines()[-1])


# KB_DEFAULT is imported so a missing spectral module fails at discovery.
_ = KB_DEFAULT
