"""Repeat the tagged CBE call counts using the bundled driver and Cargo lockfile."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile

from audit import check, switches
from records import manifest
from software import RELEASES, check as verify_software


PROFILE_TAG = "jcp-2026.1"


def compiler_environment(root, env, task):
    tools = root / "bin"
    tools.mkdir()
    prefix = Path(sys.executable).resolve().parent.parent
    for alias, compiler in (("cc", "gcc"), ("gcc", "gcc"), ("gfortran", "gfortran")):
        executable = prefix / "bin" / ("x86_64-conda-linux-gnu-" + compiler)
        check(executable.is_file(), f"missing locked compiler {executable}")
        (tools / alias).symlink_to(executable)
    env["PATH"] = str(tools) + os.pathsep + env["PATH"]
    env["PYTHON"] = sys.executable
    env["CC"] = str(prefix / "bin/x86_64-conda-linux-gnu-gcc")
    env["FC"] = str(prefix / "bin/x86_64-conda-linux-gnu-gfortran")
    env["AR"] = str(prefix / "bin/x86_64-conda-linux-gnu-ar")
    env["CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER"] = env["CC"]
    env["CMAKE"] = str(prefix / "bin/cmake")
    for var in ("LIBRARY_PATH", "LD_LIBRARY_PATH"):
        env[var] = os.pathsep.join(filter(None, [str(prefix / "lib"), env.get(var)]))
    native = "-L native=" + str(prefix / "lib")
    env["RUSTFLAGS"] = " ".join(filter(None, [env.get("RUSTFLAGS"), native]))
    # Each rule owns its output tree. Network filesystems may not coordinate
    # Cargo's advisory locks between builds of the same crate from different tags.
    base = Path(env.get("CARGO_TARGET_DIR", "build/cargo")).resolve()
    env["CARGO_TARGET_DIR"] = str(base / task)
    return env


def build(root, sources, tag, driver=Path("scripts/si/call_switches/main.rs")):
    """Build the driver as a Cargo example in a private copy of the exact source tag."""
    env = compiler_environment(root, os.environ.copy(), "profile-" + tag)
    prefix = Path(RELEASES[tag])
    for name in sources:
        rel = Path(name)
        if not rel.is_relative_to(prefix):
            continue
        dest = root / "spectral-instanton" / rel.relative_to(prefix)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path("Software") / rel, dest)
    crate = root / "spectral-instanton/crates/spectral-instanton"
    shutil.copyfile(driver, crate / "examples/call_switches.rs")
    command = ["cargo", "build", "--locked", "--release", "--features", "cbe-surface",
               "--example", "call_switches", "--message-format", "json-render-diagnostics"]
    result = subprocess.run(command, env=env, cwd=crate, text=True, stdout=subprocess.PIPE,
                            check=True)
    library, binary = None, None
    for line in result.stdout.splitlines():
        event = json.loads(line)
        if event["reason"] == "build-script-executed":
            library = dict(event["env"]).get("SPECTRAL_INSTANTON_CBE_BUILT", library)
        if (event["reason"] == "compiler-artifact" and event["target"]["name"] == "call_switches"):
            binary = event["executable"]
    check(binary and library, "missing compiled driver or potential")
    return binary, library, crate / "testdata/cbe_saddle_x.f64", env


def profile(tag, temperatures, output, *, driver=Path("scripts/si/call_switches/main.rs"),
            options=("t", "i", "r", "ri")):
    inventory = manifest("config/software.sha256")
    verify_software(inventory)
    with tempfile.TemporaryDirectory(dir="build") as directory:
        binary, library, saddle, env = build(Path(directory).resolve(), inventory, tag, driver)
        env["RAYON_NUM_THREADS"] = "1"
        core = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {core})
        lines = [
            f"solver_tag={tag} core={core}",
            next((line for line in Path("/proc/cpuinfo").read_text().splitlines()
                  if line.startswith("model name")), "model name unknown"),
            subprocess.check_output(["rustc", "--version"], cwd=Path(saddle).parents[1],
                                    text=True, env=env).strip(),
            "libcbe_sha256=" + hashlib.sha256(Path(library).read_bytes()).hexdigest(),
            "driver_sha256=" + hashlib.sha256(driver.read_bytes()).hexdigest(),
        ]
        times = {}
        for repeat in range(1, 4):
            run = subprocess.run([binary, library, saddle, ",".join(temperatures), ",".join(options)], env=env,
                                 text=True, stdout=subprocess.PIPE, check=True)
            rows = [s for s in run.stdout.splitlines() if s.startswith("CALL_SWITCHES ")]
            check(len(rows) == len(options) * len(temperatures), "incomplete switch trial")
            for row in rows:
                lines.append(f"rep={repeat} {row}")
                info = dict(item.split("=", 1) for item in row.split()[1:])
                check("error" not in info, row)
                name = f'{info["T"]}/interp={info["interp"]}/root={info["root"]}'
                if "secant" in info:
                    name += f'/secant={info["secant"]}/carry={info["carry"]}'
                times.setdefault(name, []).append(float(info["wall"]))
    output.write_text("\n".join(lines) + "\n")
    return times


def run(output, summary):
    readings = json.loads(Path("results/checks/records.json").read_text())
    reference = readings["cbe"]
    times = profile(PROFILE_TAG, ["300", "150"], output)
    fresh = switches(reference, output)
    for name, result in fresh.items():
        check(len(times[name]) == 3, name)
        recorded = readings["switches"][name]
        result["median_seconds"] = statistics.median(times[name])
        result["recorded_equivalents"] = recorded["equivalents"]
        result["recorded_relative_error"] = recorded["relative_error"]
        if "root=false" in name:
            check(result["passes"], f"default continuation outside target at {name}")
    summary.write_text(json.dumps(fresh, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
