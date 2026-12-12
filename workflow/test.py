"""Run the regression tests against an isolated copy of the experiment layout."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    if not shutil.which("sollya"):
        raise RuntimeError("The reference interval tests require Sollya on PATH")
    with tempfile.TemporaryDirectory(dir="build") as directory:
        root = Path(directory).resolve()
        for folder in ("scripts", "certify", "benchmarks", "data"):
            shutil.copytree(folder, root / folder)
        shutil.copy("Snakefile", root)
        (root / "records").symlink_to(Path("records").resolve(), target_is_directory=True)
        for folder in ("scripts/si/data", "data/records"):
            shutil.copytree(Path("records") / folder, root / folder, dirs_exist_ok=True)
        crate = Path("Software/spectral-instanton/crates/spectral-instanton")
        for part in ("testdata", "tests"):
            shutil.copytree(crate / part, root / crate / part)
        shutil.copy("build/pes/libcbe.so", root / crate / "testdata")
        for lib in ("libcbe.so", "libfh2sw.so"):
            (root / "build/pes").mkdir(parents=True, exist_ok=True)
            shutil.copy(Path("build/pes") / lib, root / "build/pes")
        modules = (root, root / "benchmarks/chirped_hill_adaptive_curvature",
                   root / "scripts", root / "scripts/si/src", root / "certify")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, modules)))
        subprocess.run(
            [sys.executable, "-m", "pytest", "-ra", "scripts", "benchmarks", "certify"],
            cwd=root, env=env, check=True,
        )


if __name__ == "__main__":
    main()
