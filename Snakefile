"""Reproduce the benchmark tables and illustrations with the locked Pixi environment."""
import json
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["SOURCE_DATE_EPOCH"] = "1767225600"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
PYTHON = sys.executable
PY = "uv run --offline --no-project --python {PYTHON:q} python "
MANIFEST = "config/records.sha256"
RECORDS = ["records/" + line.split("  ", 1)[1] for line in Path(MANIFEST).read_text().splitlines()]
PRODUCTS = json.loads(Path("config/products.json").read_text())
PUBLICATION = [path for group in PRODUCTS.values() for path in group]
COMMON = ["pixi.lock", "config/products.json", "scripts/figstyle.py"]
NUMERIC = ["scripts/make_numbers.py", "scripts/si/src/stats.py", "scripts/si/src/spectral.py"]


rule full:
    """Regenerate every reported table and figure and check the analytic solution."""
    input:
        PUBLICATION,
        "results/checks/eckart.json",
        "results/checks/records.json",


rule fetch:
    """Retrieve the tagged record set. Unpacked deposits already contain these files."""
    input:
        "workflow/records.py", MANIFEST
    shell:
        PY + "workflow/records.py fetch"


rule software:
    """Read the selected blobs from a local tagged checkout, or verify an unpacked archive."""
    input:
        "workflow/software.py", "workflow/records.py", "config/software.json",
        "config/software.sha256"
    shell:
        PY + "workflow/software.py fetch"


rule verify_records:
    input:
        "workflow/records.py", MANIFEST, RECORDS
    output:
        "build/verified.json"
    shell:
        PY + "workflow/records.py verify"


rule smoke:
    """Compute a cosine orbit, Hill windows and a bead sequence without a data download."""
    input:
        "results/checks/eckart.json"


rule eckart:
    input:
        "scripts/worked_eckart.py", "scripts/si/src/hoststamp.py", "pixi.lock"
    output:
        "results/checks/worked-eckart.json"
    shell:
        PY + "{input[0]:q}"


rule check_eckart:
    input:
        "workflow/audit.py", "results/checks/worked-eckart.json"
    output:
        "results/checks/eckart.json"
    shell:
        PY + "{input[0]:q} eckart {output:q}"


rule check_records:
    input:
        "workflow/audit.py", "build/verified.json", "results/checks/eckart.json"
    output:
        "results/checks/records.json"
    shell:
        PY + "{input[0]:q} records {output:q}"


rule packed:
    input:
        "scripts/make_snellius_capnp_tables.py", "workflow/schema/SpectralBench.capnp",
        "build/verified.json", COMMON
    output:
        PRODUCTS["packed"]
    shell:
        PY + "{input[0]:q}"


rule check_carry:
    """Verify all 120 derivative measurements and the two independent references."""
    input:
        "workflow/carry.py", "workflow/compiled.py", "workflow/audit.py",
        "workflow/software.py", "workflow/records.py", "config/software.json",
        "scripts/si/call_carry/main.rs", "build/verified.json", "results/checks/records.json"
    output:
        "results/checks/carry.json"
    shell:
        PY + "{input[0]:q} record {output:q}"


rule numbers:
    input:
        NUMERIC, "CONSTANTS.tsv", "build/verified.json", "results/snellius-nums.tex",
        "results/checks/records.json", "results/checks/carry.json", COMMON
    output:
        PRODUCTS["numbers"]
    shell:
        PY + "scripts/make_numbers.py"


rule matched:
    input:
        "scripts/make_h2h_tables.py", "scripts/si/src/references.py",
        "build/verified.json", "results/numbers.tex", NUMERIC, COMMON
    output:
        PRODUCTS["matched"]
    shell:
        PY + "{input[0]:q}"


rule matched_plot:
    input:
        "scripts/make_h2h_figure.py", "results/csv/h2h-matched.csv", COMMON
    output:
        PRODUCTS["matched_plot"]
    shell:
        PY + "{input[0]:q}"


rule plots:
    input:
        "scripts/make_figures.py", "build/verified.json", NUMERIC, COMMON
    output:
        PRODUCTS["plot"]
    shell:
        PY + "{input[0]:q}"


rule molecular_paths:
    input:
        "scripts/molecular_paths.py", "scripts/make_figures.py", "scripts/make_numbers.py",
        "scripts/illustrate.py", "build/verified.json", COMMON,
        "records/data/structures.json", "records/data/orbit-cbe150-k64.npy",
        "records/data/orbit-malo100-k64.npy", "records/data/borane-saddle-mode.json",
        "records/data/borane-mep-continuation.json",
        expand("records/inputs/borane/paths/{name}", name=[
            "reactant.extxyz", "saddle.extxyz", "ring.con", "rate.json", "absolute.json",
            "path_summary.json", "path_cartesian.json", "beads_cartesian.json",
        ])
    output:
        PRODUCTS["molecular_paths"]
    shell:
        PY + "{input[0]:q}"


rule borane:
    input:
        "scripts/borane.py", "scripts/illustrate.py", "build/verified.json", COMMON,
        "records/inputs/borane/borane-saddle-mode.png"
    output:
        PRODUCTS["borane"]
    shell:
        PY + "{input[0]:q}"

include: "workflow/cbe.smk"

rule stark_werner:
    """Check the external surface at its published digests and compile it for the tests."""
    input:
        "workflow/stark_werner.py", "scripts/si/pes/wrap_sw.f90"
    output:
        "build/pes/libfh2sw.so"
    shell:
        PY + "{input[0]:q} && "
        "x86_64-conda-linux-gnu-gfortran -O2 -fPIC -shared -ffixed-line-length-none "
        "-std=legacy build/pes/sw.f build/pes/prepot.f {input[1]:q} -o {output:q}"


rule test:
    """Run the numerical tests, including the two external surface adapters."""
    input:
        "workflow/test.py", "build/verified.json", CBE_LIB, "build/pes/libfh2sw.so",
        "Software/spectral-instanton/crates/spectral-instanton/tests/resurgence_hvp.rs"
    shell:
        PY + "{input[0]:q}"


rule presub11_bench_d_ipi_lean:
    """Repeat the six-cycle memory-lean timing protocol with a supplied i-PI checkout."""
    input:
        script="scripts/si/src/bench_presub11_lean.py",
        surface=CBE_LIB,
        verified="build/verified.json"
    output:
        samples="build/presub11-bench-d-ipi-lean/samples.jsonl",
        summary="build/presub11-bench-d-ipi-lean/summary.json"
    params:
        scratch="build/presub11-bench-d-ipi-lean/scratch"
    shell:
        "mkdir -p {params.scratch:q} && PYTHONPATH=scripts/si/src " + PY +
        "scripts/si/src/bench_presub11_lean.py --ipi-root \"${{IPI:?}}\" "
        "--scratch {params.scratch:q} --samples-output {output.samples:q} "
        "--summary-output {output.summary:q} --core \"${{BENCH_CORE:-0}}\" --cycles 6"


rule joint:
    input:
        "workflow/joint.py", "workflow/audit.py", "scripts/worked_eckart.py",
        "results/checks/worked-eckart.json"
    output:
        PRODUCTS["joint"]
    shell:
        PY + "{input[0]:q}"


rule illustrate:
    input:
        "scripts/illustrate.py", "results/csv/eckart-joint.csv",
        "results/checks/worked-eckart.json", COMMON
    output:
        PRODUCTS["intro"]
    shell:
        PY + "{input[0]:q}"


include: "workflow/hydrogen.smk"
include: "workflow/deposit.smk"


rule call_switches:
    """Build the frozen Rust driver and compare each measured switch profile with the rings."""
    input:
        "workflow/compiled.py", "workflow/audit.py", "workflow/software.py",
        "config/software.sha256", "scripts/si/call_switches/main.rs",
        "results/checks/records.json", SOFTWARE_FILES
    output:
        "results/fresh/call_switches_profile.txt", "results/fresh/call_switches.json"
    threads: 4
    shell:
        "CARGO_BUILD_JOBS={threads} " + PY + "workflow/compiled.py {output:q}"


rule coupled:
    """Compare the archived well at nominal temperature and matched inverse temperature."""
    input:
        "workflow/coupled.py", "workflow/audit.py", "measurements/coupled-beta.json",
        "measurements/coupled-beta-1.100.1.json"
    output:
        PRODUCTS["coupled"]
    shell:
        PY + "{input[0]:q}"


rule coupled_solver:
    """Recompute all four coupled-well comparisons from the tagged solver."""
    input:
        "workflow/coupled.py", "workflow/compiled.py", "workflow/software.py",
        "workflow/audit.py", "measurements/coupled-beta.json", "config/software.sha256",
        SOFTWARE_FILES
    output:
        "results/fresh/coupled-beta.json"
    threads: 4
    shell:
        "CARGO_BUILD_JOBS={threads} " + PY + "{input[0]:q} {output:q}"


rule coupled_control:
    """Repeat the equal-beta comparison with the second compiler."""
    input:
        "workflow/coupled.py", "workflow/compiled.py", "workflow/software.py",
        "workflow/audit.py", "measurements/coupled-beta-1.100.1.json",
        "config/software.sha256", SOFTWARE_FILES
    output:
        "results/fresh/coupled-beta-1.100.1.json"
    threads: 4
    params:
        version=os.environ.get("SPECTRAL_CONTROL_TOOLCHAIN", "1.100.1")
    shell:
        "RUSTUP_TOOLCHAIN={params.version:q} CARGO_BUILD_JOBS={threads} " +
        PY + "{input[0]:q} {output:q} control"


rule jet_rings:
    """Compare two starting orbits and two gradient stops at each inverse temperature."""
    input:
        expand("results/fresh/jet-rings-{trial}.json", trial=["matched", "nominal", "loose"])


rule ring_trial:
    """Converge 100, 150 and 300 K through 16384 beads at fixed beta."""
    wildcard_constraints:
        trial="matched|nominal|loose"
    input:
        "workflow/rings.py", "workflow/compiled.py", "workflow/software.py", "workflow/audit.py",
        "config/software.sha256", "build/verified.json", SOFTWARE_FILES
    output:
        "results/fresh/jet-rings-{trial}.json"
    threads: 16
    shell:
        "CARGO_BUILD_JOBS={threads} " + PY + "{input[0]:q} {output:q} {wildcards.trial:q}"


rule modes:
    """Compare the low Hill eigenvalues to finite differences on the same path."""
    input:
        "scripts/eckart_modes.py", "results/checks/worked-eckart.json", COMMON
    output:
        PRODUCTS["modes"]
    shell:
        PY + "{input[0]:q}"


rule carry_solver:
    """Repeat the ten continuation, interpolation, secant and Hessian configurations."""
    input:
        "workflow/carry.py", "workflow/compiled.py", "workflow/audit.py",
        "workflow/software.py", "workflow/records.py", "config/software.json",
        "config/software.sha256", "scripts/si/call_carry/main.rs",
        "results/checks/records.json", "results/checks/carry.json", SOFTWARE_FILES
    output:
        summary="results/fresh/carry-profile.json", rows="results/fresh/carry-profile.txt"
    threads: 8
    shell:
        "CARGO_BUILD_JOBS={threads} " + PY + "{input[0]:q} repeat {output.summary:q}"


rule corrected_solver:
    """Compare the refined solver and the reference ladders at all three temperatures."""
    input:
        "workflow/refined.py", "workflow/compiled.py", "workflow/audit.py",
        "workflow/software.py", "config/software.json", "config/software.sha256",
        "measurements/jet-rings-matched.json", "scripts/si/call_switches/main.rs",
        "build/verified.json", SOFTWARE_FILES
    output:
        "results/fresh/refined-profile.txt"
    threads: 8
    shell:
        "CARGO_BUILD_JOBS={threads} " + PY + "{input[0]:q} {output:q}"


rule precision:
    """Compare archived and refined solvers with all ring extrapolation endpoints."""
    input:
        "workflow/precision.py", "workflow/refined.py", "workflow/compiled.py",
        "workflow/audit.py", "workflow/rings.py", "workflow/software.py",
        "config/software.json", "scripts/si/call_switches/main.rs", "build/verified.json",
        "measurements/refined-profile.txt",
        expand("measurements/jet-rings-{trial}.json", trial=["matched", "nominal", "loose"])
    output:
        PRODUCTS["precision"]
    shell:
        PY + "{input[0]:q}"


rule proofs:
    """Check all named action lemmata and their transitive Lean axioms."""
    input:
        "workflow/proofs.py", "lean/lakefile.toml", "lean/lake-manifest.json",
        "lean/lean-toolchain", "lean/InstantonAction.lean", "lean/scripts/PrintAxioms.lean",
        sorted(map(str, Path("lean/InstantonAction").glob("*.lean")))
    output:
        "results/fresh/proofs.json"
    threads: 4
    shell:
        "LEAN_NUM_THREADS={threads} MATHLIB_NO_CACHE_ON_UPDATE=1 " + PY + "workflow/proofs.py"


rule certificates:
    """Check action intervals and independent high-precision reference calculations."""
    input:
        "certify/certify_action.py", "certify/certify_gamma2_references.py",
        "config/release.json", "pixi.lock"
    output:
        PRODUCTS["certificates"]
    shell:
        PY + "certify/certify_action.py > {output[0]:q} && " +
        PY + "certify/certify_gamma2_references.py > {output[1]:q}"
