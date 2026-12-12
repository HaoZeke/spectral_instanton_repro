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


rule numbers:
    input:
        NUMERIC, "CONSTANTS.tsv", "build/verified.json", "results/snellius-nums.tex", COMMON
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


rule borane:
    input:
        validated="build/verified.json",
        illustrations=["records/inputs/borane/" + Path(p).name for p in PRODUCTS["borane"]]
    output:
        PRODUCTS["borane"]
    shell:
        "cp {input.illustrations:q} results/figures/"

include: "workflow/cbe.smk"
