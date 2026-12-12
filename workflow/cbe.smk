CBE_SOURCES = ["scripts/si/pes/pot/ch52008.f", "scripts/si/pes/pot/utility.f",
               "scripts/si/pes/cbe_batch.f90"]
CBE_LIB = "build/pes/libcbe.so"
CBE_CASES = "records/data/records/cbe-checks"
PARITY_INPUT = CBE_CASES + "/parity/data"
PARITY_PATHS = [PARITY_INPUT + f"/cbe{t}-{n}.npz" for t, n in [(330, 64), (338, 64), (338, 128), (340, 128)]]


rule cbe:
    """Recompute the H + CH4 factors and half-period responses on the CBE surface."""
    input:
        "results/checks/cbe.json", "results/checks/half-shift.json",
        "results/checks/half-shift-coarse.json", "results/checks/acquisition.txt"


rule surface:
    input:
        CBE_SOURCES
    output:
        CBE_LIB
    shell:
        "x86_64-conda-linux-gnu-gfortran -O3 -std=legacy -fPIC -shared {input:q} -o {output:q}"


rule methane:
    input:
        "workflow/methane.py", "workflow/audit.py", CBE_LIB, "build/verified.json",
        [str(p) for p in sorted(Path("scripts/si/src").glob("*.py"))]
    output:
        "results/checks/cbe.json"
    shell:
        PY + "{input[0]:q} {output:q}"


rule half_shift:
    input:
        code="scripts/cbe/signed_half_shift.py",
        oracle="scripts/si/src/pes_cbe.py",
        library=CBE_LIB,
        static=PARITY_INPUT + "/cbe-ts-jet-0.125.npz",
        paths=PARITY_PATHS,
        checked="build/verified.json"
    output:
        "results/checks/half-shift.json"
    shell:
        PY + "{input.code:q} {input.paths:q} --oracle {input.oracle:q} --lib {input.library:q} "
        "--static {input.static:q} --step 1e-5 --output {output:q}"


rule half_shift_coarse:
    input:
        code="scripts/cbe/signed_half_shift.py",
        oracle="scripts/si/src/pes_cbe.py",
        library=CBE_LIB,
        paths=[PARITY_PATHS[i] for i in (0, 2, 3)],
        checked="build/verified.json"
    output:
        "results/checks/half-shift-coarse.json"
    shell:
        PY + "{input.code:q} {input.paths:q} --oracle {input.oracle:q} --lib {input.library:q} "
        "--step 2e-5 --output {output:q}"


rule acquisition:
    input:
        "scripts/cbe/quadratic_observation.py"
    output:
        "results/checks/acquisition.txt"
    shell:
        PY + "{input:q} > {output:q}"


rule response:
    input:
        "workflow/response.py", "workflow/energy.py", "workflow/audit.py", "build/verified.json",
        "results/checks/cbe.json", "results/checks/half-shift.json",
        "results/checks/half-shift-coarse.json", "results/checks/acquisition.txt"
    output:
        PRODUCTS["response"]
    shell:
        PY + "{input[0]:q}"


rule response_plots:
    input:
        "scripts/model_figures.py", "scripts/illustrate.py", "results/csv/cbe-rate-ratios.csv",
        "results/checks/half-shift.json", COMMON
    output:
        PRODUCTS["response_figures"]
    shell:
        PY + "{input[0]:q}"
