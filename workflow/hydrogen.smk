H3_PROGRAM = "scripts/analyze_qmcpackc_gpridge_instanton.py"
H3_DATA = "records/benchmarks/qmc_h3_diagnostics.json"
H3_GRID = "records/inputs/hydrogen/h3_2d_grid_augccpvtz.json"


rule h3:
    input:
        code=H3_PROGRAM, data=H3_DATA, grid=H3_GRID, checked="build/verified.json"
    output:
        "results/checks/h3-{prior}.json"
    wildcard_constraints:
        prior="recorded|empirical"
    shell:
        PY + "{input.code:q} --dmc-json {input.data:q} --grid-cache {input.grid:q} "
        "--out-json {output:q} --draws 200 --prior {wildcards.prior:q}"


rule hydrogen:
    input:
        "workflow/hydrogen.py", "workflow/audit.py",
        "results/checks/h3-recorded.json", "results/checks/h3-empirical.json", H3_GRID
    output:
        PRODUCTS["hydrogen"]
    shell:
        PY + "{input[0]:q}"


rule hydrogen_grid:
    """Optional electronic-structure recomputation. Requires a wheel for PySCF."""
    input:
        code=H3_PROGRAM, data=H3_DATA, checked="build/verified.json"
    output:
        grid="build/qmc/grid.json", fit="build/qmc/fit.json"
    shell:
        "uv run --no-project --python {PYTHON:q} --with pyscf==2.15.1 --with numpy==2.5.5 "
        "--with scipy==1.18.0 python {input.code:q} --dmc-json {input.data:q} "
        "--grid-cache {output.grid:q} --recompute-grid --out-json {output.fit:q} --draws 200"
