"""The deposit contains release inputs and numerical products only."""
RELEASE = json.loads(Path("config/release.json").read_text())
PACKAGE = RELEASE["name"] + "-" + RELEASE["version"]
ARCHIVE = f"dist/{PACKAGE}.tar.gz"
WORKFLOW_MANIFEST = "config/workflow.sha256"
WORKFLOW_FILES = [line.split("  ", 1)[1]
                  for line in Path(WORKFLOW_MANIFEST).read_text().splitlines()]
SOFTWARE_FILES = ["Software/" + line.split("  ", 1)[1]
                  for line in Path("config/software.sha256").read_text().splitlines()]


rule archive:
    """Pack all release sources and records together with numerical results."""
    input:
        ARCHIVE, ARCHIVE + ".sha256"


rule deposit:
    input:
        WORKFLOW_MANIFEST, WORKFLOW_FILES, SOFTWARE_FILES, RECORDS,
        PUBLICATION, RELEASE["additional_checks"]
    output:
        payload=ARCHIVE, digest=ARCHIVE + ".sha256"
    params:
        name=PACKAGE + ".tar.gz"
    shell:
        PY + "workflow/deposit.py {output.payload:q} && "
        "cd dist && sha256sum {params.name:q} > {params.name:q}.sha256"


rule test_deposit:
    input:
        "workflow/test_deposit.py", "workflow/deposit.py", "workflow/software.py",
        "workflow/records.py", "config/release.json", "config/software.json"
    shell:
        PY + "-m pytest -q workflow/test_deposit.py"
