"""Write data/records/cbe-jet-ring.json from the si-cbe-ring outputs.

    python3 scripts/si/src/ingest_cbe_ring.py JOB_LOG RUN_DIR

JOB_LOG is the Slurm output, whose `# commit=` and `# host=` lines name the
crate commit and the node. RUN_DIR holds ring-{300,150}-{recordbeta,crate}.jsonl.
The record-beta ladders run at the inverse temperatures of
data/h2h-analytic.json, so their bracket is the H + CH4 reference that every
other H + CH4 record is scored against. The crate-beta ladders run at the
crate's Boltzmann constant and are kept beside them.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "data" / "records" / "cbe-jet-ring.json"


def header_lines(log):
    found = {}
    for line in Path(log).read_text().splitlines():
        if line.startswith("# commit="):
            found["commit"] = line.split("=", 1)[1].strip()
        if line.startswith("# host="):
            parts = dict(p.split("=", 1) for p in line[2:].split())
            found["node_cpus"] = int(parts["cpus"])
    return found


def ladder(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    head = [r for r in rows if r["kind"] == "header"]
    rungs = [r for r in rows if r["kind"] == "rung"]
    bracket = [r for r in rows if r["kind"] == "bracket"]
    assert len(head) == 1 and len(bracket) == 1, path
    assert all(r["negative_even"] == 1 and r["negative_odd"] == 0 for r in rungs), path
    beads = [r["N"] for r in rungs]
    assert all(b == 2 * a for a, b in zip(beads, beads[1:])), path
    for r in rungs:
        r.pop("kind")
    head = head[0]
    head.pop("kind")
    bracket = bracket[0]
    bracket.pop("kind")
    assert "refused" not in bracket, (path, bracket)
    return {
        "header": head,
        "rungs": rungs,
        "bracket": bracket,
        "source_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
    }


def main():
    log, run = sys.argv[1], Path(sys.argv[2])
    analytic = json.loads((REPO / "data" / "h2h-analytic.json").read_text())
    out = {
        "producer": "si-cbe-ring (crates/spectral-instanton/src/cbe_ring.rs)",
        "hessian": "cbe_jet forward-mode products of the analytic NDER=1 gradient, no step",
        "partition": "Snellius genoa",
        **header_lines(log),
        "reference": {},
        "record_beta": {},
        "crate_beta": {},
    }
    for T in ("300", "150"):
        rec = ladder(run / f"ring-{T}-recordbeta.jsonl")
        assert rec["header"]["beta"] == analytic["cases"][T]["beta"], T
        out["record_beta"][T] = rec
        out["crate_beta"][T] = ladder(run / f"ring-{T}-crate.jsonl")
        b = rec["bracket"]
        out["reference"][T] = {
            "beta": rec["header"]["beta"],
            "kappa_low": b["kappa_low"],
            "kappa_high": b["kappa_high"],
            "kappa_mid": b["kappa_mid"],
            "log_kappa_mid": math.log(b["kappa_mid"]),
            "relative_half_width": b["relative_half_width"],
            "finest_beads": rec["rungs"][-1]["N"],
        }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", OUT.relative_to(REPO))


if __name__ == "__main__":
    main()
