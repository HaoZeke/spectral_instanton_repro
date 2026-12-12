#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "pycapnp==2.2.3",
# ]
# ///
"""Sanitize packed Cap'n Proto benchmark provenance headers:
- Clear internal cluster compute node hostnames (slurmNodelist -> "").
- Replace raw git commit SHAs with canonical release tags (e.g. v0.4.4, qmcpackc-v0.2.1).
"""

from __future__ import annotations

import pathlib
import sys

import capnp

REPO = pathlib.Path(__file__).resolve().parents[1]
SCHEMA_DIR = REPO / "workflow" / "schema"
SCHEMA = capnp.load(str(SCHEMA_DIR / "SpectralBench.capnp"), imports=[str(SCHEMA_DIR)])

REPORT_TYPES = {
    "goswami_factor_multisystem.capnp": ("GoswamiFactorReport", "v0.4.4"),
    "goswami_factor_genoa.capnp": ("GoswamiFactorReport", "v0.4.4"),
    "qmc_mlip_benchmarks.capnp": ("QmcMlipBenchmarkReport", "qmcpackc-v0.2.1"),
    "competitors_h2h.capnp": ("CompetitorBenchmarkReport", "v0.4.4+perf"),
    "genoa_192c_canonical.capnp": ("HpcScalingReport", "v0.4.4"),
    "genoa_192c_lapack.capnp": ("HpcScalingReport", "v0.4.4"),
    "genoa_192c_ldlt.capnp": ("HpcScalingReport", "v0.4.4+perf"),
    "genoa_192c_v044_matched.capnp": ("HpcScalingReport", "v0.4.4"),
    "genoa_mpi_1n.capnp": ("HpcScalingReport", "v0.4.4"),
    "genoa_mpi_2n.capnp": ("HpcScalingReport", "v0.4.4"),
    "genoa_mpi_4n.capnp": ("HpcScalingReport", "v0.4.4"),
    "gpu_a100_scaling.capnp": ("HpcScalingReport", "v0.4.4"),
    "gpu_h100_scaling.capnp": ("HpcScalingReport", "v0.4.4"),
}

# Records rerun after the Snellius campaign carry the crate release they ran
# and a generic label for the machine.
RERUN_TAGS = {
    "competitors_h2h.capnp": "v0.11.0",
}
RERUN_HOSTS = {
    "elja": "cluster-cpu-xeon-gold-6248r",
    "terra": "workstation-ryzen9-9950x",
}


def sanitize_one(path: pathlib.Path, msg_type: str, tag: str) -> None:
    cls = getattr(SCHEMA, msg_type)
    reader = cls.from_bytes_packed(path.read_bytes())
    builder = reader.as_builder()
    prov = builder.provenance
    prov.slurmNodelist = ""
    prov.gitSha = tag
    if prov.hostname and any(
        prov.hostname.startswith(p) for p in ("tcn", "gcn", "int", "fcn", "compute-")
    ):
        prov.hostname = "cluster-gpu" if "gpu" in path.name else "cluster-cpu-genoa"
    if path.parent.name in RERUN_HOSTS:
        prov.hostname = RERUN_HOSTS[path.parent.name]
    if msg_type == "CompetitorBenchmarkReport":
        for entry in builder.entries:
            if entry.code == "i-pi":
                entry.sourceSha256 = "v3.3.1"
            elif entry.code == "dl-find":
                entry.sourceSha256 = "dl-find"
            elif entry.code == "li-instanton":
                entry.sourceSha256 = "rginstanton-v0.3.2"
            elif entry.code == "spectral":
                entry.sourceSha256 = tag
    path.write_bytes(builder.to_bytes_packed())
    check = cls.from_bytes_packed(path.read_bytes())
    print(
        f"Sanitized {path.relative_to(REPO)}: "
        f"host={check.provenance.hostname!r} node={check.provenance.slurmNodelist!r} "
        f"tag={check.provenance.gitSha!r} job={check.provenance.slurmJobId!r}"
    )


def main() -> int:
    for p in sorted((REPO / "benchmarks").rglob("*.capnp")):
        spec = REPORT_TYPES.get(p.name)
        if spec is None:
            continue
        msg_type, tag = spec
        sanitize_one(p, msg_type, RERUN_TAGS.get(p.name, tag) if p.parent.name in RERUN_HOSTS else tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
