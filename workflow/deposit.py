"""Package the numerical release from its checked inventories."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

from records import manifest, verify
from software import check as verify_software


CONFIG = json.loads(Path("config/release.json").read_text())
PREFIX = CONFIG["name"] + "-" + CONFIG["version"]
STAMP = 1767225600
WORKFLOW = "config/workflow.sha256"


def validate_name(name):
    path = Path(name)
    if (path.is_absolute() or path.as_posix() != name or not path.name
            or ".." in path.parts or "\\" in name or "\n" in name or "\r" in name
            or any(p.startswith(".") and p != ".gitignore" for p in path.parts)
            or path.suffix.lower() in {".tex", ".bib", ".bbl", ".so", ".a", ".o",
                                       ".sh", ".exe", ".zip", ".gz"}
            or any(s in name.lower() for s in ("cover-letter", "reviewers.org",
                                               "arxiv_submit", "credentials", "submission/"))):
        raise ValueError(f"unapproved deposit path {name!r}")
    if path.suffix.lower() == ".pdf" and not name.startswith(
            ("records/inputs/borane/", "results/figures/")):
        raise ValueError(f"unapproved document {name}")
    return path


def inventory():
    workflow = manifest(WORKFLOW)
    materials = {WORKFLOW: None, **workflow}
    datasets = manifest()
    solvers = manifest("config/software.sha256")
    verify(datasets)
    verify_software(solvers)
    for folder, entries in [("records", datasets), ("Software", solvers)]:
        for name, digest in entries.items():
            materials[f"{folder}/{name}"] = digest
    products = json.loads(Path("config/products.json").read_text())
    for name in [p for group in products.values() for p in group] + CONFIG["additional_checks"]:
        if name.endswith(".tex"):
            continue
        if not name.startswith(("results/csv/", "results/checks/", "results/figures/")):
            raise ValueError(f"unexpected product {name}")
        materials[name] = None
    return dict(sorted(materials.items()))


def read_checked(name, expected):
    path = validate_name(name)
    if not path.is_file():
        raise ValueError(f"missing release file {path}")
    if path.parts[0] == "records":
        root = Path("records").resolve()
    elif path.parts[0] == "Software":
        root = Path("Software").resolve()
    else:
        root = Path.cwd().resolve()
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"outside release tree {path}")
    data = path.read_bytes()
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"checksum mismatch for {path}")
    return data


def write_member(archive, name, data):
    entry = tarfile.TarInfo(f"{PREFIX}/{name}")
    entry.mtime = STAMP
    entry.size = len(data)
    entry.mode = 0o755 if name.endswith(".py") and data.startswith(b"#!") else 0o644
    archive.addfile(entry, io.BytesIO(data))


def package(target):
    members = inventory()
    checksums = {}
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as stream:
        with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=STAMP) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as archive:
                for name, expected in members.items():
                    data = read_checked(name, expected)
                    checksums[name] = hashlib.sha256(data).hexdigest()
                    write_member(archive, name, data)
                listing = "".join(f"{h}  {n}\n" for n, h in checksums.items())
                write_member(archive, "SHA256SUMS", listing.encode())
    validate(target, checksums)
    print(f"Checked {len(checksums)} payload files in {target}")


def validate(target, checksums):
    seen = set()
    with tarfile.open(target, mode="r|gz") as archive:
        for member in archive:
            name = member.name.removeprefix(PREFIX + "/")
            validate_name(name)
            if name == member.name or not member.isfile() or name in seen:
                raise ValueError(f"invalid member {member.name}")
            data = archive.extractfile(member).read()
            if name == "SHA256SUMS":
                expected = "".join(f"{h}  {n}\n" for n, h in sorted(checksums.items()))
                if data != expected.encode():
                    raise ValueError("archive checksum list changed")
            elif hashlib.sha256(data).hexdigest() != checksums.get(name):
                raise ValueError(f"archive mismatch for {name}")
            seen.add(name)
    if seen != set(checksums) | {"SHA256SUMS"}:
        raise ValueError("missing payload members")


if __name__ == "__main__":
    package(Path(sys.argv[1]))
