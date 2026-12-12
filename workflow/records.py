"""Materialize only the declared numerical records and verify their contents."""
import hashlib
import json
from pathlib import Path
import sys


def manifest(index="config/records.sha256"):
    rows = Path(index).read_text().splitlines()
    entries = {}
    for line in rows:
        digest, name = line.split("  ", 1)
        if (not name or name in entries or Path(name).is_absolute() or ".." in Path(name).parts
                or len(digest) != 64 or set(digest).difference("0123456789abcdef")):
            raise ValueError(f"invalid record path {name!r}")
        entries[name] = digest
    if not entries:
        raise ValueError("empty record inventory")
    return entries


def verify(entries):
    for name, digest in entries.items():
        path = Path("records") / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"missing regular file {path}")
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != digest:
            raise ValueError(f"SHA-256 mismatch for {path}: {actual}, expected {digest}")
    print(f"Verified {len(entries)} input files")


def main(action):
    entries = manifest()
    if action == "fetch":
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id="rgoswami/spectral-instanton-repro", repo_type="dataset",
            revision="v1.0.2", local_dir="records", allow_patterns=list(entries),
        )
        verify(entries)
    elif action == "verify":
        verify(entries)
        stamp = Path("build/verified.json")
        stamp.parent.mkdir(exist_ok=True)
        stamp.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main(sys.argv[1])
