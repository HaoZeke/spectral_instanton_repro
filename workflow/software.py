"""Materialize only the tagged files in the release inventory, checking every digest."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from records import manifest

INDEX = Path("config/software.sha256")
RELEASES = json.loads(Path("config/software.json").read_text())
ROOT = Path("Software")


def source(digest, name, objects):
    tag, path = next((tag, name.removeprefix(prefix + "/"))
                     for tag, prefix in RELEASES.items() if name.startswith(prefix + "/"))
    query = f"refs/tags/{tag}:{path}"
    objects.stdin.write((query + "\n").encode())
    objects.stdin.flush()
    header = objects.stdout.readline().split()
    if len(header) != 3 or header[1] != b"blob":
        raise ValueError(f"unavailable tagged source {query}")
    content = objects.stdout.read(int(header[2]))
    if objects.stdout.read(1) != b"\n" or hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"incorrect data for {query}")
    return content


def check(entries):
    for name, digest in entries.items():
        path = ROOT / name
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(ROOT.resolve()) or not resolved.is_file():
            raise ValueError(f"unexpected source path {path}")
        with resolved.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"changed source {path}")
    print(f"Verified {len(entries)} solver files from {len(RELEASES)} tagged releases")


def materialize(entries):
    missing = {name: h for name, h in entries.items() if not (ROOT / name).exists()}
    if not missing:
        return
    repo = os.environ.get("SPECTRAL_GIT", "../spectral-instanton")
    if not Path(repo).is_dir():
        raise FileNotFoundError("Set SPECTRAL_GIT to the solver repository with the release tags")
    command = ["git", "-C", repo, "cat-file", "--batch", "--follow-symlinks"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as objects:
        for name, digest in missing.items():
            content = source(digest, name, objects)
            target = ROOT / name
            if not target.resolve().is_relative_to(ROOT.resolve()):
                raise ValueError(f"invalid solver destination {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(content)
        objects.stdin.close()
        if objects.wait() != 0:
            raise RuntimeError("git cat-file failed")


if __name__ == "__main__":
    entries = manifest(INDEX)
    if sys.argv[1:] == ["fetch"]:
        materialize(entries)
    elif sys.argv[1:] != ["verify"]:
        raise SystemExit("Use fetch or verify")
    check(entries)
