"""Fail the kit if a live credential needle appears in any file."""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
NEEDLE_TOKEN = "ghs" + "_"
NEEDLE_HDR = "x-access-token" + ":"
ALLOWED_HDR = NEEDLE_HDR + "REDACTED"

CARGO_TARGETS = (
    pathlib.Path("target"),
    pathlib.Path(".pixi"),
    pathlib.Path(".git"),
    pathlib.Path("Software/spectral-instanton/crates/spectral-instanton/target"),
    pathlib.Path("Software/spectral-instanton/crates/generic-pes-rate/target"),
)


def skip_path(rel: pathlib.Path) -> bool:
    return any(rel == target or target in rel.parents for target in CARGO_TARGETS)


def main():
    bad = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if skip_path(rel):
            continue
        text = path.read_bytes().decode("latin1")
        if NEEDLE_TOKEN in text:
            bad.append(f"{rel}: token")
        stripped = text.replace(ALLOWED_HDR, "")
        if NEEDLE_HDR in stripped:
            bad.append(f"{rel}: header")
    if bad:
        print("FAIL leak scan")
        for line in bad:
            print(line)
        return 1
    print("PASS leak scan")
    return 0


if __name__ == "__main__":
    sys.exit(main())
