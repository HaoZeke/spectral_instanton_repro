"""Fetch the two Stark–Werner sources, or check a locally supplied copy."""
import hashlib
from pathlib import Path
from urllib.request import urlopen


BASE = "http://www.nhn.ou.edu/~parker/downloads/Potentials_November2017/Triatomic_Potentials/FH2/FH2_SW_PES/src"
DIGESTS = {
    "sw.f": "9686ad68cc965a495e2a514761e55d60b097b66b522c6554fd8552fcacb7b572",
    "prepot.f": "ec550d5841dedcb4e9e0b5e2a4b12440dadbde89622dfbf2e83838a4d44a8829",
}


def main():
    directory = Path("build/pes")
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in DIGESTS.items():
        dest = directory / name
        if dest.exists():
            value = dest.read_bytes()
        else:
            with urlopen(f"{BASE}/{name}", timeout=30) as stream:
                value = stream.read(4 * 1024 * 1024)
        if hashlib.sha256(value).hexdigest() != digest:
            raise ValueError(f"{name} does not match the benchmark source")
        if not dest.exists():
            dest.write_bytes(value)
        print(digest, dest)


if __name__ == "__main__":
    main()
