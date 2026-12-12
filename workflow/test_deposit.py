"""The archive must reject unlisted, modified and unsafe files."""
import hashlib
import tarfile

import pytest

from deposit import PREFIX, read_checked, validate, validate_name, write_member
from records import manifest


@pytest.mark.parametrize("name", [
    "src/main.tex", "paper.pdf", "submissions/cover-letter.org", "scripts/run.sh",
    "results/../.env", ".git/config", "/etc/passwd", "results//figure.pdf",
    "Software/license/../../file", "records/.hidden", "unsafe\nfile",
    "build/private.zip", "scripts/pes/lib.so", "figures/article.bib",
])
def test_forbidden(name):
    with pytest.raises(ValueError):
        validate_name(name)


def test_manifest_and_digest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    digest = hashlib.sha256(b"example").hexdigest()
    data = tmp_path / "input.txt"
    data.write_bytes(b"example")
    entry = digest + "  input.txt\n"
    index = tmp_path / "source.sha256"
    index.write_text(entry)
    assert manifest(index) == {"input.txt": digest}
    assert read_checked("input.txt", digest) == b"example"
    data.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        read_checked("input.txt", digest)
    index.write_text(entry * 2)
    with pytest.raises(ValueError, match="invalid record path"):
        manifest(index)


@pytest.mark.parametrize("defect", ["unlisted", "missing", "duplicate", "link", "wrong_sum", "ok"])
def test_verify_contents(tmp_path, defect):
    target = tmp_path / "deposit.tar.gz"
    expected = hashlib.sha256(b"abc").hexdigest()
    with tarfile.open(target, "w:gz") as archive:
        if defect != "missing":
            write_member(archive, "data", b"abc")
        if defect == "duplicate":
            write_member(archive, "data", b"abc")
        if defect == "unlisted":
            write_member(archive, "other.dat", b"xyz")
        if defect == "link":
            link = tarfile.TarInfo(f"{PREFIX}/outside")
            link.type = tarfile.SYMTYPE
            link.linkname = "/outside"
            archive.addfile(link)
        value = "0" * 64 if defect == "wrong_sum" else expected
        write_member(archive, "SHA256SUMS", f"{value}  data\n".encode())
    if defect == "ok":
        validate(target, {"data": expected})
    else:
        with pytest.raises(ValueError):
            validate(target, {"data": expected})
