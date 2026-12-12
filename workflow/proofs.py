"""Rebuild the Lean library and audit the axiom dependencies of each declaration."""

import json
from pathlib import Path
import re
import subprocess


ROOT = Path("lean")
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}


def lake(*args, capture=False):
    return subprocess.run(
        ["lake", *args], cwd=ROOT, check=True, text=True, stdout=subprocess.PIPE if capture else None
    ).stdout


def inventory():
    names = set()
    modules = set()
    for path in sorted(ROOT.glob("InstantonAction/*.lean")) + [ROOT / "InstantonAction.lean"]:
        text = path.read_text()
        if re.search(r"\b(?:sorry|admit|axiom|native_decide)\b", text):
            raise ValueError(f"{path} contains an unchecked declaration or tactic")
        names.update(re.findall(r"^(?:lemma|theorem)\s+(\S+)", text, re.M))
        modules.update(re.findall(r"^import\s+(Mathlib\.\S+)", text, re.M))
    checks = re.findall(r"^#print axioms\s+(\S+)", (ROOT / "scripts/PrintAxioms.lean").read_text(), re.M)
    if not names or len(checks) != len(names) or set(checks) != names:
        raise ValueError(f"Check the declaration inventory: {names ^ set(checks)}")
    return names, sorted(modules)


def audit(text, names):
    report = {}
    for name in sorted(names):
        prefix = rf"^'{re.escape(name)}' "
        match = re.search(prefix + r"depends on axioms:\s*\[([^\]]*)\]", text, re.M)
        if match:
            axioms = sorted(item.strip() for item in match[1].split(","))
        elif re.search(prefix + r"does not depend on any axioms", text, re.M):
            axioms = []
        else:
            raise ValueError(f"No axiom report for {name}")
        unexpected = set(axioms) - ALLOWED
        if unexpected:
            raise ValueError(f"{name} relies on {unexpected}")
        report[name] = axioms
    return report


def main():
    names, modules = inventory()
    lock = ROOT / "lake-manifest.json"
    manifest = lock.read_bytes()
    version = (ROOT / "lean-toolchain").read_text().strip()
    if "version " + version.split(":v")[1] + "," not in lake("env", "lean", "--version", capture=True):
        raise RuntimeError(f"Install the toolchain {version}")
    lake("exe", "cache", "get", *modules)
    lake("build")
    output = lake("env", "lean", "scripts/PrintAxioms.lean", capture=True)
    if manifest != lock.read_bytes():
        raise ValueError("The package graph differs from the release manifest")
    report = audit(output, names)
    target = Path("results/fresh/proofs.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"toolchain": version, "checked": len(report), "axioms": report},
                                 ensure_ascii=False, indent=2) + "\n")
    print(f"Checked {len(report)} declarations with {version}")


if __name__ == "__main__":
    main()
