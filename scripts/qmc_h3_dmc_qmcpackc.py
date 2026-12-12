#!/usr/bin/env python3
"""All-electron aug-cc-pVTZ H + H2 -> H2 + H diffusion Monte Carlo campaign
driven through OmniPotentRPC/qmcpackc (libqmcpackc.so) with warmup-stripped
<mcwalkerset> continuation, MSER equilibration, and Flyvbjerg-Petersen blocking.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from pyscf import cc, dft, gto, scf

HA_TO_KCAL = 627.5094740631

# Saddle-optimized all-electron B-spline Jastrow coefficients (H3/aug-cc-pVTZ)
DEFAULT_J_COEFS = {
    "uu": "0.2952737341 0.296066916 0.1876775475 0.1198963697 0.06915111602 0.03742184942 0.01483785008 0.0003679359253",
    "ud": "0.8950964434 0.6363527027 0.4361773537 0.2880113758 0.1778994273 0.09517876846 0.03764579461 0.002194464936",
    "eH": "-0.2430948741 -0.2230198598 -0.1922675719 -0.137327484 -0.09158405215 -0.04147395586 0.005416273251 0.01826727738",
}

DESIGN_POINTS = [
    ("reactant_eq",      14.00, 1.401, 180.0),
    ("reactant_stretch", 14.00, 1.550, 180.0),
    ("reactant_comp",    14.00, 1.260, 180.0),
    ("saddle",            1.757, 1.757, 180.0),
    ("sym_tight",         1.600, 1.600, 180.0),
    ("sym_loose",         1.920, 1.920, 180.0),
    ("asym_1",            1.580, 1.980, 180.0),
    ("asym_2",            1.480, 2.250, 180.0),
    ("asym_3",            1.430, 2.600, 180.0),
    ("asym_4",            1.410, 3.150, 180.0),
    ("asym_5",            1.403, 4.000, 180.0),
    ("corner_1",          1.660, 1.880, 180.0),
    ("corner_2",          1.520, 2.080, 180.0),
    ("corner_3",          1.620, 2.350, 180.0),
    ("bend_15",           1.757, 1.757, 165.0),
    ("bend_30",           1.757, 1.757, 150.0),
    ("bend_asym",         1.520, 2.200, 165.0),
]


def h3_coords_bohr(r1: float, r2: float, theta_rad: float = math.pi) -> np.ndarray:
    phi = math.pi - theta_rad
    return np.array(
        [[0.0, 0.0, -r1], [0.0, 0.0, 0.0], [r2 * math.sin(phi), 0.0, r2 * math.cos(phi)]],
        dtype=float,
    )


def build_mol(coords_bohr: np.ndarray, basis: str = "aug-cc-pvtz"):
    return gto.M(atom=[("H", tuple(p)) for p in coords_bohr], basis=basis, spin=1, unit="Bohr", verbose=0)


def eval_pbe0(coords_bohr: np.ndarray, savetoqmcpack, save_h5_path: Path | None = None):
    mol = build_mol(coords_bohr)
    mf = dft.UKS(mol)
    mf.xc = "PBE0"
    mf.conv_tol = 1e-10
    mf.run()
    g = mf.nuc_grad_method().kernel()
    if save_h5_path is not None:
        cwd = os.getcwd()
        os.chdir(save_h5_path.parent)
        savetoqmcpack(mol, mf, title=save_h5_path.stem)
        os.chdir(cwd)
    return float(mf.e_tot), np.asarray(g, dtype=float), mol.nao


def eval_ccsdt(coords_bohr: np.ndarray):
    mol = build_mol(coords_bohr)
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-10
    mf.run()
    mycc = cc.UCCSD(mf).run()
    return float(mycc.e_tot + mycc.ccsd_t()), float(mf.e_tot)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qmcpack-bin", required=True, help="Path to qmcpack executable")
    ap.add_argument("--libqmcpackc", required=True, help="Path to libqmcpackc.so")
    ap.add_argument("--schema-dir", required=True, help="Path to qmcpackc Cap'n Proto schema dir")
    ap.add_argument("--qmcpackc-py", required=True, help="Path to qmcpackc python/ dir")
    ap.add_argument("--qmctools-dir", required=True, help="Path to QMCPACK QMCTools dir with PyscfToQmcpack.py")
    ap.add_argument("--work-dir", required=True, help="Working directory for orbitals, XML templates, and checkpoints")
    ap.add_argument("--out-json", required=True, help="Output JSON record path")
    ap.add_argument("--jopt-xml", default="", help="Optional QMCPACK *.opt.xml Jastrow override")
    ap.add_argument("--walkers", type=int, default=512)
    ap.add_argument("--timestep", type=float, default=0.005)
    ap.add_argument("--blocks-per-section", type=int, default=80)
    ap.add_argument("--max-blocks", type=int, default=160)
    ap.add_argument("--target-uncertainty", type=float, default=0.00045)
    args = ap.parse_args()

    sys.path.insert(0, args.qmctools_dir)
    from PyscfToQmcpack import savetoqmcpack  # noqa: E402
    sys.path.insert(0, args.qmcpackc_py)
    from qmcpackc_bridge import QmcpackCSession  # noqa: E402

    work = Path(args.work_dir).resolve()
    orb_dir = work / "orbitals"
    work.mkdir(parents=True, exist_ok=True)
    orb_dir.mkdir(parents=True, exist_ok=True)
    jsonl = work / "h3_qmcpackc_dmc_records.jsonl"

    if args.jopt_xml and Path(args.jopt_xml).is_file():
        opt_tree = ET.parse(args.jopt_xml)
        j_coefs = {c.attrib["id"]: " ".join(c.text.split()) for c in opt_tree.findall(".//coefficients")}
    else:
        j_coefs = dict(DEFAULT_J_COEFS)

    nao = 69
    sys_tmpl = work / "h3_system.xml"
    sys_tmpl.write_text(f"""<?xml version="1.0"?>
<simulation>
  <project id="H3" series="0"><parameter name="driver_version">batched</parameter></project>
  <random seed="42"/>
  <qmcsystem>
    <simulationcell><parameter name="bconds">n n n</parameter></simulationcell>
    <particleset name="ion0" size="@RGPOT_NATOMS@">
      <group name="H"><parameter name="charge">1</parameter><parameter name="valence">1</parameter><parameter name="atomicnumber">1</parameter></group>
      <attrib name="position" datatype="posArray">
@RGPOT_POSITIONS@
      </attrib>
      <attrib name="ionid" datatype="stringArray">@RGPOT_IONIDS@</attrib>
    </particleset>
    <particleset name="e" random="yes" randomsrc="ion0">
      <group name="u" size="2"><parameter name="charge">-1</parameter></group>
      <group name="d" size="1"><parameter name="charge">-1</parameter></group>
    </particleset>
    <wavefunction name="psi0" target="e">
      <sposet_collection type="MolecularOrbital" name="LCAOBSet" source="ion0" transform="yes" cuspCorrection="no" href="@RGPOT_ORBITAL_FILE@">
        <basisset source="ion0" transform="yes"/>
        <sposet basisset="LCAOBSet" name="spo-up" size="2"><occupation mode="ground"/><coefficient size="{nao}" spindataset="0"/></sposet>
        <sposet basisset="LCAOBSet" name="spo-dn" size="1"><occupation mode="ground"/><coefficient size="{nao}" spindataset="1"/></sposet>
      </sposet_collection>
      <determinantset><slaterdeterminant>
        <determinant id="updet" group="u" sposet="spo-up" size="2"/>
        <determinant id="downdet" group="d" sposet="spo-dn" size="1"/>
      </slaterdeterminant></determinantset>
      <jastrow name="J2" type="Two-Body" function="Bspline" print="no">
        <correlation speciesA="u" speciesB="u" size="8" rcut="6.0"><coefficients id="uu" type="Array"> {j_coefs["uu"]} </coefficients></correlation>
        <correlation speciesA="u" speciesB="d" size="8" rcut="6.0"><coefficients id="ud" type="Array"> {j_coefs["ud"]} </coefficients></correlation>
      </jastrow>
      <jastrow name="J1" type="One-Body" function="Bspline" source="ion0" print="no">
        <correlation elementType="H" size="8" rcut="6.0"><coefficients id="eH" type="Array"> {j_coefs["eH"]} </coefficients></correlation>
      </jastrow>
    </wavefunction>
    <hamiltonian name="h0" type="generic" target="e">
      <pairpot name="ElecElec" type="coulomb" source="e" target="e"/>
      <pairpot name="Coulomb" type="coulomb" source="ion0" target="e"/>
      <constant name="IonIon" type="coulomb" source="ion0" target="ion0"/>
    </hamiltonian>
  </qmcsystem>
</simulation>
""")

    sec_tmpl = work / "h3_dmc_section.xml"
    sec_tmpl.write_text("""<!-- @RGPOT_WARMUP_BEGIN@ -->
<qmc method="vmc" move="pbyp">
  <parameter name="total_walkers">@RGPOT_WALKERS@</parameter>
  <parameter name="blocks">20</parameter>
  <parameter name="steps">15</parameter>
  <parameter name="warmupsteps">25</parameter>
  <parameter name="timestep">0.35</parameter>
</qmc>
<!-- @RGPOT_WARMUP_END@ -->
<qmc method="@RGPOT_METHOD@" move="pbyp">
  <parameter name="total_walkers">@RGPOT_WALKERS@</parameter>
  <parameter name="blocks">@RGPOT_BLOCKS@</parameter>
  <parameter name="steps">@RGPOT_STEPS@</parameter>
  <parameter name="warmupsteps">35</parameter>
  <parameter name="timestep">@RGPOT_TIMESTEP@</parameter>
</qmc>
""")

    done = {}
    if jsonl.is_file():
        for line in jsonl.read_text().splitlines():
            if line.strip():
                obj = json.loads(line)
                done[obj["label"]] = obj

    with QmcpackCSession(
        args.libqmcpackc,
        args.schema_dir,
        system_template_path=sys_tmpl,
        section_template_path=sec_tmpl,
        command=[args.qmcpack_bin, "@RGPOT_INPUT@"],
        method="dmc",
        walkers=args.walkers,
        time_step=args.timestep,
        blocks_per_section=args.blocks_per_section,
        steps_per_block=25,
        target_energy_uncertainty=args.target_uncertainty,
        max_blocks=args.max_blocks,
        equilibration_blocks=0,
        energy_unit="hartree",
        work_dir=work / "sessions",
        orbital_file_template=str(orb_dir / "orb_@RGPOT_ORBITAL_KEY@.h5"),
    ) as sess:
        for idx, (label, r1, r2, th_deg) in enumerate(DESIGN_POINTS):
            if label in done:
                print(f"[{idx+1:02d}/{len(DESIGN_POINTS)}] {label:16s} CACHED", flush=True)
                continue
            coords = h3_coords_bohr(r1, r2, math.radians(th_deg))
            h5_path = orb_dir / f"orb_{idx+1}.h5"
            t0 = time.perf_counter()
            e_pbe0, g_pbe0, _ = eval_pbe0(coords, savetoqmcpack, save_h5_path=h5_path)
            t_dft = time.perf_counter() - t0
            e_ccsdt, e_uhf = eval_ccsdt(coords)
            t1 = time.perf_counter()
            est = sess.calculate(
                coords.ravel().tolist(),
                [1, 1, 1],
                length_unit="bohr",
                energy_unit="hartree",
                orbital_key=idx + 1,
            )
            t_qmc = time.perf_counter() - t1
            rec = {
                "idx": idx,
                "label": label,
                "r1_bohr": r1,
                "r2_bohr": r2,
                "theta_deg": th_deg,
                "coords_bohr": coords.tolist(),
                "e_uhf_ha": e_uhf,
                "e_pbe0_ha": e_pbe0,
                "g_pbe0_ha_bohr": g_pbe0.tolist(),
                "e_ccsdt_ha": e_ccsdt,
                "e_dmc_ha": est.energy,
                "sigma_dmc_ha": est.uncertainty,
                "samples_eff": est.samples,
                "blocks": est.blocks,
                "discarded": est.discarded,
                "sections": est.sections,
                "plateau": est.plateau,
                "plateau_level": est.plateau_level,
                "local_energy_variance": est.local_energy_variance,
                "dft_wall_s": t_dft,
                "qmc_wall_s": t_qmc,
                "delta_dmc_pbe0_ha": est.energy - e_pbe0,
            }
            done[label] = rec
            with jsonl.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            print(
                f"[{idx+1:02d}/{len(DESIGN_POINTS)}] {label:16s} "
                f"PBE0={e_pbe0:.6f} CCSD(T)={e_ccsdt:.6f} "
                f"DMC={est.energy:.6f}+/-{est.uncertainty:.6f} Ha "
                f"(sec={est.sections}, blk={est.blocks}, mser={est.discarded}, plat={est.plateau}) "
                f"dE_corr={(est.energy-e_pbe0)*HA_TO_KCAL:+.3f} kcal/mol wall={t_qmc:.1f}s",
                flush=True,
            )

    records = [done[label] for label, *_ in DESIGN_POINTS]
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"j_coefs": j_coefs, "records": records}, indent=2) + "\n")
    ts_r, re_r = done["saddle"], done["reactant_eq"]
    print(
        f"FINAL RAW DMC BARRIER: {(ts_r['e_dmc_ha']-re_r['e_dmc_ha'])*HA_TO_KCAL:.3f} +/- "
        f"{math.hypot(ts_r['sigma_dmc_ha'], re_r['sigma_dmc_ha'])*HA_TO_KCAL:.3f} kcal/mol",
        flush=True,
    )


if __name__ == "__main__":
    main()
