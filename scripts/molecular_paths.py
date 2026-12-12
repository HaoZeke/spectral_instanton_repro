"""Molecular instantons and interatomic distances from the calculated paths."""
import csv
import hashlib
import json
from pathlib import Path
import re

import figstyle
from illustrate import COPPER, INK, SLATE, TEAL, clean, save
from make_figures import BOHR_TO_ANGSTROM, _frame, _path_color, _tilt
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle
import numpy as np


DATA = Path("records/data")
PATHS = Path("records/inputs/borane/paths")
ELEMENTS = "BNHHHHHH"
LENGTHS = ((0, 2), (1, 5), (2, 5))
RADIUS = {"B": .35, "N": .34, "C": .32, "O": .31, "H": .186}
BASE = {"B": "#ee9a9e", "N": "#4278bd", "C": "#586572", "O": "#cd4436", "H": "#f8fafc"}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distance(xyz, a, b):
    return np.linalg.norm(xyz[..., a, :] - xyz[..., b, :], axis=-1)


def stationary(name):
    lines = (PATHS / f"{name}.extxyz").read_text().splitlines()
    atoms = [row.split() for row in lines[2:]]
    if int(lines[0]) != 8 or "".join(row[0] for row in atoms) != ELEMENTS:
        raise ValueError(f"Unexpected atom order in {name}")
    energy = float(re.search(r"\benergy=(\S+)", lines[1])[1])
    return np.array([row[1:4] for row in atoms], dtype=float), energy


def ipi(saddle_hash):
    rate = read(PATHS / "rate.json")
    lines = (PATHS / "ring.con").read_text().splitlines()
    if rate["temperature_K"] != 200 or rate["beads"] != 256 or len(lines) != 128 * 23:
        raise ValueError("Expected the stored half of the 200 K, 256-bead i-PI orbit")
    frames = []
    for bead in range(128):
        block = lines[23*bead:23*(bead+1)]
        info = json.loads(block[1])
        counts = info["evaluation_counts"]
        if (info["con_spec_version"] != 3 or info["units"]["length"] != "angstrom"
                or info["neb_bead"] != bead or info["temperature_K"] != rate["temperature_K"]
                or not counts["optimizer_converged"]
                or counts["input_seed"]["saddle_geometry_sha256"] != saddle_hash
                or [block[i].strip() for i in (9, 12, 15)] != ["B", "N", "H"]
                or block[7].split() != ["1", "1", "6"]):
            raise ValueError(f"Inconsistent i-PI geometry at bead {bead}")
        rows = [block[i].split() for i in (11, 14, *range(17, 23))]
        if [int(row[4]) for row in rows] != list(range(8)):
            raise ValueError("Unexpected i-PI atom order")
        frames.append([row[:3] for row in rows])
    return np.array(frames, dtype=float), rate["temperature_K"]


def line_integral(energy):
    level = read(DATA / "borane-mep-continuation.json")["levels"][-1]
    absolute = read(PATHS / "absolute.json")
    summary = read(PATHS / "path_summary.json")
    key = "target/figure4/native-continuation/level-20/absolute.json"
    if (level["input_sha256"][key] != digest(PATHS / "absolute.json")
            or summary["temperature_K"] != absolute["temperature_K"]
            or any(level[name] != absolute[name]
                   for name in ("beads", "temperature_K", "log10_rate_per_s"))):
        raise ValueError("LI-instanton path and rate refer to different levels")
    np.testing.assert_allclose(energy - summary["energy_eV"], level["depth_eV"],
                               rtol=0, atol=1e-10)
    path = np.array(read(PATHS / "path_cartesian.json")).reshape(10, 8, 3)
    ring = np.array(read(PATHS / "beads_cartesian.json")).reshape(absolute["beads"], 8, 3)
    # Interpolated samples need not include both turning points.
    for pair in LENGTHS:
        a, b = [distance(p, *pair) for p in (path, ring)]
        np.testing.assert_allclose([a.min(), a.max()], [b.min(), b.max()], rtol=0, atol=.001)
    return path, ring, absolute["temperature_K"]


def orbit(key, elements, temperature):
    meta = read(DATA / "structures.json")[key]
    coeff = np.load(DATA / meta["file"], allow_pickle=False)
    if ("".join(meta["symbols"]) != elements or meta["temperature_K"] != temperature
            or coeff.shape != (meta["cosines"], 3 * len(elements))):
        raise ValueError(f"Inconsistent molecular orbit for {key}")
    phases = np.linspace(0, 1, 257)
    path = _frame(coeff, np.pi * phases) * BOHR_TO_ANGSTROM
    np.testing.assert_allclose(path[0].ravel(), coeff.sum(axis=0) * BOHR_TO_ANGSTROM,
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(path[-1].ravel(), (coeff[::2].sum(axis=0) -
                               coeff[1::2].sum(axis=0)) * BOHR_TO_ANGSTROM, rtol=0, atol=1e-12)
    return phases, path


def distances(rows, name, temperature, path, pairs, phases=None):
    if not np.all(np.isfinite(path)):
        raise ValueError(f"Nonfinite coordinates in {name}")
    for a, b in pairs:
        for i, length in enumerate(distance(path, a, b)):
            rows.append((name, temperature, i, "" if phases is None else phases[i],
                         a, b, f"{length:.10f}"))


def sphere(ax, point, element, color=None, radius=None):
    """Vector lighting bands, with the same upper-left light for all atoms."""
    center = point[:2]
    base = np.array(to_rgb(color or BASE[element]))
    radius = radius or RADIUS[element]
    ax.add_patch(Circle(center, radius, facecolor=base*.6, edgecolor="#384a5c", lw=.42))
    for f in np.linspace(.99, .045, 30):
        light = (1-f) * np.array([-.31, .38])
        val = min(1., (1-f) * 2.4)
        rgb = base * (.57 + .43 * val)
        rgb += (1-rgb) * .85 * (1-f)**3
        ax.add_patch(Circle(center + radius * light, radius*f, facecolor=rgb, lw=0))


def stick(ax, a, b, scale, dashed=False, color=SLATE):
    if dashed:
        ax.plot(*np.column_stack((a[:2], b[:2])), color=color, dashes=(2, 1.5),
                lw=.95, zorder=.5)
    else:
        start, end = a[:2], b[:2]
        dx, dy = end - start
        tangent = np.array([-dy, dx])
        if tangent[1] < 0:
            tangent *= -1
        tangent /= max(.001, np.linalg.norm(tangent))
        for fraction, shift, tone in [(1, 0, "#526170"), (.77, .01, "#8293a1"),
                                      (.38, .027, "#bfcdd5")]:
            xy = np.column_stack((start, end)) + shift * tangent[:, None]
            ax.plot(*xy, lw=scale*fraction, color=tone, solid_capstyle="round", zorder=.5)


def window(fig, rect, span):
    ax = fig.add_axes(rect)
    ax.set_xlim(-span/2, span/2)
    height = span * rect[3] * fig.get_figheight() / (rect[2] * fig.get_figwidth())
    ax.set_ylim(-height/2, height/2)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return ax


def view(xyz, forward, up):
    """One orthographic frame for the entire half-orbit."""
    i, j = forward
    k, l = up
    x = xyz[j] - xyz[i]
    x /= np.linalg.norm(x)
    z = np.cross(x, xyz[l] - xyz[k])
    z /= np.linalg.norm(z)
    return np.vstack((x, np.cross(z, x), z))


def atoms(ax, xyz, elements, bonds, size, omit=(), special=None):
    for a, b in bonds:
        stick(ax, xyz[a], xyz[b], size)
    for i in np.argsort(xyz[:, 2]):
        if i not in omit:
            sphere(ax, xyz[i], elements[i], (special or {}).get(i))


def measure(ax, phases, path, pairs, labels, ticks):
    clean(ax)
    ax.grid(axis="y", color="#dce6e6", lw=.45)
    ax.set_xticks([0, .5, 1], ["0", r"$\pi/2$", r"$\pi$"])
    ax.set_xlim(-.025, 1.015)
    ax.set_yticks(ticks, [f"{v:.1f}" for v in ticks])
    ax.set_ylim(ticks[0]-.12, ticks[-1]+.14)
    ax.set_ylabel(r"$r$ ($\mathrm{\AA}$)", labelpad=1.5)
    ax.axvline(.5, color="#aebdc6", lw=.65, ls=":")
    for pair, name, color, ls in zip(pairs, labels, [TEAL, COPPER], ["-", "--"], strict=True):
        y = distance(path, *pair)
        ax.plot(phases, y, color=color, ls=ls, lw=1.23)
        ax.text(1.043, y[-1], name, color=color, va="center", fontsize=8)
        take = [0, len(path)//2, -1]
        ax.scatter(phases[take], y[take], c=[_path_color(t) for t in (0, .5, 1)],
                   s=16, zorder=4, edgecolors="white", lw=.5, clip_on=False)


def molecular(rows):
    fig = plt.figure(figsize=(figstyle.DOUBLE, 3.27))
    left = [.008, .213, .418]
    for j, phase in enumerate(["0", r"\pi/2", r"\pi"]):
        fig.text(left[j]+.096, .984, rf"$\theta={phase}$", ha="center",
                 va="top", fontsize=9, color=_path_color(j/2))
    fig.text(.806, .984, "Interatomic distances", ha="center", va="top", fontsize=9, color=INK)
    for row, (key, elements, temp) in enumerate([("cbe150", "HCHHHH", 150),
                                                  ("malo100", "OCCCOHHHH", 100)]):
        phases, path = orbit(key, elements, temp)
        mid = path[len(path)//2]
        if row == 0:
            pairs, mobile = [(1, 0), (0, 5)], 0
            labels, ticks = ["CH", "HH"], [.8, 1.2, 1.6, 2.0]
            bonds = [(1, 2), (1, 3), (1, 4)]
            rotation = _tilt(16, 34) @ view(mid, (1, 5), (1, 4))
            title, span = r"(a)  $\mathrm{H+CH_4}$,  150 K", 4.12
        else:
            pairs, mobile = [(4, 5), (0, 5)], 5
            labels, ticks = [r"$\mathrm{O_DH}$", r"$\mathrm{O_AH}$"], [1., 1.2, 1.4, 1.6]
            bonds = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 6), (2, 7), (3, 8)]
            rotation = view(mid, (4, 0), (2, 5))
            title, span = "(b)  Malonaldehyde,  100 K", 5.18
        distances(rows, key, temp, path, pairs, phases)
        projected = path @ rotation.T
        projected -= (projected.max(axis=(0, 1)) + projected.min(axis=(0, 1))) / 2
        y = .495 - .46*row
        fig.text(.012, y+.408, title, fontsize=9, color=INK, va="top")
        for j, step in enumerate([0, len(path)//2, -1]):
            xyz = projected[step]
            ax = window(fig, [left[j], y, .192, .348], span)
            for pair in pairs:
                a, b = pair
                stick(ax, xyz[a], xyz[b], 2.6, dashed=distance(path[step], *pair) > 1.20)
            atoms(ax, xyz, elements, bonds, 3.1, special={mobile: _path_color(j/2)})
        measure(fig.add_axes([.722, y+.036, .205, .324]), phases, path, pairs, labels, ticks)
    save(fig, "fig-molecular-paths")


def borane(rows):
    reactant, energy = stationary("reactant")
    saddle, barrier = stationary("saddle")
    mode = read(DATA / "borane-saddle-mode.json")
    saddle_hash = digest(PATHS / "saddle.extxyz")
    if mode["geometry_sha256"] != saddle_hash or energy >= barrier:
        raise ValueError("Inconsistent stationary structures")
    np.testing.assert_allclose(saddle, mode["positions_angstrom"], rtol=0, atol=1e-8)
    li, beads, tli = line_integral(barrier)
    ring, tipi = ipi(saddle_hash)
    for name, temperature, path in [("LI-images", tli, li), ("LI-ring", tli, beads),
                                     ("i-PI-half", tipi, ring)]:
        distances(rows, name, temperature, path, LENGTHS)
    fig = plt.figure(figsize=(figstyle.DOUBLE, 1.78))
    rotation = _tilt(-47, 10) @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    core = [(0, 1), (0, 3), (0, 4), (1, 6), (1, 7)]
    pairs = [(0, 2), (1, 5)]
    panels = [(reactant[None], "Reactant"), (saddle[None], "Saddle point"),
              (li, f"LI-instanton, {tli:.1f} K"), (ring, f"i-PI, {tipi:g} K")]
    for j, (path, title) in enumerate(panels):
        center = (j+.5)/4
        fig.text(center, .962, title, ha="center", va="top", fontsize=9, color=INK)
        ax = window(fig, [center-.123, .135, .246, .738], 4.12)
        origin = path[len(path)//2, :2].mean(axis=0)
        pos = (path-origin) @ rotation.T
        pos[..., 1] += .035
        xyz = pos[len(pos)//2]
        hh = distance(path, 2, 5)
        if j < 2:
            for a, b in pairs:
                stick(ax, xyz[a], xyz[b], 3, dashed=j == 1)
            if j == 1:
                stick(ax, xyz[2], xyz[5], 3, dashed=True)
            atoms(ax, xyz, ELEMENTS, core, 3.8, special={2: "#88c8c0", 5: "#88c8c0"})
            length = f"{hh[0]:.2f}"
        else:
            if hh[0] < hh[-1]:
                raise ValueError("Unexpected orientation of the eliminating hydrogens")
            for a, b in pairs:
                stick(ax, xyz[a], pos[0, b], 2.95)
            stick(ax, pos[-1, 2], pos[-1, 5], 2.95)
            atoms(ax, xyz, ELEMENTS, core, 3.8, omit=(2, 5))
            take = np.round(np.linspace(0, len(path)-1, min(13, len(path)))).astype(int)
            for atom in (2, 5):
                ax.plot(*pos[:, atom, :2].T, color=SLATE, lw=1.6, zorder=.7)
                for k in take[1:-1]:
                    sphere(ax, pos[k, atom], "H", _path_color(k/(len(path)-1)), .085)
                for k in (0, len(path)-1):
                    sphere(ax, pos[k, atom], "H", _path_color(k/(len(path)-1)))
            length = rf"{hh[0]:.2f}\,\to\,{hh[-1]:.2f}"
        fig.text(center, .062, r"$r_{\mathrm{HH}}=" + length + r"\ \mathrm{\AA}$",
                 ha="center", va="center", color=INK, fontsize=8)
    save(fig, "fig-borane-paths")


if __name__ == "__main__":
    figstyle.apply()
    rows = []
    molecular(rows)
    borane(rows)
    out = Path("results/csv/molecular-contacts.csv")
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("path", "temperature_K", "frame", "theta_over_pi", "atom_i",
                         "atom_j", "distance_angstrom"))
        writer.writerows(rows)
