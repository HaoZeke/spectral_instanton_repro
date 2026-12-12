"""Plot rate ratios and effort on the same ammonia-borane grids as the tables."""

import csv
import json
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np

import figstyle
from illustrate import COPPER, INK, SLATE, TEAL, clean, save


DATA = Path("records/data")
COLORS = [INK, "#4268a4", "#945486", TEAL, COPPER]
MARKS = ["D", "s", "^", "o", "+"]
LABELS = ["i-PI", "LI (independent)", "LI (continuation)", "Uniform", "Chirped"]
METHODS = ["i-PI", "LI-NEB", "continuation", "Spectral (uniform)", "Spectral (chirped-strict)"]


def load(name):
    return json.loads((DATA / ("borane-" + name + ".json")).read_text())


def rows(name):
    with (DATA / ("borane-" + name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def write(name, records):
    with Path("results/csv/borane-" + name + ".csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def axes_style(ax, title):
    clean(ax)
    ax.set_title(title, fontsize=9, color=INK, pad=6, loc="left")
    ax.grid(axis="y", color="#dce6e6", lw=.4, zorder=-1)
    ax.set_axisbelow(True)


def points(ax, x, y, i, **kwargs):
    return ax.plot(x, y, marker=MARKS[i], color=COLORS[i], markerfacecolor="none",
                   markeredgewidth=.9, label=LABELS[i], **kwargs)[0]


def rates(first, levels):
    measurements = rows("rates")

    def curve(name):
        return np.array(sorted((float(r["1000_over_T"]), float(r["log10_rate_per_s"]))
                                for r in measurements if r["method"] == name)).T

    u, r = curve("i-PI (64 beads)")
    xl, yl = curve("LI-NEB (10 images, 240 beads)")
    xn, yn = np.array(sorted((1000 / row["temperature_K"], row["log10_rate_per_s"])
                             for row in [first, *levels])).T
    xp, yp = np.array(sorted((float(row["journal_1000_over_T"]), float(row["journal_log10_rate_per_s"]))
                             for row in rows("published-markers"))).T
    np.testing.assert_allclose(xp, u, rtol=0, atol=1e-12)
    matched = np.genfromtxt(DATA / "borane-native-ipi-bead-limit.csv", names=True, delimiter=",")
    x = 1000 / matched["temperature_K"]
    order = np.argsort(x)
    x = x[order]
    ref = matched["log10_iPI64"][order]
    np.testing.assert_allclose(np.interp(x, u, r), ref, rtol=0, atol=1e-12)
    if x.min() < max(xl.min(), xn.min()) or x.max() > min(xl.max(), xn.max()):
        raise ValueError("Line-integral interpolation would extrapolate")
    li = np.interp(x, xl, yl)
    native = np.interp(x, xn, yn)
    np.testing.assert_allclose(native, matched["log10_LI_interpolated"][order], rtol=0, atol=1e-12)
    np.testing.assert_allclose(10**(native - ref), matched["LI_over_iPI64"][order], rtol=1e-12)

    def paired(name):
        xi, yi = curve(name)
        pairs = np.isclose(x[:, None], xi, rtol=1e-13, atol=0)
        if np.any(pairs.sum(axis=1) > 1):
            raise ValueError("Ambiguous temperature match")
        a, b = np.nonzero(pairs)
        return a, yi[b]

    both = np.arange(len(x))
    arms = [(both, li), (both, native), paired("Spectral (uniform time)"),
            paired("Spectral (chirped time)")]
    if [len(y) for _, y in arms] != [20, 20, 20, 15]:
        raise ValueError("Wrong number of common temperatures")
    series = []
    fig = plt.figure(figsize=(figstyle.DOUBLE, 4.12))
    a = fig.add_axes([.09, .604, .382, .314])
    b = fig.add_axes([.607, .604, .366, .314])
    c = fig.add_axes([.09, .115, .883, .30])
    axes_style(a, "(a)  Hydrogen elimination")
    axes_style(b, "(b)  Ratio to published HQTST")
    axes_style(c, "")
    a.plot(u, r, color=INK, lw=1.2, label="64-bead i-PI")
    a.plot(xn, yn, "^", color=COLORS[2], ms=3.0, markerfacecolor="none", mew=.8,
           label="LI (continuation)")
    a.plot(xp, yp, "D", color=COPPER, ms=3.3, markerfacecolor="none", mew=.8, label="Published HQTST")
    a.set_ylabel(r"$\log_{10}(k\,/\,\mathrm{s}^{-1})$")
    a.set_yticks([-10, -12, -14, -16, -18])
    a.legend(frameon=False, loc="upper right", fontsize=7.6, handlelength=1.6)
    b.axhline(1, color=SLATE, ls=":", lw=.8)
    points(b, u, 10**(r - yp), 0, ms=3.6, lw=1)
    b.set_ylabel("i-PI / published rate")
    b.set_ylim(.84, 3.2)
    b.set_yticks([1, 1.5, 2, 2.5, 3])
    for ax in (a, b):
        ax.set_xlim(3.08, 5.04)
        ax.set_xticks([3.2, 3.6, 4, 4.4, 4.8])
        ax.set_xlabel(r"$1000\,\mathrm{K}/T$")
    c.axhline(0, color=SLATE, lw=.7)
    for i, (indices, y) in enumerate(arms, 1):
        percent = 100 * np.expm1(np.log(10) * (y - ref[indices]))
        for j, rate, delta in zip(indices, y, percent, strict=True):
            series.append(dict(method=LABELS[i], temperature_K=1000/x[j], log10_rate=rate,
                               log10_ipi64=ref[j], percent_from_ipi64=delta))
        points(c, x[indices], percent, i, ms=[0, 3.8, 4.2, 5.6, 3.4][i],
               lw=.7 if i <= 2 else 0, ls=["", "-", "--", "", ""][i])
    c.legend(ncol=4, frameon=False, fontsize=7.6, handlelength=2.2, columnspacing=1.5,
             loc="lower center", bbox_to_anchor=(.50, 1.01), borderaxespad=0)
    # Leave the heading above the separate key for the closely spaced series.
    fig.text(.09, .496, "(c)  Deviations from 64-bead i-PI on the reconstructed surface", color=INK, fontsize=9)
    c.set_ylabel("Difference from i-PI (%)")
    c.set_xlabel(r"$1000\,\mathrm{K}/T$")
    c.set_xlim(3.10, 4.76)
    c.set_xticks(np.arange(3.2, 4.8, .2))
    write("comparison", series)
    save(fig, "borane-rates")


def costs(first, levels):
    costs = rows("costs")
    mep = load("mep-solve")
    for item in [dict(first, phase_requests=dict(mep["surface_calls"], total=mep["total_requests"])), *levels]:
        p = item["phase_requests"]
        costs.append(dict(method="continuation", temperature_K=item["temperature_K"],
                          outcome="returned_rate", search=p["total"] - p["rate"], output=0,
                          rate=p["rate"], electronic_hessians=""))
    effort = []
    for row in costs:
        i = METHODS.index(row["method"])
        detail = {k:int(row[k]) for k in ("search", "output", "rate")}
        effort.append(dict(method=LABELS[i], temperature_K=float(row["temperature_K"]),
                           returned=int(row["outcome"] == "returned_rate"),
                           **detail, total=sum(detail.values()), hessians=row["electronic_hessians"]))
    write("effort", effort)

    fig = plt.figure(figsize=(figstyle.DOUBLE, 3.82))
    a = fig.add_axes([.105, .575, .368, .285])
    b = fig.add_axes([.605, .575, .368, .285])
    c = fig.add_axes([.218, .103, .60, .275])
    axes_style(a, "(a)  One attempt")
    axes_style(b, "(b)  Following the ladder")
    clean(c)
    c.spines["left"].set_visible(False)
    c.tick_params(axis="y", length=0)
    fig.text(.021, .437, "(c)  Total work by stage", fontsize=9, color=INK)
    fig.text(.864, .398, "Rates / attempts", ha="center", fontsize=7.5, color=SLATE)
    symbols = []
    totals = []
    for i, name in enumerate(LABELS):
        group = sorted((r for r in effort if r["method"] == name),
                       key=lambda r:-r["temperature_K"])
        t = np.array([s["temperature_K"] for s in group])
        count = np.array([s["total"] for s in group])
        success = np.array([bool(s["returned"]) for s in group])
        if (len(group), int(success.sum())) != [(22,22),(20,20),(20,20),(22,22),(22,15)][i]:
            raise ValueError("Attempt count disagrees with the source table")
        mark = points(a, t[success], count[success], i, ms=3.1, lw=0, ls="")
        symbols.append(mark)
        points(b, t, np.cumsum(count) / 1000, i, ms=2.5, lw=.85, ls="-")
        if not success.all():
            a.scatter(t[~success], count[~success], marker="X", s=17, lw=.6,
                      edgecolor=INK, facecolor=COPPER, zorder=6)
        totals.append([sum(s[k] for s in group) for k in ("search", "output", "rate")])
        c.text(1.075, i, f"{int(success.sum())} / {len(group)}", va="center", ha="center",
               transform=c.get_yaxis_transform(), fontsize=8, color=INK)
    fig.legend(symbols, LABELS, ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(.51, 1.008),
               fontsize=7.7, handlelength=1.3, handletextpad=.25, columnspacing=1.4)
    for ax in (a, b):
        ax.set_xlim(322, 196)
        ax.set_xticks([320, 290, 260, 230, 200])
        ax.set_xlabel("Temperature (K)")
        ax.set_ylim(bottom=0)
    a.set_ylabel("Evaluations or requests")
    b.set_ylabel("Cumulative (thousands)")
    c.set_yticks(range(5), LABELS)
    c.invert_yaxis()
    c.set_xlim(0, 104)
    left = np.zeros(5)
    for col, phase, color in zip(np.array(totals).T, ["Search", "Output", "Rate"],
                                  ["#315979", "#eca44d", "#339787"], strict=True):
        c.barh(range(5), col / 1000, left=left, color=color, height=.65, label=phase)
        left += col / 1000
    for i, value in enumerate(left):
        c.text(value + 1.5, i, f"{round(value*1000):,}", fontsize=7.4, color=INK, va="center")
    c.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(.53, 1.05),
             columnspacing=1, fontsize=7.5, handlelength=1.1)
    c.set_xticks([0,20,40,60,80])
    c.set_xlabel("Evaluations or requests (thousands)")
    save(fig, "borane-costs")


if __name__ == "__main__":
    figstyle.apply()
    first = load("mep-rate")
    levels = load("mep-continuation")["levels"]
    rates(first, levels)
    costs(first, levels)
    shutil.copyfile("records/inputs/borane/borane-saddle-mode.png",
                    "results/figures/borane-saddle-mode.png")
