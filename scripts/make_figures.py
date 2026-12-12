"""Regenerate every figure of the manuscript from the records in data/.

    python3 scripts/make_figures.py

Plots use chemparseplot's Ruhi theme through figstyle. The two structure
panels are rendered with xyzrender and converted to vector PDF with cairosvg.
"""

import json
import logging
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle  # noqa: E402
from figstyle import (  # noqa: E402
    BAND, CORAL, DOUBLE, GREY, INK, MAGENTA, METHOD, SINGLE, SKY, SUNSHINE, TEAL,
)

figstyle.apply()
logging.getLogger("fontTools").setLevel(logging.ERROR)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

from make_numbers import plain, ratio_parts, status, type7_ends  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "records" / "data"
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BOHR_TO_ANGSTROM = 0.529177210903


def load(name):
    return json.loads((DATA / name).read_text())


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)


def tolerance():
    return load("cbe-analytic.json")["t150"]["score"]["cutoff_tolerance"]


def decade_span(values):
    """Decades that enclose the magnitudes of `values` with matplotlib's default margin.

    The margin is the fraction axes.xmargin of the logarithmic span, added at
    both ends before the limits are rounded out to whole decades.
    """
    mags = [abs(float(v)) for v in values if v]
    lo, hi = math.log10(min(mags)), math.log10(max(mags))
    pad = plt.rcParams["axes.xmargin"] * (hi - lo)
    return math.floor(lo - pad), math.ceil(hi + pad)


def log_limits(ax, values, axis="x"):
    """Limits of a log axis at the decades that enclose the plotted values."""
    lo, hi = decade_span(values)
    (ax.set_xlim if axis == "x" else ax.set_ylim)(10.0**lo, 10.0**hi)


def log_axis(ax, values, axis="y", ticks=figstyle.LOG_TICKS):
    """log_limits, with at most `ticks` labelled decades and a minor tick at every decade."""
    log_limits(ax, values, axis)
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(LogLocator(base=10.0, numticks=ticks))
    target.set_minor_locator(LogLocator(base=10.0, subs=(1.0,), numticks=100))
    target.set_minor_formatter(NullFormatter())


def edge_text(ax, side, text, color=INK, va="bottom", **kw):
    """Text in a lower corner of the axes, EDGE of the axes from its edges."""
    x = figstyle.EDGE if side == "left" else 1.0 - figstyle.EDGE
    y = figstyle.EDGE if va == "bottom" else 1.0 - figstyle.EDGE
    ax.text(x, y, text, transform=ax.transAxes, color=color, ha=side, va=va, **kw)


def tol_line(ax, tol, side="left", va="bottom", text=None):
    if text is None:
        e = round(math.log10(tol))
        assert tol == 10.0**e, tol
        text = f"tolerance $10^{{{e}}}$"
    ax.axhline(tol, color=INK, lw=0.6, ls=(0, (1.5, 1.5)), zorder=1)
    x = figstyle.EDGE if side == "left" else 1.0 - figstyle.EDGE
    ax.annotate(text, (x, tol), xycoords=blended_transform_factory(ax.transAxes, ax.transData),
                xytext=(0, 2 if va == "bottom" else -2), textcoords="offset points",
                color=INK, fontsize=7, ha=side, va=va)


def label_end(ax, x, y, text, color, dx=4, dy=0, ha="left", va="center", size=7):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                color=color, fontsize=size, ha=ha, va=va)


def meets_from(rows, key, tol, size):
    """The smallest size from which every |row[key]| is within tol."""
    return min(r[size] for r in rows if all(abs(q[key]) <= tol for q in rows if q[size] >= r[size]))


def speed_ratio(top, bottom):
    """The printed ratio of two median times, rounded as in the text."""
    m, _, _ = ratio_parts((top["median"], top["low"], top["high"]),
                          (bottom["median"], bottom["low"], bottom["high"]))
    return plain(m)


# --- Figure: the worked one-dimensional example ------------------------------

def fig_worked():
    w = load("worked-eckart.json")
    p = w["parameters"]
    tol = w["tolerance_log_kappa"]
    eta = p["eta"]
    rho = p["rho"]
    a = p["a"]
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 4.55))

    # (a) coefficient decay, with the orbit and its nodes as an inset
    ax = axes[0, 0]
    c = np.asarray(w["exact_coefficients"])
    k = np.arange(c.size)
    # The even coefficients vanish by symmetry. The exact series runs out to
    # roundoff, and the panel shows the cosines that the converged orbit keeps.
    odd = (k % 2 == 1) & (k < len(w["converged_coefficients"]))
    ax.semilogy(k[odd], np.abs(c[odd]), "o", color=TEAL, ms=3.2, zorder=3)
    kk = np.linspace(k[odd][1], k[odd][-1], 50)
    k_end = k[odd][-1]
    amp = np.abs(c[odd])[-1] * k_end**1.5 * math.exp(eta * k_end)
    ax.semilogy(kk, amp * kk**-1.5 * np.exp(-eta * kk), color=GREY, lw=0.8, ls="--",
                zorder=2)
    edge_text(ax, "left", r"$|c_k|\propto k^{-3/2}e^{-\eta k}$" "\n"
              r"$\eta=\mathrm{asinh}(1/\rho)=\frac{1}{2}\ln 3$", fontsize=7)
    ax.set_xlabel(r"cosine index $k$")
    ax.set_ylabel(r"$|c_k|/a$")
    ax.set_xlim(left=0)
    log_axis(ax, np.abs(c[odd]))
    ins = ax.inset_axes([0.60, 0.56, 0.37, 0.40])
    th = np.linspace(0.0, math.pi, 300)
    ins.plot(th, a * np.arcsinh(rho * np.cos(th)), color=INK, lw=0.9)
    nodes = math.pi * np.arange(17) / 16
    ins.plot(nodes, a * np.arcsinh(rho * np.cos(nodes)), "o", color=TEAL, ms=2.2)
    ins.set_xticks([0, math.pi / 2, math.pi])
    ins.set_xticklabels(["0", r"$\pi/2$", r"$\pi$"], fontsize=6.5)
    ins.set_yticks([-1, 0, 1])
    ins.tick_params(labelsize=6.5, length=2)
    ins.set_xlabel(r"$\theta$", fontsize=6.5, labelpad=0)
    ins.set_ylabel(r"$x/a$", fontsize=6.5, labelpad=0)
    ins.text(0.97, 0.93, r"nodes $\theta_j=\pi j/16$", transform=ins.transAxes,
             fontsize=6, ha="right", va="top", color=TEAL)
    figstyle.panel_label(ax, "(a)")

    # (b) the orbit: dealiased against aliased Galerkin integrals
    ax = axes[0, 1]
    de = w["spectral_dealiased"]
    al = w["spectral_aliased"]
    ks = [r["K"] for r in de]
    err_de = [abs(r["abs_error_log_kappa"]) for r in de]
    err_al = [abs(r["abs_error_log_kappa"]) for r in al]
    ax.semilogy(ks, err_de, "o-", color=TEAL, ms=3.2, zorder=3)
    ax.semilogy([r["K"] for r in al], err_al, "s--", color=CORAL, ms=3.0, mfc="white",
                zorder=3)
    # The guide passes through the first K that meets the tolerance and spans
    # half of that K on either side. The labels sit at the samples around it.
    k_meet = meets_from(de, "abs_error_log_kappa", tol, "K")
    i = ks.index(k_meet)
    anchor = err_de[i]
    kk = np.linspace(0.5 * k_meet, 1.5 * k_meet, 50)
    guide = lambda K: anchor * math.exp(-2 * eta * (K - k_meet))  # noqa: E731
    ax.semilogy(kk, [guide(K) for K in kk], color=GREY, lw=0.8, ls="--")
    k_label = 0.5 * (k_meet + ks[i + 1])
    label_end(ax, k_label, guide(k_label), r"$e^{-2\eta K}$", INK, dx=-3, dy=-4,
              ha="right", va="top")
    label_end(ax, ks[i - 2], err_de[i - 2], r"$M=2K$ nodes", TEAL, dx=-5, dy=-7,
              ha="right")
    label_end(ax, ks[i - 1], err_al[i - 1], r"$M=K$ nodes", CORAL, dx=4, dy=5, ha="left")
    tol_line(ax, tol, side="right")
    ax.set_xlabel(r"cosines $K$")
    ax.set_ylabel(r"$|\Delta\ln\kappa|$")
    ax.set_xlim(left=0)
    log_axis(ax, err_de + err_al)
    figstyle.panel_label(ax, "(b)")

    # (c) the Hill determinant: each closure adds one power of J
    ax = axes[1, 0]
    hc = w["hill_cutoff"]
    ms = np.array([r["M"] for r in hc], float)
    curves = (
        ("truncated", GREY, r"window only, $J^{-1}$"),
        ("closure", MAGENTA, r"+ sinh closure, $J^{-3}$"),
        ("closure_lead_tail", SKY, r"+ $2/(3J^{3})$, $J^{-4}$"),
        ("closure_two_term_tail", SUNSHINE, r"+ $(|n|-1)/J^{4}$, $J^{-5}$"),
        ("closure_exact_tail", TEAL, r"+ exact pair sum"),
    )
    plotted = []
    for key, color, text in curves:
        ys = np.array([abs(r[key]) for r in hc])
        edge = "#b39a00" if color == SUNSHINE else color
        ax.loglog(ms, ys, "o-", color=edge, ms=2.8, lw=1.0)
        label_end(ax, ms[-1], ys[-1], text, edge)
        plotted += list(ys)
    tol_line(ax, tol, side="right", va="top")
    ax.set_xlabel(r"Hill window $J$ (modes $|j|\leq J$)")
    ax.set_ylabel(r"$|\Delta\ln\kappa|$")
    log_limits(ax, ms)
    log_axis(ax, plotted)
    figstyle.panel_label(ax, "(c)")

    # (d) the ring polymer: a second-difference operator and its N^-2 series
    ax = axes[1, 1]
    beads = w["beads"]
    ns = np.array([r["N"] for r in beads], float)
    raw = np.array([abs(r["abs_error_log_kappa"]) for r in beads])
    ax.loglog(ns, raw, "o-", color=SKY, ms=3.0)
    ext = w["beads_extrapolated"]
    ax.loglog([r["N"] for r in ext], [abs(r["abs_error_log_kappa"]) for r in ext], "D--",
              color=SKY, ms=2.8, mfc="white")
    label_end(ax, ns[-1], raw[-1], r"beads, $N^{-2}$", SKY)
    err_ext = [abs(r["abs_error_log_kappa"]) for r in ext]
    label_end(ax, ext[-1]["N"], err_ext[-1], "three-rung\nfit", SKY)
    ax.axhline(anchor, color=TEAL, lw=0.8, ls="-.")
    ax.annotate(rf"cosines, $K={k_meet}$", (1.0 - figstyle.EDGE, anchor),
                xycoords=blended_transform_factory(ax.transAxes, ax.transData),
                xytext=(0, 2), textcoords="offset points", color=TEAL, fontsize=7,
                ha="right", va="bottom")
    tol_line(ax, tol)
    ax.set_xlabel(r"beads $N$")
    ax.set_ylabel(r"$|\Delta\ln\kappa|$")
    log_limits(ax, list(ns) + [r["N"] for r in ext])
    log_axis(ax, list(raw) + err_ext + [anchor])
    figstyle.panel_label(ax, "(d)")

    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.085, top=0.965, wspace=0.26,
                        hspace=0.36)
    save(fig, "fig-worked.pdf")


# --- Figure: convergence on the molecular systems ----------------------------

def _h2h_panel(ax, T, tol):
    h = load("h2h-analytic.json")
    spec = load("cbe-analytic.json")["t" + T]
    ipi = load(f"ipi_eleven_{T}.json")
    ref = load("records/cbe-jet-ring.json")["reference"][T]
    mid = ref["kappa_mid"]
    hw = 0.5 * (ref["kappa_high"] - ref["kappa_low"]) / mid
    ax.axhspan(1e-12, hw, color=BAND, lw=0, zorder=0)
    frozen = h["cases"][T]["methods"]["ffmi"]
    ns = [lv["N"] for lv in frozen["levels"]]
    err = [abs(lv["kappa"] / mid - 1.0) for lv in frozen["levels"]]
    ax.loglog(ns, err, "o-", color=SKY, ms=3.0)
    ax.loglog([ns[-1]], [abs(frozen["kappa"] / mid - 1.0)], "D", color=SKY, ms=4.0,
              mfc="white", mew=1.0)
    rungs = ipi["runs"][0]["ladder"]
    rn = [r["full_beads"] for r in rungs]
    ax.loglog(rn, [abs(r["kappa"] / mid - 1.0) for r in rungs], "s-", color=MAGENTA, ms=3.0)
    ipi_rel = ipi["kappa_inf_samples"][0] / mid - 1.0
    ax.loglog([rn[-1]], [abs(ipi_rel)], "D", color=MAGENTA, ms=4.0, mfc="white", mew=1.0)
    side = 2 * spec["modes"] + 1
    spec_err = abs(spec["score"]["kappa"] / mid - 1.0)
    ax.loglog([side], [spec_err], "*", color=TEAL, ms=8.5, zorder=4)
    label_end(ax, side, spec_err, f"spectral, $J={spec['modes']}$", TEAL, dx=0, dy=-8,
              ha="center", va="top")
    label_end(ax, rn[0], abs(rungs[0]["kappa"] / mid - 1.0), "i-PI rings", MAGENTA,
              dx=7, dy=1, ha="left", va="bottom")
    label_end(ax, rn[-1], abs(ipi_rel), "i-PI\nextrapolant", MAGENTA, dx=-6, ha="right")
    label_end(ax, ns[-1], err[-1], "our rings", SKY, dx=0, dy=7, ha="center",
              va="bottom")
    label_end(ax, ns[-1], abs(frozen["kappa"] / mid - 1.0), "our\nextrapolant", SKY,
              dx=0, dy=7, ha="center", va="bottom")
    tol_line(ax, tol)
    edge_text(ax, "right", "reference\nhalf-width", fontsize=6.5)
    log_limits(ax, ns + rn + [side])
    ax.set_xlabel(r"beads $N$, or Hill side $2J+1$")
    return err + [abs(r["kappa"] / mid - 1.0) for r in rungs] + [abs(ipi_rel), spec_err, hw]


def _malo_panel(ax, tol):
    lad = load("records/ladder.json")
    bound = load("records/kappa-bound.json")
    lo, hi = (float(v) for v in bound["kappa_inf"])
    mid = float(bound["kappa_inf_mid"])
    hw = 0.5 * (hi - lo) / mid
    ax.axhspan(1e-12, hw, color=BAND, lw=0, zorder=0)
    rows = lad["rows"]
    ns = [r["N"] for r in rows]
    ring = [abs(r["kappa"] / mid - 1.0) for r in rows]
    ax.loglog(ns, ring, "o-", color=SKY, ms=2.6)
    malo = load("malo-spectral.json")
    J = malo["score"]["modes"]
    tried = [w_ for w_ in malo["windows"] if w_["modes"] != J]
    sides = [2 * w_["modes"] + 1 for w_ in malo["windows"]]
    errs = [abs(w_["kappa"] / mid - 1.0) for w_ in malo["windows"]]
    ax.loglog(sides, errs, "-", color=TEAL, lw=0.8, zorder=3)
    ax.loglog([2 * w_["modes"] + 1 for w_ in tried],
              [abs(w_["kappa"] / mid - 1.0) for w_ in tried], "o", color=TEAL, ms=2.6,
              mfc="white", zorder=4)
    side = 2 * J + 1
    spec_err = abs(malo["score"]["kappa"] / mid - 1.0)
    ax.loglog([side], [spec_err], "*", color=TEAL, ms=8.5, zorder=5)
    label_end(ax, side, spec_err, f"spectral, $J={J}$", TEAL, dx=0, dy=-8, ha="center",
              va="top")
    # The ring line occupies the space above the first windows, so the label
    # sits right of the first window below the log midpoint of the first
    # error and the tolerance.
    middle = math.sqrt(errs[0] * tol)
    at = next(i for i, e in enumerate(errs) if e < middle)
    label_end(ax, sides[at], errs[at], "windows tried", TEAL, dx=5, ha="left")
    label_end(ax, ns[-1], ring[-1], "our rings", SKY, dx=0, dy=-7, ha="center", va="top")
    tol_line(ax, tol)
    edge_text(ax, "right", "bead\nenclosure", fontsize=6.5)
    log_limits(ax, ns + sides)
    ax.set_xlabel(r"beads $N$, or Hill side $2J+1$")
    ax.set_title("malonaldehyde, 100 K")
    return ring + errs + [hw]


def fig_convergence():
    tol = tolerance()
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.55))
    ys = _h2h_panel(axes[0], "300", tol)
    axes[0].set_ylabel(r"$|\kappa/\kappa_{\mathrm{ref}}-1|$")
    axes[0].set_title(r"H + CH$_4$, 300 K")
    ys += _h2h_panel(axes[1], "150", tol)
    axes[1].set_title(r"H + CH$_4$, 150 K")
    ys += _malo_panel(axes[2], tol)
    for i, a_ in enumerate(axes):
        log_axis(a_, ys + [tol])
        figstyle.panel_label(a_, "(" + "abc"[i] + ")", x=-0.2)
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.18, top=0.9, wspace=0.3)
    save(fig, "fig-convergence.pdf")


# --- Figure: cost against accuracy on H + CH4 ---------------------------------

H2H_ROWS = (
    ("spectral", "spectral", None),
    ("ipi", "i-PI 3.3.1", None),
    ("bead", "bead ladder", "ffmi"),
    ("newton", "bead Newton", "plain_newton"),
    ("nk", "Newton-Krylov", "newton_krylov"),
)


def h2h_rows(T):
    """(key, label, median, low, high, relative error, status) on the CBE gradient."""
    tol = tolerance()
    h = load("h2h-analytic.json")
    ref = load("records/cbe-jet-ring.json")["reference"][T]
    mid = ref["kappa_mid"]
    hw = 0.5 * (ref["kappa_high"] - ref["kappa_low"]) / mid
    spec = load("cbe-analytic.json")["t" + T]
    ipi = load(f"ipi_eleven_{T}.json")
    out = []
    for key, label, name in H2H_ROWS:
        if key == "spectral":
            t = spec["wall_time"]
            rel = spec["score"]["kappa"] / mid - 1.0
            low, high = t["q1_type7"], t["q3_type7"]
        elif key == "ipi":
            t = ipi["time"]
            rel = ipi["kappa_inf_samples"][0] / mid - 1.0
            low, high = type7_ends(t["samples"])
        else:
            m = h["cases"][T]["methods"][name]
            t = m["wall_s"]
            rel = m["kappa"] / mid - 1.0
            low, high = t["q1_type7"], t["q3_type7"]
        out.append({
            "key": key, "label": label, "median": t["median"],
            "low": low, "high": high,
            "rel": rel, "status": status(rel, hw, tol), "half_width": hw,
        })
    return out


def fig_timing():
    tol = tolerance()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.6), sharey=True)
    offsets = {
        "300": {"spectral": (-6, -9, "right"), "ipi": (-7, 0, "right"),
                "bead": (0, -13, "center"), "newton": (0, 11, "center"),
                "nk": (7, 0, "left")},
        "150": {"spectral": (-6, -9, "right"), "ipi": (-7, 0, "right"),
                "bead": (-6, 7, "right"), "newton": (9, -8, "left"),
                "nk": (7, 0, "left")},
    }
    fills = {"meets": "full", "misses": "none", "undecided": "left"}
    times, errors = [], [tol]
    for ax, T in zip(axes, ("300", "150")):
        rows = h2h_rows(T)
        hw = rows[0]["half_width"]
        times += [v for r in rows for v in (r["low"], r["high"])]
        errors += [abs(r["rel"]) for r in rows] + [hw]
        ax.axhspan(1e-12, hw, color=BAND, lw=0, zorder=0)
        for r in rows:
            color = METHOD[r["key"]]
            fill = fills[r["status"]]
            ax.errorbar(
                [r["median"]], [abs(r["rel"])],
                xerr=[[r["median"] - r["low"]], [r["high"] - r["median"]]],
                yerr=[[min(hw, abs(r["rel"]) * 0.9)], [hw]],
                fmt="o", color=color, ms=5.0, mew=1.1, capsize=0, elinewidth=0.8,
                fillstyle=fill if fill != "none" else "none",
                mfc=color if fill == "full" else ("white" if fill == "none" else color),
                mfcalt="white", zorder=3,
            )
            dx, dy, ha = offsets[T][r["key"]]
            label_end(ax, r["median"], abs(r["rel"]), r["label"], color, dx=dx, dy=dy,
                      ha=ha)
        spec, ipi = rows[0], rows[1]
        # The arrow between the two medians runs at the decade above every
        # error it passes over.
        under = [abs(r["rel"]) for r in rows if spec["median"] <= r["median"] <= ipi["median"]]
        top = 10.0 ** math.ceil(math.log10(max(under)))
        ax.annotate(
            "", xy=(spec["median"], top), xytext=(ipi["median"], top),
            arrowprops={"arrowstyle": "<->", "color": INK, "lw": 0.7,
                        "shrinkA": 0, "shrinkB": 0},
        )
        ax.annotate(speed_ratio(ipi, spec) + r"$\times$",
                    (math.sqrt(spec["median"] * ipi["median"]), top), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7.5,
                    color=INK)
        tol_line(ax, tol)
        edge_text(ax, "left", "reference half-width", fontsize=6.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("wall time (s), one thread")
        ax.set_title(r"H + CH$_4$, " + T + " K")
    for ax in axes:
        log_limits(ax, times)
        log_axis(ax, errors)
    axes[0].set_ylabel(r"$|\kappa/\kappa_{\mathrm{ref}}-1|$")
    handles = [
        Line2D([], [], marker="o", ls="none", color=INK, mfc=INK, ms=4.5,
               label="meets the bar"),
        Line2D([], [], marker="o", ls="none", color=INK, fillstyle="left", mfcalt="white",
               ms=4.5, label="undecided"),
        Line2D([], [], marker="o", ls="none", color=INK, mfc="white", ms=4.5,
               label="misses"),
    ]
    axes[1].legend(handles=handles, loc="lower right", frameon=False, handletextpad=0.2,
                   borderaxespad=0.3, fontsize=6.5)
    for i, a_ in enumerate(axes):
        figstyle.panel_label(a_, "(" + "ab"[i] + ")", x=-0.12)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.17, top=0.9, wspace=0.08)
    save(fig, "fig-timing.pdf")


# --- Figure: tunneling factor across the crossover ----------------------------

def fig_kappa():
    doc = load("cbe_curve_inf.json")
    inst = sorted((p for p in doc["points"] if p["branch"] == "instanton"),
                  key=lambda p: p["T"])
    saddles = [p for p in doc["points"] if p["branch"] == "saddle"]
    nearest = min(saddles, key=lambda p: p["pi_minus_theta"])
    harm = sorted((p for p in saddles if p is not nearest), key=lambda p: p["T"])
    fig, ax = plt.subplots(figsize=(SINGLE, 2.35))
    ax.semilogy([p["T"] for p in inst], [p["kappa_inf"] for p in inst], "o-", color=TEAL,
                ms=3.2)
    ax.semilogy([p["T"] for p in harm], [p["kappa_harmonic"] for p in harm], "s",
                color=CORAL, ms=3.6)
    ax.axvline(doc["Tc"], color=INK, lw=0.6, ls=(0, (1.5, 1.5)))
    ax.annotate(r"$T_c$", (doc["Tc"], 1.0 - figstyle.EDGE),
                xycoords=blended_transform_factory(ax.transData, ax.transAxes),
                xytext=(3, 0), textcoords="offset points", fontsize=7.5, color=INK,
                ha="left", va="top")
    label_end(ax, inst[1]["T"], inst[1]["kappa_inf"], r"instanton $\kappa(\infty)$",
              TEAL, dx=7, dy=2, va="bottom")
    label_end(ax, harm[0]["T"], harm[0]["kappa_harmonic"], r"$\theta/\sin\theta$", CORAL,
              dx=0, dy=7, ha="center", va="bottom")
    ax.set_xlabel("temperature (K)")
    ax.set_ylabel(r"$\kappa$")
    log_axis(ax, [p["kappa_inf"] for p in inst] + [p["kappa_harmonic"] for p in harm])
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.17, top=0.97)
    save(fig, "fig-kappa.pdf")


# --- Figure: Fourier-shift determinant on mW ice -------------------------------

def fig_chol():
    doc = load("fair8.json")
    fair = doc["rows"]
    beads = sorted({r["beads"] for r in fair})
    palette = (TEAL, SKY, MAGENTA)
    assert len(beads) == len(palette), beads
    colors = dict(zip(beads, palette))
    cells = sorted({r["molecules"] for r in fair})
    # A cell is drawn only when it has the full count of runs.
    full = max(r["runs"] for r in fair)
    fig, ax = plt.subplots(figsize=(SINGLE, 2.6))

    def series(method, n):
        xs, ys, lo, hi = [], [], [], []
        for m in cells:
            hit = [
                r for r in fair
                if r["molecules"] == m and r["beads"] == n and r["method"] == method
            ]
            if not hit or hit[0].get("seconds_median") is None or hit[0].get("runs") != full:
                continue
            samples = hit[0]["seconds_all"]
            xs.append(m)
            ys.append(hit[0]["seconds_median"])
            lo.append(min(samples))
            hi.append(max(samples))
        return np.array(xs), np.array(ys), np.array(lo), np.array(hi)

    for n, col in colors.items():
        for method, ls, mfc, tag in (("cholmod", "-", col, "CHOLMOD"),
                                     ("block_cyclic", "--", "white", "block Thomas")):
            xs, ys, lo, hi = series(method, n)
            if xs.size == 0:
                continue
            ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], marker="o", color=col, mfc=mfc,
                        ms=3.4, lw=1.0, ls=ls, capsize=0, elinewidth=0.6)
            if xs.size > 1:
                label_end(ax, xs[-1], ys[-1], f"{tag}, $N={n}$", col, dx=5)
            else:
                label_end(ax, xs[-1], ys[-1], f"$N={n}$", col, dx=-5, ha="right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("water molecules")
    ax.set_ylabel(f"wall time (s), {doc['threads']} threads")
    log_limits(ax, cells)
    ax.set_xticks(cells)
    ax.set_xticklabels([str(m) for m in cells])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", which="minor", length=0)
    fig.subplots_adjust(left=0.17, right=0.98, bottom=0.16, top=0.97)
    save(fig, "fig-cholmod.pdf")


# --- Table-of-contents graphic -------------------------------------------------

def fig_toc():
    """Unknowns per coordinate against error on the Eckart barrier, and the i-PI race."""
    w = load("worked-eckart.json")
    fig, axes = plt.subplots(1, 2, figsize=(3.25, 1.75))
    ax = axes[0]
    de = w["spectral_dealiased"]
    beads = w["beads"]
    ks = [r["K"] for r in de]
    err_de = [abs(r["abs_error_log_kappa"]) for r in de]
    ns = [r["N"] for r in beads]
    err_b = [abs(r["abs_error_log_kappa"]) for r in beads]
    ax.loglog(ks, err_de, "o-", color=TEAL, ms=2.4, lw=1.0)
    ax.loglog(ns, err_b, "s-", color=SKY, ms=2.4, lw=1.0)
    ax.set_xlabel("unknowns per coordinate", fontsize=6.5, labelpad=1)
    ax.set_ylabel(r"$|\Delta\ln\kappa|$", fontsize=6.5, labelpad=1)
    ax.tick_params(labelsize=6)
    label_end(ax, ks[-1], err_de[-1], "cosines", TEAL, dx=3, ha="left", size=6.5)
    label_end(ax, ns[-1], err_b[-1], "beads", SKY, dx=0, dy=-5, ha="center", va="top",
              size=6.5)
    log_limits(ax, ks + ns)
    log_axis(ax, err_de + err_b, ticks=figstyle.TOC_LOG_TICKS)
    ax = axes[1]
    labels, vals, colors, ratios = [], [], [], []
    for T in ("300", "150"):
        rows = {r["key"]: r for r in h2h_rows(T)}
        labels += [f"i-PI, {T} K", f"spectral, {T} K"]
        vals += [rows["ipi"]["median"], rows["spectral"]["median"]]
        colors += [MAGENTA, TEAL]
        ratios.append(speed_ratio(rows["ipi"], rows["spectral"]))
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=colors, height=0.62, log=True)
    for j, ratio in enumerate(ratios):
        label_end(ax, vals[2 * j + 1], y[2 * j + 1], ratio + r"$\times$ faster", INK, dx=3,
                  size=6)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6)
    log_limits(ax, vals)
    ax.set_xlabel("wall time (s)", fontsize=6.5, labelpad=1)
    ax.tick_params(labelsize=6)
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.22, top=0.97, wspace=0.85)
    save(fig, "toc.pdf")


# --- Structures with the instanton path, rendered by xyzrender ----------------

PATH_START = np.array([0x00, 0x4D, 0x40]) / 255.0
PATH_MID = np.array([0x1E, 0x88, 0xE5]) / 255.0
PATH_END = np.array([0xD8, 0x1B, 0x60]) / 255.0


def _path_color(t):
    """Ruhi teal at theta = 0, sky at pi/2, magenta at pi."""
    if t <= 0.5:
        rgb = PATH_START + (PATH_MID - PATH_START) * (2.0 * t)
    else:
        rgb = PATH_MID + (PATH_END - PATH_MID) * (2.0 * t - 1.0)
    return "#" + "".join(f"{int(round(255 * v)):02x}" for v in rgb)


def _frame(coeff, theta):
    k = np.arange(coeff.shape[0])
    return (np.cos(np.outer(np.atleast_1d(theta), k)) @ coeff).reshape(
        np.atleast_1d(theta).size, -1, 3)


def _view_axes(xyz, along):
    """Rotation with the first axis along `along` and the molecule spread in-plane."""
    e1 = along / np.linalg.norm(along)
    rest = xyz - xyz.mean(axis=0)
    rest = rest - np.outer(rest @ e1, e1)
    _u, _s, vt = np.linalg.svd(rest, full_matrices=False)
    e2 = vt[0] - (vt[0] @ e1) * e1
    e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    return np.vstack([e1, e2, e3])


def _tilt(rx_deg, ry_deg):
    a, b = math.radians(rx_deg), math.radians(ry_deg)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    return ry @ rx


def _svg_to_pdf(svg, pdf):
    """Convert with cairosvg, dated by SOURCE_DATE_EPOCH when it is set.

    Matplotlib and tectonic read SOURCE_DATE_EPOCH themselves; cairo stamps
    the wall-clock time unless the date is set on the surface.
    """
    import cairocffi
    from cairosvg.surface import PDFSurface

    epoch = os.environ.get("SOURCE_DATE_EPOCH")

    class Dated(cairocffi.PDFSurface):
        def __init__(self, *args):
            super().__init__(*args)
            if epoch is not None:
                stamp = datetime.fromtimestamp(int(epoch), timezone.utc)
                self.set_metadata(cairocffi.PDF_METADATA_CREATE_DATE,
                                  stamp.strftime("%Y-%m-%dT%H:%M:%SZ"))

    class Surface(PDFSurface):
        surface_class = Dated

    Surface.convert(url=str(svg), write_to=str(pdf))


def render_structure(key, frames=13, along=(0, 1), flip=False, tilt=(0.0, 0.0),
                     canvas=900, partial=()):
    """Frame at theta = pi/2, with the path atoms drawn as beads from theta = 0 to pi.

    The beads are equally spaced in theta, so they gather at the turning
    points, where the orbit is slowest. Each entry of `partial` is
    (frame atom or None, path atom, path atom or None, j): a dashed bond at
    bead j between a frame atom and a path atom, or between two path atoms.
    """
    import xyzrender

    for name in ("xyzrender", "xyzgraph"):
        logging.getLogger(name).setLevel(logging.ERROR)
    meta = load("structures.json")[key]
    coeff = np.load(DATA / meta["file"])
    symbols = meta["symbols"]
    ref = _frame(coeff, math.pi / 2)[0]
    rot = _view_axes(ref, ref[along[1]] - ref[along[0]])
    if flip:
        rot[1] *= -1.0
        rot[2] *= -1.0
    rot = _tilt(*tilt) @ rot
    thetas = np.linspace(0.0, math.pi, frames)
    path = _frame(coeff, thetas) @ rot.T * BOHR_TO_ANGSTROM
    centre = ref @ rot.T * BOHR_TO_ANGSTROM
    frame_atoms = [i for i in range(len(symbols)) if i not in meta["path_atoms"]]
    lines = [str(len(frame_atoms) + frames * len(meta["path_atoms"])), meta["system"]]
    for i in frame_atoms:
        x, y, z = centre[i]
        lines.append(f"{symbols[i]} {x:.6f} {y:.6f} {z:.6f}")
    beads, groups = [], []
    idx = len(frame_atoms)
    for j in range(frames):
        members = []
        for atom in meta["path_atoms"]:
            x, y, z = path[j, atom]
            lines.append(f"{symbols[atom]} {x:.6f} {y:.6f} {z:.6f}")
            idx += 1
            members.append(idx)
        beads += members
        groups.append((members, _path_color(j / (frames - 1))))
    tmp = OUT / f".{key}.xyz"
    tmp.write_text("\n".join(lines) + "\n")
    mol = xyzrender.load(str(tmp))
    svg = OUT / f".{key}.svg"
    path_atoms = meta["path_atoms"]
    first = len(frame_atoms) + 1

    def bead_index(atom, j):
        return first + j * len(path_atoms) + path_atoms.index(atom)

    ts = []
    for frame_atom, a, b, j in partial:
        left = frame_atoms.index(frame_atom) + 1 if frame_atom is not None else bead_index(b, j)
        ts.append((left, bead_index(a, j)))
    xyzrender.render(
        mol, config="default", canvas_size=canvas, orient=False, fog=False, hy=True,
        bo=False, unbond=[str(b) for b in beads],
        radius_scale=[(",".join(str(b) for b in beads), 0.4)],
        highlight=groups, bond_width=7, atom_stroke_width=1.6,
        ts_bonds=ts or None, ts_color="#000000", output=str(svg),
    )
    _svg_to_pdf(svg, OUT / f"fig-structure-{key}.pdf")
    tmp.unlink()
    svg.unlink()


def fig_structures():
    render_structure("cbe150", along=(1, 5), tilt=(40.0, 20.0),
                     partial=((1, 0, None, 0), (None, 0, 5, 12)))
    render_structure("malo100", along=(0, 4), flip=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["worked", "convergence", "timing", "kappa", "chol", "toc",
                             "structures"]
    for name in which:
        globals()["fig_" + name]()
    print("figures written to", OUT.relative_to(ROOT))
