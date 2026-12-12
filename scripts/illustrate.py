"""Plot a common analytic orbit, its curvature, and the measured joint errors."""
from pathlib import Path
import csv
import json

import figstyle
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


OUT = Path("results/figures")
TEAL = "#00594f"
COPPER = "#a23e13"
INK = "#162e40"
SLATE = "#516477"
PALE = "#e7f2ef"


def clean(ax):
    ax.grid(False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color(SLATE)
    ax.tick_params(color=SLATE, labelcolor=INK, length=2.2, pad=2)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def save(fig, name):
    OUT.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT / (name + ".pdf"), facecolor="white", metadata={"CreationDate": None})
    plt.close(fig)


def orbit(data):
    p = data["parameters"]
    b = p["beta_over_beta_c"]
    rho = np.sqrt(b*b-1)
    xt = np.arcsinh(rho)
    energy = b**-2
    fig, axes = plt.subplots(1, 3, figsize=(figstyle.DOUBLE, 2.12))
    fig.subplots_adjust(left=.065, bottom=.22, top=.818, right=.985, wspace=.37)
    for ax, title in zip(axes, ("(a)  Barrier", "(b)  Periodic orbit", "(c)  Curvature on the orbit")):
        clean(ax)
        ax.set_title(title, fontsize=9, color=INK, loc="left", pad=9)
    ax = axes[0]
    x = np.linspace(-3.2, 3.2, 1001)
    v = np.cosh(x)**-2
    ax.fill_between(x, energy, v, where=v>energy, color=PALE, interpolate=True)
    ax.plot(x, v, color=INK, lw=1.5)
    ax.plot([-xt, xt], [energy]*2, ls=(0, (3, 2)), color=SLATE, lw=1)
    ax.text(0, .35, r"$E/V_0=1/4$", color=INK, ha="center", fontsize=7.4)
    for sign, label, c in ((-1, r"$x_-$", COPPER), (1, r"$x_+$", TEAL)):
        ax.plot(sign*xt, energy, "o", ms=5, mfc=c, mec="white", mew=.55)
        ax.text(sign*xt, .065, label, color=c, fontsize=8.5, ha="center")
    ax.set(xlim=(-3, 3), ylim=(0, 1.08), xticks=[-2,0,2],
           yticks=[0,.5,1], xlabel=r"Position $x/a$", ylabel=r"$V(x)/V_0$")
    f = np.linspace(0, 1, 1001)
    path = np.arcsinh(rho*np.cos(2*np.pi*f))
    for ax in axes[1:]:
        ax.axhline(0, color=SLATE, lw=.5, zorder=1)
        for t in (.25, .75):
            ax.axvline(t, color="#a8b8c5", lw=.65, ls=":", zorder=1)
        ax.set_xticks([0,.25,.5,.75,1], ["0", r"$1/4$", r"$1/2$", r"$3/4$", "1"])
        ax.set_xlim(-.025, 1.025)
        ax.set_xlabel(r"Imaginary time $\tau/(\beta\hbar)$")
    ax = axes[1]
    ax.plot(f, path, color=TEAL, lw=1.6)
    for t, pos, label, c in ((0, xt, r"$x_+$", TEAL), (.5, -xt, r"$x_-$", COPPER), (1, xt, r"$x_+$", TEAL)):
        ax.plot(t, pos, "o", ms=5, mfc=c, mec="white", mew=.55, clip_on=False, zorder=4)
        ax.text(.065 + .87*t, pos + (-.61 if pos>0 else .30), label, ha="center", va="center", fontsize=8, color=c)
    ax.set(ylim=(-1.55,1.55), yticks=[-1,0,1], ylabel=r"$x(\tau)/a$")
    ax.text(.5, 1.02, r"fit $K$ cosines", ha="center", va="center", color=TEAL)
    s = np.cosh(path)**-2
    w = 2*s - 3*s**2  # V''(x) / |V''(0)|
    ax = axes[2]
    ax.fill_between(f, 0, w, where=w<0, color="#f9e8dd", interpolate=True)
    ax.fill_between(f, 0, w, where=w>0, color=PALE, interpolate=True)
    ax.plot(f, w, color=INK, lw=1.35)
    ax.text(.5,-.4,"barrier", ha="center", color=COPPER, fontsize=7)
    ax.text(.5,-.53,"crossings", ha="center", color=COPPER, fontsize=7)
    ax.set(ylim=(-1.10,.48), yticks=[-1,-.5,0], ylabel=r"$V''(x(\tau))/|V''(0)|$")
    save(fig, "fig-orbit")


def joint(tol):
    with Path("results/csv/eckart-joint.csv").open() as stream:
        values = {(int(r["K"]),int(r["J"])): abs(float(r["signed_error"])) / tol
                  for r in csv.DictReader(stream) if int(r["negative_modes"]) == 1}
    ks, js = [16,20,24,28,33], [128,48,32,24,16]
    fig, ax = plt.subplots(figsize=(figstyle.SINGLE, 2.52))
    fig.subplots_adjust(left=.205, right=.985, bottom=.183, top=.827)
    ax.set(xlim=(-.5,4.5), ylim=(4.5,-.5), xlabel=r"Orbit coefficients $K$",
           ylabel=r"Hill cutoff $J$")
    ax.set_xticks(range(len(ks)), ks)
    ax.set_yticks(range(len(js)), js)
    ax.tick_params(length=0, pad=4, colors=INK)
    ax.spines[:].set_visible(False)
    ax.grid(False)
    for y, j in enumerate(js):
        for x, k in enumerate(ks):
            v = values[k,j]
            # Ratios near one receive an extra digit to distinguish the two sides.
            text = f"{v:.3f}" if .9 <= v <= 1.1 else f"{v:.2f}"
            if v < .005:
                text = r"$<0.005$"
            face, fg = (PALE, TEAL) if v<1 else ("#f8e6db", "#813716")
            if (k,j) == (20,24):
                face, fg = COPPER, "white"
            ax.add_patch(Rectangle((x-.49,y-.485),.98,.97,fc=face,ec="none"))
            ax.text(x,y,text,ha="center",va="center",color=fg,fontsize=8)
    for y, j in enumerate(js):
        for x, k in enumerate(ks):
            if values[k,j] >= 1:
                continue
            if x and values[ks[x-1],j] >= 1:
                ax.plot([x-.5]*2, [y-.5,y+.5], lw=1, color=INK)
            if y+1 < len(js) and values[k,js[y+1]] >= 1:
                ax.plot([x-.5,x+.5], [y+.5]*2, lw=1, color=INK)
    ax.text(0,1.095,r"$|\Delta\ln\kappa|\,/\,10^{-7}$",transform=ax.transAxes,
            fontsize=9, color=INK, ha="left",va="center")
    ax.text(1,1.095,r"$<1$ meets the target",transform=ax.transAxes,
            fontsize=8, color=TEAL,ha="right",va="center")
    save(fig, "fig-joint")


if __name__ == "__main__":
    figstyle.apply()
    data = json.loads(Path("results/checks/worked-eckart.json").read_text())
    orbit(data)
    joint(data["tolerance_log_kappa"])
