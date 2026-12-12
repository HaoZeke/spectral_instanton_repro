"""Normal modes of the exact Eckart instanton in Fourier and bead coordinates."""
import json
from pathlib import Path

import figstyle
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh_tridiagonal


def path(theta, rho):
    return np.arcsinh(rho*np.cos(theta))


def curvature(theta, rho):
    # V''(x)/|V''(0)| sampled on the exact orbit.
    s = np.cosh(path(theta, rho))**-2
    return 2*s - 3*s**2


def fourier(b, rho, j, theta):
    # Real cosines and sines are orthonormal in the period average.
    system = []
    w = curvature(theta, rho)
    for first, fn in [(0, np.cos), (1, np.sin)]:
        k = np.arange(first, j+1)
        basis = np.sqrt(2)*fn(theta[:, None]*k)
        if not first:
            basis[:, 0] = 1
        hill = np.diag((k/b)**2) + basis.T @ (w[:, None]*basis)/len(w)
        values, vectors = np.linalg.eigh(hill)
        system.extend(zip(values, (basis @ vectors).T))
    system.sort(key=lambda pair: pair[0])
    values = np.array([v for v, _ in system[:5]])
    vectors = np.array([u if u[1] > 0 else -u for _, u in system[:5]])
    return values, vectors


def beads(b, rho, n):
    # Reflect the finite-difference ring in time. The even basis includes
    # both turning points, where each neighbor contributes twice. The odd
    # basis vanishes at those points. Keep the continuum geometry fixed.
    h = 2*np.pi/n
    spring = (b*h)**-2
    diagonal = 2*spring + curvature(h*np.arange(n//2+1), rho)
    values = []
    for even in [True, False]:
        d = diagonal if even else diagonal[1:-1]
        e = np.full(len(d)-1, -spring)
        if even:
            e[[0, -1]] *= np.sqrt(2)
        values.extend(eigh_tridiagonal(d, e, eigvals_only=True, select="i", select_range=(0, 4)))
    return np.sort(values)[:5]


def plot(t, orbit, vectors, values):
    figstyle.apply()
    fig, axes = plt.subplots(1, 3, figsize=(figstyle.DOUBLE, 2.23), sharey=True)
    fig.subplots_adjust(left=.077, right=.985, bottom=.233, top=.80, wspace=.17)
    cases = [("(a) Unstable", "#a23e13"), ("(b) Time shift", "#516477"),
             ("(c) Stable", "#00594f")]
    for i, (ax, (title, color)) in enumerate(zip(axes, cases, strict=True)):
        v = vectors[i]/np.max(np.abs(vectors[i]))
        ax.axhline(0, color="#a6b9c3", lw=.65)
        for x in [.25, .75]:
            ax.axvline(x, color="#bdcbd3", ls=":", lw=.75)
        ax.plot(t, v, color=color, lw=1.6)
        ax.plot(t, orbit/max(orbit), color="#162e40", lw=1, ls=(0, (3, 2)))
        ax.set_title(title, fontsize=9, loc="left", color=color, pad=11)
        lam = r"$\lambda=0$" if i == 1 else rf"$\lambda={values[i]:.3f}$"
        ax.text(.5, .985, lam, color=color, ha="center", va="top",
                transform=ax.transAxes, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(False)
        ax.tick_params(length=2.2)
        ax.set(xlim=(0, 1), ylim=(-1.19, 1.53), xticks=[0, .25, .5, .75, 1],
               xticklabels=["0", r"$1/4$", r"$1/2$", r"$3/4$", "1"], yticks=[-1, 0, 1])
    axes[0].set_ylabel("Normalized amplitude")
    fig.text(.53, .028, r"Imaginary time $\tau / (\beta\hbar)$", ha="center", fontsize=8)
    fig.savefig("results/figures/fig-modes.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    data = json.loads(Path("results/checks/worked-eckart.json").read_text())
    b = data["parameters"]["beta_over_beta_c"]
    rho = data["parameters"]["rho"]
    if not np.isclose(b, 2) or not np.isclose(rho**2, b**2-1):
        raise ValueError("the illustration requires the worked Eckart barrier")
    theta = 2*np.pi*np.arange(2048)/2048
    orbit = path(theta, rho)
    phase = -rho*np.sin(theta)/np.cosh(orbit)
    phase /= np.sqrt(np.mean(phase**2))
    values, vectors = fourier(b, rho, 32, theta)
    overlap = abs(float(np.mean(vectors[1]*phase)))
    if not (values[0] < -1e-6 and abs(values[1]) < 1e-10
            and values[2] > 1e-6 and overlap > 1-1e-11):
        raise ValueError("the negative and translation modes must be resolved")
    refined, _ = fourier(b, rho, 64, theta)
    grid = {n: beads(b, rho, n) for n in (256, 512, 1024)}
    extrapolated = (4*grid[1024] - grid[512])/3
    difference = max(abs(extrapolated-values))
    if difference >= 1e-7 or max(abs(values-refined)) >= 1e-10:
        raise ValueError(f"unresolved Hill modes {values}, {refined}, {extrapolated}")
    result = dict(J=32, eigenvalues=values.tolist(), phase_overlap=overlap,
                  J64=refined.tolist(), bead_grid={n: v.tolist() for n, v in grid.items()},
                  extrapolated=extrapolated.tolist(), max_difference=difference)
    Path("results/checks/eckart-modes.json").write_text(json.dumps(result, indent=2)+"\n")
    t = np.linspace(0, 1, len(orbit)+1)
    paths = np.array([orbit, *vectors])
    paths = np.column_stack((paths, paths[:, 0]))
    np.savetxt("results/csv/eckart-modes.csv", np.column_stack((t, paths.T)), delimiter=",",
               comments="", header="period_fraction,x_over_a,unstable,phase,stable1,stable2,stable3")
    plot(t, paths[0], paths[1:], values)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
