"""Write every printed number of the manuscript and the Supporting Information.

    pixi run full

Outputs, all generated from the records in data/:
  numbers.tex      one \\defV{key}{...} line per printed number, read by \\V{key}
  tables/*.tex     the bodies of the tables
  results/csv/*.csv   the same results at full precision

Rounding rules, stated once in the Computational details:
  - a wall time, and a ratio of wall times, is rounded at the decade of the
    width of its interval;
  - a relative error is printed to two significant figures;
  - an uncertainty keeps two digits when its leading digit is 1 or 2 and one
    digit otherwise, and the value is rounded at the same decade.
"""
import csv
import json
import math
import re
import sys
from decimal import Decimal, ROUND_HALF_UP, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "records" / "data"
sys.path.insert(0, str(ROOT / "scripts" / "si" / "src"))
from stats import MIN_SAMPLES  # noqa: E402
from spectral import KB_DEFAULT  # noqa: E402
TABLES = ROOT / "results" / "tables"
CSVDIR = ROOT / "results" / "csv"
WIDTH = 72

V = {}


def put(key, tex):
    if key in V:
        raise KeyError(f"number key {key} defined twice")
    V[key] = tex


def load(name):
    return json.loads((DATA / name).read_text())


def tsv():
    rows = {}
    for line in (DATA / "records" / "numbers-v13g.tsv").read_text().splitlines()[1:]:
        key, value, *_ = line.split("\t")
        rows[key] = value
    return rows


# --- rounding -------------------------------------------------------------------

def dec(x):
    if isinstance(x, Decimal):
        return x
    if isinstance(x, str):
        return Decimal(x.strip('"'))
    return Decimal(repr(float(x)))


def quant(x, e):
    """Round x to a multiple of 10**e, halves away from zero."""
    return dec(x).quantize(Decimal(1).scaleb(e), rounding=ROUND_HALF_UP)


def plain(d):
    return format(d, "f")


def lead(x):
    return math.floor(math.log10(abs(float(x))))


def num(s):
    return rf"\num{{{s}}}"


def sig(x, sf):
    """x rounded to sf significant figures, as a plain decimal string."""
    e = lead(x) - sf + 1
    r = quant(x, e)
    if r != 0 and lead(r) > lead(x):
        r = quant(x, e + 1)
    return plain(r)


def sci_str(x, sf=2, sign=False):
    d = dec(x)
    if d == 0:
        return "0"
    e = lead(d)
    m = quant(abs(d) / Decimal(10) ** e, 1 - sf)
    if m >= 10:
        e += 1
        m = quant(abs(d) / Decimal(10) ** e, 1 - sf)
    s = "-" if d < 0 else ("+" if sign else "")
    return f"{s}{plain(m)}e{e}"


def sci(x, sf=2, sign=False):
    return num(sci_str(x, sf, sign))


def fixed(x, sf):
    return num(sig(x, sf))


def unc_exponent(half):
    """Decade at which a value with this uncertainty is rounded."""
    h = dec(half)
    e = lead(h)
    first = int(abs(h) / Decimal(10) ** e)
    e_round = e - 1 if first in (1, 2) else e
    if lead(quant(h, e_round)) > e:
        e_round += 1
    return e_round


def with_unc(mid, half, scientific=None):
    """value(uncertainty) in the compact form, e.g. 93922.5855(13)."""
    e_round = unc_exponent(half)
    u = quant(half, e_round)
    digits = str(int(u / Decimal(10) ** e_round))
    if scientific is None:
        scientific = abs(float(mid)) >= 1e6
    if scientific:
        E = lead(mid)
        m = quant(dec(mid) / Decimal(10) ** E, e_round - E)
        return num(f"{plain(m)}({digits})e{E}")
    return num(f"{plain(quant(mid, e_round))}({digits})")


def interval_exponent(lo, hi):
    return lead(float(hi) - float(lo))


def order_interval(samples):
    """The 3rd and 9th of eleven stored samples."""
    s = sorted(samples)
    assert len(s) == 11, len(s)
    return s[2], s[8]


def type7_ends(samples):
    """Hyndman-Fan type-7 quartiles of the stored samples.

    The plotting positions are h = 1 + (n - 1) p. numpy's linear method
    interpolates between the neighbouring order statistics. Fewer than
    six samples have no type-7 interquartile range in this paper.
    """
    x = np.sort(np.asarray(samples, dtype=np.float64))
    if x.size < MIN_SAMPLES:
        raise ValueError(f"at least six samples are required, got {x.size}")
    q1, q3 = np.quantile(x, (0.25, 0.75), method="linear")
    return float(q1), float(q3)


def constants_table():
    """Rows of CONSTANTS.tsv keyed by the constant column."""
    rows = {}
    for line in (ROOT / "CONSTANTS.tsv").read_text().splitlines()[1:]:
        if not line.strip():
            continue
        parts = line.split("\t")
        rows[parts[0]] = parts[1]
    return rows


def with_iqr(median, lo, hi):
    """Median and type-7 interquartile range, in the unit prose_time chooses."""
    point, span = prose_time(median, lo, hi)
    return f"{point} ({span})"


def interval_ends(block):
    """Type-7 quartile ends, or the stored bootstrap ends when the block has them."""
    if "q1_type7" in block:
        return block["q1_type7"], block["q3_type7"]
    return block["bootstrap_95_low"], block["bootstrap_95_high"]


def ordinal(n):
    """English ordinal of a positive integer: 3rd, 9th, 11th."""
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def coverage(n, low_rank, high_rank):
    """P(x_(low) <= median <= x_(high)) for n continuous samples, as a fraction."""
    below = sum(math.comb(n, k) for k in range(low_rank))
    above = sum(math.comb(n, k) for k in range(high_rank, n + 1))
    return Fraction(2**n - below - above, 2**n)


def mann_whitney(a, b):
    """U of a against b and its exact two-sided p-value, for samples without ties.

    The null distribution of U is counted over the C(n+m, n) orderings of
    the pooled samples.
    """
    n, m = len(a), len(b)
    assert len(set(a) | set(b)) == n + m
    u = sum(1 for x in a for y in b if x > y)
    # ways[i][j][k]: orderings of i values of a and j of b with U = k. The
    # largest value either comes from a, above all j values of b, or from b.
    ways = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0 or j == 0:
                ways[i][j] = [1]
                continue
            from_a = [0] * j + ways[i - 1][j]
            from_b = ways[i][j - 1] + [0] * (len(from_a) - len(ways[i][j - 1]))
            ways[i][j] = [p + q for p, q in zip(from_a, from_b)]
    dist = ways[n][m]
    total = sum(dist)
    tail = sum(dist[: min(u, n * m - u) + 1])
    return u, min(Fraction(1), Fraction(2 * tail, total))


def time_parts(median, lo, hi):
    e = interval_exponent(lo, hi)
    return quant(median, e), quant(lo, e), quant(hi, e), e


def prose_time(median, lo, hi):
    """\\qty and \\qtyrange in ms below one second and in s above."""
    m, l, h, e = time_parts(median, lo, hi)
    scale = 3 if float(median) < 1.0 else 0
    unit = r"\milli\second" if scale else r"\second"
    f = lambda d: plain(quant(d * Decimal(10) ** scale, e + scale))
    return (rf"\qty{{{f(m)}}}{{{unit}}}",
            rf"\qtyrange{{{f(l)}}}{{{f(h)}}}{{{unit}}}")


def table_time(median, lo, hi):
    m, l, h, _ = time_parts(median, lo, hi)
    return num(plain(m)), rf"\numrange{{{plain(l)}}}{{{plain(h)}}}"


def ratio_parts(top, bottom):
    """Ratio of two medians, with the ratio of the interval ends as its range."""
    mid = top[0] / bottom[0]
    lo = top[1] / bottom[2]
    hi = top[2] / bottom[1]
    e = interval_exponent(lo, hi)
    return quant(mid, e), quant(lo, e), quant(hi, e)


def status(rel, half_width, tol):
    if abs(rel) + half_width <= tol:
        return "meets"
    if abs(rel) - half_width > tol:
        return "misses"
    return "undecided"


def slope(xs, ys):
    return float(np.polyfit(np.asarray(xs, float), np.asarray(ys, float), 1)[0])


def bracket_pair(errs, tol):
    """Indices of the two samples on either side of tol, or of the last two.

    The later sample is the first from which every error is within tol.
    """
    within = [k for k in range(len(errs)) if all(abs(e) <= tol for e in errs[k:])]
    if within:
        assert within[0] > 0
        return within[0] - 1, within[0]
    return len(errs) - 2, len(errs) - 1


def pair_slope(xs, errs, i, j):
    """Slope of ln|err| against x between samples i and j."""
    return (math.log(abs(errs[j])) - math.log(abs(errs[i]))) / (xs[j] - xs[i])


# --- table writer ---------------------------------------------------------------

def row(cells, end=r" \\"):
    """One table row, broken after a cell so that no line passes WIDTH.

    A cell too long for one line is broken at its spaces, which TeX reads as
    single spaces.
    """
    lines, cur = [], ""
    for i, c in enumerate(cells):
        piece = c + (" & " if i < len(cells) - 1 else end)
        if cur.strip() and len(cur) + len(piece.rstrip()) > WIDTH:
            lines.append(cur.rstrip())
            cur = "  "
        if len(cur) + len(piece.rstrip()) <= WIDTH:
            cur += piece
            continue
        for word in piece.rstrip().split(" "):
            if cur.strip() and len(cur) + len(word) > WIDTH:
                lines.append(cur.rstrip())
                cur = "  "
            cur += word + " "
    lines.append(cur.rstrip())
    for line in lines:
        assert len(line) <= WIDTH, line
    return "\n".join(lines)


TEX_ESCAPE = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
              "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
              "^": r"\textasciicircum{}"}


def tex_text(s):
    """Escape a shell command or file name for \\texttt."""
    return "".join(TEX_ESCAPE.get(ch, ch) for ch in s)


def write_table(name, rows):
    TABLES.mkdir(exist_ok=True)
    text = "% Generated by scripts/make_numbers.py from data/. Do not edit.\n"
    (TABLES / f"{name}.tex").write_text(text + "\n".join(rows) + "\n")


def write_csv(name, header, rows):
    CSVDIR.mkdir(parents=True, exist_ok=True)
    with open(CSVDIR / f"{name}.csv", "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([repr(x) if isinstance(x, float) else x for x in r])


# --- the tolerance and the reference --------------------------------------------

def check_interleaved(h):
    """Six fresh-process samples. The median is the mean of the 3rd and the 4th."""
    blocks = [h["spectral"][T]["wall_s"] for T in ("150", "300")]
    blocks += [m["wall_s"] for case in h["cases"].values() for m in case["methods"].values()]
    for b in blocks:
        s = list(b["samples_sorted"])
        assert b["n"] == len(s) == 6, b["n"]
        assert b["median"] == (s[2] + s[3]) / 2.0
        assert b["q1_type7"] <= b["median"] <= b["q3_type7"]
        assert b["iqr"] == b["q3_type7"] - b["q1_type7"]
    return 6


def cbe_ref():
    """H + CH4 reference: the jet-Hessian bead ladder, records/cbe-jet-ring.json."""
    return load("records/cbe-jet-ring.json")["reference"]


def tolerance_and_reference():
    h = load("h2h-analytic.json")
    ring = load("records/cbe-jet-ring.json")
    spec = load("cbe-analytic.json")
    tol = spec["t150"]["score"]["cutoff_tolerance"]
    assert tol == spec["t300"]["score"]["cutoff_tolerance"]
    put("tol", sci(tol, 1))
    half = {}
    for T in ("150", "300"):
        ref = cbe_ref()[T]
        assert ref["beta"] == h["cases"][T]["beta"], T
        mid = ref["kappa_mid"]
        hw = 0.5 * (ref["kappa_high"] - ref["kappa_low"]) / mid
        half[T] = hw
        put(f"hw{T}", sci(hw, 2))
        put(f"ref{T}", with_unc(mid, 0.5 * (ref["kappa_high"] - ref["kappa_low"])))
        # The finite-difference ladder this reference replaces.
        fd = h["reference"][T]
        fd_mid = fd["kappa_mid"]
        put(f"fdShift{T}", sci(fd_mid / mid - 1.0, 2, sign=True))
        put(f"fdHw{T}", sci(0.5 * (fd["kappa_high"] - fd["kappa_low"]) / fd_mid, 2))
        put(f"fdShiftOverHw{T}", fixed(abs(fd_mid / mid - 1.0) / (0.5 * (fd["kappa_high"] - fd["kappa_low"]) / fd_mid), 1))
        rungs = ring["record_beta"][T]["rungs"]
        put(f"ringFirst{T}", num(str(rungs[0]["N"])))
        put(f"ringLast{T}", num(str(rungs[-1]["N"])))
        put(f"ringLastSec{T}", num(str(round(rungs[-1]["seconds"]))))
        put(f"ringMaxGrad{T}", sci(max(r["gradient"] for r in rungs), 1))
    put("ringCpus", num(str(ring["node_cpus"])))
    # The timed frozen-Hessian ladder against the jet rungs of the same size.
    for T in ("300", "150"):
        jet = {r["N"]: r["kappa"] for r in ring["record_beta"][T]["rungs"]}
        lv = h["cases"][T]["methods"]["ffmi"]["levels"]
        dev = [abs(x["kappa"] / jet[x["N"]] - 1.0) for x in lv if x["N"] in jet and x["N"] >= 128]
        put(f"beadLevelDev{T}", sci(max(dev), 1))
    rows = []
    for T in ("300", "150"):
        ref = cbe_ref()[T]
        rows.append(row([T, num(repr(float(ref["kappa_low"]))), num(repr(float(ref["kappa_high"]))),
                         num(repr(float(ref["kappa_mid"]))), sci(half[T], 4)]))
    write_table("si-ref", rows)
    # The finest references are the two H + CH4 ladders and the
    # malonaldehyde ladder; the bar is the smallest power of ten above all
    # three half-widths. With jet Hessians on H + CH4 the widest is
    # malonaldehyde.
    lo, hi = (dec(v) for v in load("records/kappa-bound.json")["kappa_inf"])
    hw_malo = float((hi - lo) / (hi + lo))
    worst = max(max(half.values()), hw_malo)
    assert worst == hw_malo
    assert 10 ** math.ceil(math.log10(worst)) == tol
    put("hwMaxFour", sci(worst, 4))
    put("tolOverHw150", fixed(tol / half["150"], 2))
    put("tolOverHw300", fixed(tol / half["300"], 2))
    put("tolHalf", sci(tol / 2, 1))
    n_block = check_interleaved(h)
    put("nBlock", num(str(n_block)))
    put("timeSeed", num(str(load("records/block.json")["seed"])))
    return tol, half


# --- H + CH4 head-to-head -------------------------------------------------------

H2H = (
    ("spec", "spectral"),
    ("ipi", "i-PI 3.3.1"),
    ("bead", "bead ladder"),
    ("newton", "bead Newton"),
    ("nk", r"Newton--Krylov"),
)


def h2h_records(tol, half):
    h = load("h2h-analytic.json")
    spec = load("cbe-analytic.json")
    out = {}
    for T in ("300", "150"):
        mid = cbe_ref()[T]["kappa_mid"]
        fd_mid = h["reference"][T]["kappa_mid"]
        rec = {}
        s = spec["t" + T]
        lo, hi = interval_ends(s["wall_time"])
        rec["spec"] = dict(median=s["wall_time"]["median"], lo=lo, hi=hi,
                           kappa=s["score"]["kappa"], rel=s["score"]["kappa"] / mid - 1.0,
                           hess=s["calls"]["hessian"], samples=s["wall_time"]["samples"])
        # The stored error is against the finite-difference ladder.
        assert abs(s["score"]["kappa"] / fd_mid - 1.0 - s["relative_to_analytic_ladder"]) < 1e-15
        assert h["spectral"][T]["wall_s"]["samples_sorted"] == sorted(s["wall_time"]["samples"])
        ipi = load(f"ipi_eleven_{T}.json")
        lo, hi = type7_ends(ipi["time"]["samples"])
        # Hundredths of the type-7 ends, pinned in CONSTANTS.tsv.
        pinned = constants_table()
        assert (plain(quant(lo, -2)), plain(quant(hi, -2))) == (
            pinned[f"i-PI {T} K type-7 q1 hundredths"],
            pinned[f"i-PI {T} K type-7 q3 hundredths"],
        ), (T, lo, hi)
        kap = ipi["kappa_inf_samples"]
        assert len(set(kap)) == 1
        rec["ipi"] = dict(median=ipi["time"]["median"], lo=lo, hi=hi, kappa=kap[0],
                          rel=kap[0] / mid - 1.0, hess=None, samples=ipi["time"]["samples"])
        for key, name in (("bead", "ffmi"), ("newton", "plain_newton"), ("nk", "newton_krylov")):
            m = h["cases"][T]["methods"][name]
            lo, hi = interval_ends(m["wall_s"])
            assert abs(m["kappa"] / fd_mid - 1.0 - m["relative_to_ladder_mid"]) < 1e-12, (T, key)
            rec[key] = dict(median=m["wall_s"]["median"], lo=lo, hi=hi, kappa=m["kappa"],
                            rel=m["kappa"] / mid - 1.0, hess=m["calls"]["hessian"],
                            beads=m.get("beads"), samples=m["wall_s"]["samples"])
        for key, r in rec.items():
            r["status"] = status(r["rel"], half[T], tol)
        out[T] = rec
    return out


def h2h_numbers(tol, half):
    rec = h2h_records(tol, half)
    spec = load("cbe-analytic.json")
    h = load("h2h-analytic.json")
    n_block = check_interleaved(h)
    n_ipi = len(load("ipi_eleven_150.json")["time"]["samples"])
    rows, csv_rows = [], []
    for T in ("300", "150"):
        for key, label in H2H:
            r = rec[T][key]
            assert len(r["samples"]) == (n_ipi if key == "ipi" else n_block)
            pw, pr = prose_time(r["median"], r["lo"], r["hi"])
            tw, tr = table_time(r["median"], r["lo"], r["hi"])
            put(f"w.{key}{T}", pw)
            put(f"wr.{key}{T}", pr)
            put(f"e.{key}{T}", sci(r["rel"], 2, sign=True))
            put(f"ea.{key}{T}", sci(abs(r["rel"]), 2))
            put(f"s.{key}{T}", r["status"])
            hess = r["hess"]
            if hess is not None:
                put(f"h.{key}{T}", num(str(hess)))
            name = label
            if key == "nk":
                name = rf"{label}, \(N={r['beads']}\)"
            rows.append(row([name, T, tw, tr, num(str(hess)) if hess is not None else "none",
                             sci(r["rel"], 2, sign=True), r["status"]]))
            csv_rows.append([key, int(T), r["median"], r["lo"], r["hi"],
                             r["kappa"], r["rel"], hess if hess is not None else "", r["status"]])
        if T == "300":
            rows.append(r"\addlinespace")
    write_table("h2h", rows)
    full = []
    for T in ("300", "150"):
        for key, label in H2H:
            r = rec[T][key]
            full.append(row([label, T, num(repr(float(r["kappa"]))), sci(r["rel"], 5, True),
                             num(sig(r["median"], 5)), num(sig(r["lo"], 5)),
                             num(sig(r["hi"], 5))]))
        if T == "300":
            full.append(r"\addlinespace")
    write_table("si-h2h", full)
    write_csv("h2h", ["method", "T_K", "wall_median_s", "wall_low_s", "wall_high_s",
                      "kappa", "relative_error", "hessians", "status"], csv_rows)

    # Exact two-sided Mann-Whitney test of each method's times against the
    # spectral times at the same temperature.
    rows, csv_rows = [], []
    ps_eq, ps_ipi = [], []
    for T in ("300", "150"):
        sp = rec[T]["spec"]["samples"]
        for key, label in H2H[1:]:
            other = rec[T][key]["samples"]
            u, p = mann_whitney(other, sp)
            # Every spectral run beats every run of i-PI and of the two bead ladders.
            assert key == "nk" or u == len(other) * len(sp), (T, key, u)
            (ps_ipi if key == "ipi" else ps_eq).append((u, p))
            faster = "spectral" if 2 * u > len(other) * len(sp) else label
            rows.append(row([label, T, num(str(u)), sci(float(p), 2), faster]))
            csv_rows.append([key, int(T), u, float(p), str(p)])
        if T == "300":
            rows.append(r"\addlinespace")
    write_table("si-mw", rows)
    write_csv("h2h-mann-whitney", ["method", "T_K", "U_method_over_spectral", "p_two_sided",
                                   "p_exact"], csv_rows)
    # No overlap: U is 0 or n*m, and p is the smallest value the test can give.
    floor = Fraction(2, math.comb(2 * n_block, n_block))
    assert all(u in (0, n_block * n_block) and p == floor for u, p in ps_eq)
    put("mw.p", sci(float(ps_eq[0][1]), 2))
    put("mw.pDen", num(str(math.comb(2 * n_block, n_block))))
    floor_ipi = Fraction(2, math.comb(n_block + n_ipi, n_block))
    assert all(u in (0, n_block * n_ipi) and p == floor_ipi for u, p in ps_ipi)
    put("mw.pIpi", sci(float(ps_ipi[0][1]), 2))
    put("mw.pDenIpi", num(str(math.comb(n_block + n_ipi, n_block))))
    put("nIpi", num(str(n_ipi)))

    for T in ("300", "150"):
        sp, ip = rec[T]["spec"], rec[T]["ipi"]
        m, l, hgh = ratio_parts((ip["median"], ip["lo"], ip["hi"]), (sp["median"], sp["lo"], sp["hi"]))
        put(f"spd{T}", num(plain(m)))
        put(f"spdr{T}", rf"\numrange{{{plain(l)}}}{{{plain(hgh)}}}")
        bead = rec[T]["bead"]
        m, l, hgh = ratio_parts((bead["median"], bead["lo"], bead["hi"]),
                                (sp["median"], sp["lo"], sp["hi"]))
        put(f"beadOverSpec{T}", num(plain(m)))
        put(f"newtonHessOverSpec{T}", fixed(rec[T]["newton"]["hess"] / sp["hess"], 2))
        put(f"beadHessOverSpec{T}", fixed(rec[T]["bead"]["hess"] / sp["hess"], 2))
        s = spec["t" + T]
        put(f"cut{T}", num(str(s["score"]["modes"])))
        put(f"cos{T}", num(str(s["runs"][0]["cosine_modes"])))
        tried = [x["modes"] for x in s["score"]["cutoff_tried"]]
        assert s["score"]["cutoff_tried"][-1]["test_met"]
        put(f"cutTried{T}", ", ".join(str(x) for x in tried[:-1]))
        put(f"cutBound{T}", sci(s["score"]["cutoff_bound"], 1))
        put(f"third{T}", sci(abs(s["score"]["third_order"]), 1))
        pd, _ = prose_time(s["det_seconds"]["median"], *interval_ends(s["det_seconds"]))
        pt, _ = prose_time(s["tail_seconds"]["median"], *interval_ends(s["tail_seconds"]))
        put(f"det{T}", pd)
        put(f"tail{T}", pt)
        nk = rec[T]["nk"]
        put(f"nkBeads{T}", num(str(nk["beads"])))
        # i-PI rungs against our rungs at equal bead number
        ipi = load(f"ipi_eleven_{T}.json")["runs"][0]["ladder"]
        ours = {lv["N"]: lv["kappa"] for lv in h["cases"][T]["methods"]["ffmi"]["levels"]}
        common = [r_ for r_ in ipi if r_["full_beads"] in ours]
        offs = [r_["kappa"] / ours[r_["full_beads"]] - 1.0 for r_ in common]
        put(f"ipiOffset{T}", sci(offs[-1], 2, sign=True))
        put(f"ipiOffsetN{T}", num(str(common[-1]["full_beads"])))
        put(f"ipiRings{T}", ", ".join(str(r_["full_beads"]) for r_ in ipi))
        put(f"m0{T}", num(str(h["cases"][T]["m0"])))
        top = h["cases"][T]["methods"]["ffmi"]["levels"][-1]
        put(f"ringTopN{T}", num(str(top["N"])))
        put(f"ringTop{T}", sci(abs(top["kappa"] / cbe_ref()[T]["kappa_mid"] - 1.0), 2))
    put("hessStep", rf"\qty{{{sci_str(h['hessian_step_bohr'], 1)}}}{{\Bohr}}")
    return rec


# --- worked example -------------------------------------------------------------

def worked_numbers():
    w = load("worked-eckart.json")
    p, cf, tol = w["parameters"], w["closed_form"], w["tolerance_log_kappa"]
    put("wk.alpha", num(sig(p["alpha"], 2)))
    put("wk.b", num(sig(p["beta_over_beta_c"], 1)))
    put("wk.kappa", fixed(cf["kappa"], 6))
    put("wk.S", num(sig(cf["action_from_top"], 1)))
    put("wk.B", num(sig(cf["b_int"], 2)))
    put("wk.eta", fixed(p["eta"], 3))
    put("wk.twoEta", fixed(2 * p["eta"], 3))
    de, al = w["spectral_dealiased"], w["spectral_aliased"]
    by = lambda rows, K: next(r for r in rows if r["K"] == K)
    meets = lambda rows: min(r["K"] for r in rows if abs(r["abs_error_log_kappa"]) <= tol
                             and all(abs(q["abs_error_log_kappa"]) <= tol for q in rows if q["K"] >= r["K"]))
    k_de, k_al = meets(de), meets(al)
    put("wk.Kmeet", num(str(k_de)))
    put("wk.KmeetAl", num(str(k_al)))
    put("wk.Kextra", num(str(k_al - k_de)))
    put("wk.Mmeet", num(str(by(de, k_de)["M_quad"])))
    below = max(r["K"] for r in de if r["K"] < k_de)
    put("wk.Kbelow", num(str(below)))
    put("wk.eMeet", sci(abs(by(de, k_de)["abs_error_log_kappa"]), 2))
    put("wk.eBelow", sci(abs(by(de, below)["abs_error_log_kappa"]), 2))
    put("wk.fine", num(str(w["fine_quadrature_nodes"])))
    put("wk.resDe", sci(by(de, k_de)["projected_residual"], 2))
    put("wk.resAl", sci(by(al, k_de)["projected_residual"], 2))
    put("wk.gridRes", sci(max(by(de, k_de)["newton_residuals"][-1], by(al, k_de)["newton_residuals"][-1]), 1))
    # Every rate is measured between the two samples on either side of the
    # tolerance, or between the last two when a curve never reaches it.
    ks = [r["K"] for r in de]
    i, j = bracket_pair([r["abs_error_log_kappa"] for r in de], tol)
    assert (ks[i], ks[j]) == (below, k_de)
    ratios = [abs(by(al, K)["abs_error_log_kappa"] / by(de, K)["abs_error_log_kappa"]) for K in (below, k_de)]
    put("wk.ratioLo", num(str(int(round(min(ratios))))))
    put("wk.ratioHi", num(str(int(round(max(ratios))))))
    rate = lambda rows: -pair_slope(ks, [r["abs_error_log_kappa"] for r in rows], i, j)
    put("wk.rateLogk", fixed(rate(de), 3))
    put("wk.rateLogkAl", fixed(rate(al), 3))
    put("wk.Mref", num(str(w["hill_reference_cutoff"])))
    hc = w["hill_cutoff"]
    js = [math.log(r["M"]) for r in hc]
    names = (("trunc", "truncated"), ("closure", "closure"), ("lead", "closure_lead_tail"),
             ("two", "closure_two_term_tail"), ("exact", "closure_exact_tail"))
    for short, key in names:
        errs = [r[key] for r in hc]
        a, b = bracket_pair(errs, tol)
        put(f"wk.hillExp.{short}", fixed(pair_slope(js, errs, a, b), 2))
        ok = [r["M"] for r in hc if all(abs(q[key]) <= tol for q in hc if q["M"] >= r["M"])]
        put(f"wk.hillMeet.{short}", num(str(min(ok))) if ok else "none")
    put("wk.hillLast.trunc", sci(abs(hc[-1]["truncated"]), 2))
    put("wk.hillLastJ", num(str(hc[-1]["M"])))
    beads = w["beads"]
    errs = [b["abs_error_log_kappa"] for b in beads]
    a, b = bracket_pair(errs, tol)
    # The text says that no ring meets the tolerance.
    assert all(abs(e) > tol for e in errs) and b == len(errs) - 1
    put("wk.beadFitLo", num(str(beads[a]["N"])))
    k_conv = len(w["converged_coefficients"])
    put("wk.Kconv", num(str(k_conv)))
    put("wk.Mconv", num(str(2 * k_conv)))
    put("wk.beadSlope", fixed(pair_slope([math.log(q["N"]) for q in beads], errs, a, b), 3))
    last = beads[-1]
    put("wk.beadLastN", num(str(last["N"])))
    put("wk.beadLast", sci(abs(last["abs_error_log_kappa"]), 2))
    need = last["N"] * math.sqrt(abs(last["abs_error_log_kappa"]) / tol)
    put("wk.beadNeed", num(sig(need, 2)))
    rich = w["beads_extrapolated"]
    first_ok = min(r["N"] for r in rich if abs(r["abs_error_log_kappa"]) <= tol)
    put("wk.richErr", sci(abs(next(r for r in rich if r["N"] == first_ok)["abs_error_log_kappa"]), 2))
    put("wk.richRungs", ", ".join(str(n) for n in (first_ok // 4, first_ok // 2, first_ok)))

    rows, csv_rows = [], []
    for d, a in zip(de, al):
        rows.append(row([str(d["K"]), sci(d["abs_error_log_kappa"], 2, True),
                         sci(d["projected_residual"], 1), sci(a["abs_error_log_kappa"], 2, True),
                         sci(a["projected_residual"], 1)]))
        csv_rows.append([d["K"], d["abs_error_log_kappa"], d["action_error"], d["coefficient_error"],
                         d["projected_residual"], a["abs_error_log_kappa"], a["action_error"],
                         a["coefficient_error"], a["projected_residual"]])
    write_table("si-worked-orbit", rows)
    write_csv("worked-orbit", ["K", "dealiased_dlogk", "dealiased_dS", "dealiased_dc",
                               "dealiased_projected_residual", "aliased_dlogk", "aliased_dS",
                               "aliased_dc", "aliased_projected_residual"], csv_rows)
    rows, csv_rows = [], []
    for r in hc:
        rows.append(row([str(r["M"])] + [sci(r[k], 2, True) for _, k in names]))
        csv_rows.append([r["M"]] + [r[k] for _, k in names])
    write_table("si-worked-hill", rows)
    write_csv("worked-hill", ["J"] + [k for _, k in names], csv_rows)
    rows, csv_rows = [], []
    rich_by = {r["N"]: r for r in rich}
    for b in beads:
        e3 = rich_by.get(b["N"])
        rows.append(row([str(b["N"]), sci(b["abs_error_log_kappa"], 2, True),
                         sci(e3["abs_error_log_kappa"], 2, True) if e3 else "none"]))
        csv_rows.append([b["N"], b["abs_error_log_kappa"], e3["abs_error_log_kappa"] if e3 else ""])
    write_table("si-worked-beads", rows)
    write_csv("worked-beads", ["N", "dlogk", "dlogk_three_rung"], csv_rows)


# --- temperature curve ----------------------------------------------------------

def cost_arm(name):
    """Type-7 summary of one arm, or None when that arm has not been retimed."""
    path = DATA / "records" / "costs.json"
    if not path.exists():
        return None
    arm = json.loads(path.read_text())["arms"].get(name)
    if arm is None:
        return None
    if int(arm["n"]) < MIN_SAMPLES:
        raise ValueError(f"{name} has {arm['n']} samples")
    return arm


def curve_numbers(h2h):
    c = load("cbe_curve_inf.json")
    href = cbe_ref()
    wall = cost_arm("curve")
    if wall is None:
        raise RuntimeError("cv.wall has no interleaved record")
    put("cv.wall", with_iqr(wall["median"], wall["q1_type7"], wall["q3_type7"]))
    put("cv.hess", num(str(c["calls"]["hessian"])))
    put("cv.grad", num(str(c["calls"]["gradient"])))
    put("cv.Tc", rf"\qty{{{sig(c['Tc'], 4)}}}{{\kelvin}}")
    pts = c["points"]
    inst = [p for p in pts if p["branch"] == "instanton"]
    put("cv.Npath", num(str(inst[0]["N_path"])))
    put("cv.Tlo", rf"\qty{{{sig(min(p['T'] for p in inst), 3)}}}{{\kelvin}}")
    put("cv.Thi", rf"\qty{{{sig(max(p['T'] for p in inst), 3)}}}{{\kelvin}}")
    put("cv.maxRelHw", sci(max(p["relative_half_width"] for p in inst), 2))
    for T in ("300", "150"):
        p = next(q for q in inst if q["T"] == float(T))
        put(f"cv.agree{T}", sci(abs(p["kappa_inf"] / href[T]["kappa_mid"] - 1.0), 2))
    sad = sorted((p for p in pts if p["branch"] == "saddle"), key=lambda p: p["T"])
    put("cv.poleGap", fixed(sad[0]["pi_minus_theta"], 2))
    put("cv.poleT", rf"\qty{{{sig(sad[0]['T'], 3)}}}{{\kelvin}}")
    put("cv.gap1", fixed(sad[1]["pi_minus_theta"], 2))
    put("cv.gap2", fixed(sad[2]["pi_minus_theta"], 2))
    put("cv.T1", rf"\qty{{{sig(sad[1]['T'], 3)}}}{{\kelvin}}")
    put("cv.T2", rf"\qty{{{sig(sad[2]['T'], 3)}}}{{\kelvin}}")
    rows, csv_rows = [], []
    for p in sorted(inst, key=lambda p: p["T"]):
        rows.append(row([sig(p["T"], 3), "instanton",
                         with_unc(p["kappa_inf"], p["half_width"])]))
        csv_rows.append([p["T"], "instanton", p["kappa_inf"], p["kappa_low"], p["kappa_high"]])
    for p in sad[1:]:
        rows.append(row([sig(p["T"], 3), r"\(\theta/\sin\theta\)", fixed(p["kappa_harmonic"], 4)]))
        csv_rows.append([p["T"], "theta/sin(theta)", p["kappa_harmonic"], "", ""])
    write_table("curve", rows)
    write_csv("curve", ["T_K", "branch", "kappa", "kappa_low", "kappa_high"], csv_rows)


# --- malonaldehyde --------------------------------------------------------------

def malo_numbers(tol):
    t = tsv()
    st = load("records/stationary.json")
    bound = load("records/kappa-bound.json")
    lad = load("records/ladder.json")
    spec = load("malo-spectral.json")
    chk = load("records/malo-saddle-hessian.json")
    put("ml.barrier", rf"\qty{{{sig(st['barrier_kcal_dxtb'], 4)}}}{{\kcal\per\mole}}")
    put("ml.Tc", rf"\qty{{{sig(st['crossover_K'], 4)}}}{{\kelvin}}")
    wang = 4.1
    put("ml.wang", rf"\qty{{{wang}}}{{\kcal\per\mole}}")
    put("ml.barrierGap", rf"\qty{{{sig(wang - st['barrier_kcal_dxtb'], 2)}}}{{\kcal\per\mole}}")
    put("ml.barrierRel", rf"\qty{{{sig(100 * (wang - st['barrier_kcal_dxtb']) / wang, 2)}}}{{\percent}}")
    lo, hi = (dec(v) for v in bound["kappa_inf"])
    mid = (lo + hi) / 2
    half = (hi - lo) / 2
    assert abs(float(mid) - float(bound["kappa_inf_mid"])) < 1e-9
    put("ml.kinf", with_unc(mid, half))
    put("ml.relHw", sci(float(half / mid), 2))
    rb = [dec(v) for v in bound["ratio_bracket"]]
    put("ml.ratioLo", num(sig(rb[0], 5)))
    put("ml.ratioHi", num(sig(rb[1], 5)))
    rungs = bound["rungs"]
    put("ml.rungLo", num(str(rungs[0])))
    put("ml.rungHi", num(str(rungs[-1])))
    rows = lad["rows"]
    put("ml.Nlo", num(str(rows[0]["N"])))
    put("ml.Nhi", num(str(rows[-1]["N"])))

    # The spectral run and every ring share the stored saddle Hessian.
    assert spec["saddle"]["hessian"].startswith("stored")
    sad = chk["saddle"]
    assert spec["score"]["log_2sinh"] == sad["log_2sinh_stored"]
    assert spec["saddle"]["energy"] == sad["energy_stored"]
    for key, name in (("ml.saddleDiff", "saddle"), ("ml.minDiff", "minimum")):
        c = chk[name]
        put(key, sci(c["max_abs_rebuilt_minus_stored"] / c["max_abs_hessian"], 2))
    put("ml.sinhShift", sci(sad["log_2sinh_rebuilt_minus_stored"], 3, sign=True))

    sc = spec["score"]
    kappa = dec(sc["kappa"])
    rel = kappa / mid - 1
    worst = abs(rel) + half / mid
    assert worst <= dec(tol)
    # The text says the factor lies outside the enclosure and inside the bar.
    assert not lo <= kappa <= hi
    # The spectral factor is printed to the last place of ml.kinf.
    put("ml.kappa", num(plain(quant(kappa, unc_exponent(half)))))
    put("ml.kappaFull", num(repr(float(sc["kappa"]))))
    put("ml.kinfMid", num(plain(mid)))
    put("ml.rel", sci(rel, 2, sign=True))
    put("ml.relWorst", sci(worst, 2))
    fs = spec["path"]["from_saddle"]
    assert set(spec["path"]) == {"beta", "from_saddle"} and fs["index"] == 1
    put("ml.kSeq", ", ".join(str(s["cosines"]) for s in fs["stages"]))
    put("ml.K", num(str(spec["cosine_modes"])))
    put("ml.J", num(str(sc["modes"])))
    windows = spec["windows"]
    assert [w["modes"] for w in windows] == sorted({c["modes"] for c in sc["cutoff_tried"]})
    put("ml.nWindows", num(str(len(windows))))
    put("ml.Jfirst", num(str(windows[0]["modes"])))
    calls = spec["calls"]
    put("ml.hess", num(str(calls["hessian"])))
    put("ml.grad", num(str(calls["gradient"])))
    wall = cost_arm("malo")
    if wall is None:
        raise RuntimeError("ml.wall has no interleaved record")
    put("ml.wall", with_iqr(wall["median"], wall["q1_type7"], wall["q3_type7"]))
    put("ml.workers", num(str(spec["engines"]["workers"])))
    assert spec["engines"]["workers"] == len(spec["host"]["cpu_affinity"])
    put("ml.ladderHess", num(str(lad["hessian_frames_sum"])))
    put("ml.ladderGrad", num(str(lad["gradient_frames_sum"])))
    put("ml.hessRatio", num(str(int(round(lad["hessian_frames_sum"] / calls["hessian"])))))
    put("ml.gradRatio", num(str(int(round(lad["gradient_frames_sum"] / calls["gradient"])))))
    rings = tsv_sizes(t, r"r(\d+)_phase")
    assert rings == [r["N"] for r in rows]
    # The TSV key names the first ring of the statement; every smaller ring
    # has a larger phase eigenvalue.
    phase_from = 192
    phase = {N: abs(float(t[f"r{N}_phase"])) for N in rings}
    top = float(t[f"phase_max_ge{phase_from}"])
    assert max(v for N, v in phase.items() if N >= phase_from) == top
    assert all(v > top for N, v in phase.items() if N < phase_from)
    put("ml.phaseFrom", num(str(phase_from)))
    put("ml.phaseMax", sci(top, 2))
    put("ml.fdRatio", fixed(float(t["ratio_v12"]), 3))
    put("ml.fdStep", rf"\qty{{{sci_str(float(t['v12_step']), 1)}}}{{\Bohr}}")
    put("ml.relClosed", sci(float(t["malo_rel_closed"]), 2))

    csv_rows = [[w["modes"], w["kappa"], w["log_kappa"], w["third_order"],
                 float(dec(w["kappa"]) / mid - 1)] for w in windows]
    csv_rows.append(["accepted", sc["kappa"], sc["log_kappa"], sc["third_order"], float(rel)])
    write_csv("malonaldehyde-windows",
              ["J", "kappa", "log_kappa", "third_order", "relative_to_enclosure_mid"], csv_rows)

    # SI tables from the certification records
    rows = []
    for r in rows_from_tsv(t):
        rows.append(row(r))
    write_table("si-ladder", rows)
    temple = []
    stored = sorted(int(p.stem.split("-")[1]) for p in (DATA / "records").glob("rung-*.json"))
    # The SI says that Temple's inequality brackets four rings.
    assert len(stored) == 4, stored
    for N in stored:
        lo_, hi_ = t[f"r{N}_tl"].strip('"'), t[f"r{N}_tu"].strip('"')
        mp = load(f"records/rung-{N}.json")["phase_mp"]
        assert (mp["temple_lower"], mp["temple_upper"]) == (lo_, hi_)
        assert (mp["n_below_minus_delta"], mp["n_below_plus_delta"]) == (0, 1)
        # The bounds are those of the SI Temple inequality. Recomputed at the
        # stored precision from the binary64 window, each lies within the
        # first-order effect of the rounding of the stored strings.
        half_ulp = lambda d: Decimal(1).scaleb(d.as_tuple().exponent) / 2  # noqa: E731
        with localcontext() as ctx:
            ctx.prec = mp["dps"]
            mu, s2 = dec(mp["rayleigh"]), dec(mp["residual_sq"])
            delta = Decimal(float(mp["window_delta"]))
            for sign, kept in ((-1, dec(lo_)), (1, dec(hi_))):
                den = delta + sign * mu
                got = mu + sign * s2 / den
                slack = half_ulp(s2) / den + half_ulp(mu) * (1 + s2 / den**2) + half_ulp(kept)
                assert abs(got - kept) <= slack, (N, got, kept, slack)
        width = dec(hi_) - dec(lo_)
        mid_ = (dec(lo_) + dec(hi_)) / 2
        temple.append(row([str(N), sci(mp["window_delta"], 2),
                           with_unc(mid_, width / 2, scientific=True)]))
    write_table("si-temple", temple)
    mid_rows = []
    mid = tsv_sizes(t, r"mid5_(\d+)_Nw")
    assert mid == tsv_sizes(t, r"mid6_(\d+)_Nlam")
    for N in mid:
        mid_rows.append(row([str(N), fixed(float(t[f"mid5_{N}_Nw"]), 6),
                             sci(float(t[f"mid5_{N}_e"]), 5, True),
                             sci(float(t[f"mid5_{N}_Nlam"]), 5, True),
                             sci(float(t[f"mid6_{N}_Nlam"]), 5, True)]))
    write_table("si-mid", mid_rows)
    put("ml.mid6e", sci(float(t["mid6_16384_e"]), 5, True))
    for tag, name in (("5", "fd-mid-1e-05.json"), ("6", "fd-mid-1e-06.json")):
        steps = {v["step"] for v in load("records/" + name).values()}
        assert len(steps) == 1
        put(f"ml.midStep{tag}", rf"\qty{{{sci_str(steps.pop(), 1)}}}{{\Bohr}}")
    lu = []
    # The SI compares the factorizations on the rings of the enclosure.
    lu_rings = tsv_sizes(t, r"lb(\d+)_e")
    assert lu_rings == rungs
    for N in lu_rings:
        lu.append(row([str(N), sci(float(t[f"lb{N}_e"]), 7, True), sci(float(t[f"lb{N}_o"]), 7, True),
                       t[f"lb{N}_s"].strip('"').replace("True", "true").replace("False", "false")]))
    write_table("si-lu", lu)
    put("ml.luMax", sci(max(abs(float(t[f"lb{N}_{s}"])) for N in lu_rings for s in "eo"), 3))
    assert all(t[k].strip('"') == "0" for k in ("sym_total", "sym_cd", "sym_bond"))


def tsv_sizes(t, pattern):
    """Sorted ring sizes of the TSV keys that match pattern, N being its one group."""
    return sorted(int(m.group(1)) for k in t if (m := re.fullmatch(pattern, k)))


def rows_from_tsv(t):
    out = []
    for N in tsv_sizes(t, r"r(\d+)_phase"):
        g = float(t[f"r{N}_grad"])
        ph = float(t[f"r{N}_phase"])
        gap = float(t[f"r{N}_gap"])
        out.append([str(N), sci(g, 3), sci(ph, 4, True), sci(gap, 3),
                    fixed(float(t[f"r{N}_kappa"]), 13), t[f"r{N}_nneg"],
                    t[f"r{N}_cert"].strip('"')])
    return out


# --- surrogate search -----------------------------------------------------------

def gp_numbers():
    g = load("gp-run7.json")
    d = g["direct"]["calls"]
    per = d["displaced_gradients"] // d["hessian"]
    assert per * d["hessian"] == d["displaced_gradients"]
    atoms = len(load("structures.json")["malo100"]["symbols"])
    assert per == 2 * 3 * atoms
    assert d["gradient"] + d["displaced_gradients"] == d["gradient_evaluations"]
    put("gp.dirGrad", num(str(d["gradient"])))
    put("gp.dirHess", num(str(d["hessian"])))
    put("gp.per", num(str(per)))
    put("gp.coords", num(str(3 * atoms)))
    put("gp.atoms", num(str(atoms)))
    put("gp.dirTotal", num(str(d["gradient_evaluations"])))
    gc = g["gp"]["calls"]
    hill = g["gp"]["kappa"]["hill"]
    search = gc["gradient"] - hill["gradient"]
    assert search + hill["gradient"] + gc["displaced_gradients"] == gc["gradient_evaluations"]
    put("gp.search", num(str(search)))
    put("gp.searchHess", num(str(gc["hessian"] - hill["hessian"])))
    # The increments in direct Hessian counts are multiples of each
    # stage's 2K+1 nodes. The GP ledger includes its final Hill calculation.
    # Search costs exclude that calculation. Only the interleaved block
    # supplies wall times.
    gp = cost_arm("gp")
    if gp:
        put("gp.gpSec", with_iqr(gp["seconds"]["median"], gp["seconds"]["q1_type7"], gp["seconds"]["q3_type7"]))
        put("gp.dirSearchSec", with_iqr(
            gp["direct_search"]["median"], gp["direct_search"]["q1_type7"], gp["direct_search"]["q3_type7"]))
        put("gp.perSaved", with_iqr(
            gp["per_saved"]["median"], gp["per_saved"]["q1_type7"], gp["per_saved"]["q3_type7"]))
    put("gp.ratio", num(str(int(round(d["gradient_evaluations"] / search)))))
    put("gp.Kfinal", num(str(g["final_direct_K"])))
    prev, last = g["direct"]["stages"][-2], g["direct"]["stages"][-1]
    assert abs(1.0 - prev["kappa"] / last["kappa"] - g["digits"]["relative_change"]) < 1e-12
    put("gp.Kprev", num(str(prev["K"])))
    put("gp.kappaChange", sci(g["digits"]["relative_change"], 2))
    put("gp.bMove", sci(abs(last["b_int"] / prev["b_int"] - 1.0), 2))
    put("gp.nqLo", num(str(prev["nq"])))
    put("gp.nqHi", num(str(last["nq"])))
    put("gp.pathRel", sci(abs(g["gp"]["kappa"]["kappa"] / g["direct"]["kappas"][-1] - 1.0), 2))
    put("gp.resGP", sci(g["gp"]["stages"][-1]["true_residual"], 2))
    put("gp.resDir", sci(g["direct"]["stages"][-1]["true_residual"], 2))
    put("gp.Klist", ", ".join(str(s["K"]) for s in g["direct"]["stages"]))
    last_gp, last_dir = g["gp"]["stages"][-1], g["direct"]["stages"][-1]
    assert last_gp["K"] == last_dir["K"] == g["final_direct_K"]
    put("gp.bRel", sci(abs(last_gp["b_int"] / last_dir["b_int"] - 1.0), 2))
    audit = json.loads((ROOT / "results/checks/records.json").read_text())["malonaldehyde"]
    assert abs(audit["search_gradient_ratio"] - d["gradient_evaluations"] / search) < 1e-12
    put("gp.relativePct", fixed(100 * audit["search_to_reported_relative"], 3))
    put("gp.logGap", fixed(audit["log_difference"], 4))
    put("gp.remainder", fixed(audit["unassigned_log_difference"], 4))
    put("gp.nTrain", num(str(last_gp["n_train"])))
    if gp:
        put("gp.lastSec", with_iqr(gp["last"]["median"], gp["last"]["q1_type7"], gp["last"]["q3_type7"]))
    assert sum(s["calls"]["hessian"] for s in g["gp"]["stages"]) == 0


# --- literature -----------------------------------------------------------------

def literature_numbers():
    E = load("eckart.json")["rows"]
    D = load("doublewell.json")["rows"]
    rows, csv_rows = [], []
    for r, b in zip(E, ("2", "4", "8")):
        lo, hi = interval_ends(r["spectral_time"])
        pw, pr = prose_time(r["spectral_time"]["median"], lo, hi)
        put(f"lit.e{b}.time", pw)
        put(f"lit.e{b}.relA", sci(r["relative_spectral_vs_analytic"], 2, True))
        put(f"lit.e{b}.cos", num(str(r["spectral"]["cosine_modes"])))
        put(f"lit.e{b}.hill", num(str(r["spectral"]["hill_modes"])))
        kap = r["spectral"]["kappa"]
        rows.append(row([rf"Eckart, \(\beta/\beta_c={b}\)", sci(r["published_sci"], 3), sci(kap, 6),
                         sci(r["relative_spectral_vs_published_sci"], 2, True),
                         sci(r["relative_spectral_vs_analytic"], 2, True), pw]))
        csv_rows.append(["Eckart", f"beta/beta_c={b}", r["published_sci"], kap,
                         r["relative_spectral_vs_published_sci"], r["analytic_sci"],
                         r["relative_spectral_vs_analytic"], r["spectral_time"]["median"], lo, hi])
    rel_exact = [abs(r["relative_spectral_vs_analytic"]) for r in E]
    for r, b in zip(E, ("2", "4", "8")):
        rel_a = r["kie_spectral"] / r["kie_analytic"] - 1.0
        rel_exact.append(abs(rel_a))
        rows.append(row([rf"Eckart KIE, \(\beta/\beta_c={b}\)", sci(r["kie_published_sci"], 3),
                         sci(r["kie_spectral"], 6),
                         sci(r["relative_kie_spectral_vs_published"], 2, True),
                         sci(rel_a, 2, True), ""]))
        csv_rows.append(["Eckart KIE", f"beta/beta_c={b}", r["kie_published_sci"], r["kie_spectral"],
                         r["relative_kie_spectral_vs_published"], r["kie_analytic"], rel_a,
                         "", "", ""])
    put("lit.relExactMax", sci(max(rel_exact), 2))
    for r in D:
        v0 = sig(r["V0"], 2 if r["V0"] < 1 else 1)
        lo, hi = interval_ends(r["spectral_time"])
        pw, _ = prose_time(r["spectral_time"]["median"], lo, hi)
        rows.append(row([rf"double well, \(V_0={v0}\)", sci(r["published_instanton"], 3),
                         sci(r["splitting_spectral"], 6),
                         sci(r["relative_spectral_vs_published"], 2, True),
                         sci(r["relative_spectral_vs_closed_form"], 2, True), pw]))
        csv_rows.append(["double well", f"V0={r['V0']}", r["published_instanton"],
                         r["splitting_spectral"], r["relative_spectral_vs_published"],
                         r["splitting_closed_form"], r["relative_spectral_vs_closed_form"],
                         r["spectral_time"]["median"], lo, hi])
    put("lit.dwRelMax", sci(max(abs(r["relative_spectral_vs_closed_form"]) for r in D), 2))
    write_table("lit", rows)
    write_csv("literature", ["system", "case", "published", "ours", "relative_to_published",
                             "closed_form", "relative_to_closed_form", "time_median_s",
                             "time_q1_s", "time_q3_s"], csv_rows)
    rate = load("cbe-rate.json")
    put("lit.ratio300", fixed(rate["rates"]["300"]["ratio_to_beyer_mctdh"], 3))
    put("lit.ratio250", fixed(rate["rates"]["250"]["ratio_to_beyer_mctdh"], 3))
    put("lit.ratioFly", fixed(rate["rates"]["300"]["ratio_to_beyer_on_the_fly"], 3))
    put("lit.k300", sci(rate["rates"]["300"]["k"], 3))
    put("lit.k250", sci(rate["rates"]["250"]["k"], 3))
    put("lit.nuSaddle", rf"\qty{{{sig(rate['saddle_frequency_cm_record'], 5)}}}{{\per\centi\metre}}")
    put("lit.TcScaled", rf"\qty{{{sig(rate['Tc_scaled_K'], 4)}}}{{\kelvin}}")
    put("lit.nuBeyer", rf"\qty{{{sig(rate['beyer_frequency_cm'], 3)}}}{{\per\centi\metre}}")
    put("lit.sigmaCH4", num(str(rate["sigma_CH4"])))
    put("lit.sigmaTS", num(str(rate["sigma_TS"])))


# --- ice ------------------------------------------------------------------------

def thomas128_time(row):
    """Type-7 summary of the interleaved N=128 block-Thomas arm."""
    assert row["method"] == "block_cyclic"
    arm = cost_arm("thomas128")
    if arm is None:
        raise RuntimeError("ice.thomas128 has no interleaved record")
    return with_iqr(arm["median"], arm["q1_type7"], arm["q3_type7"])


def ice_numbers():
    F = load("fair8.json")
    cell = lambda mol, n, method: next(r for r in F["rows"] if r["molecules"] == mol
                                       and r["beads"] == n and r["method"] == method)
    ch = cell(1000, 32, "cholmod")
    bt = cell(1000, 32, "block_cyclic")
    ends = {}
    for key, r in (("chol", ch), ("thomas", bt)):
        lo, hi = type7_ends(r["seconds_all"])
        ends[key] = (r["seconds_median"], lo, hi)
        put(f"ice.{key}", with_iqr(r["seconds_median"], lo, hi))
        put(f"ice.{key}Err", sci(r["abs_err"], 2))
    # Thomas/CHOLMOD, the dense block-Thomas time over the CHOLMOD time.
    m, lo_r, hi_r = ratio_parts(ends["thomas"], ends["chol"])
    put("ice.spd", rf"\num{{{plain(m)}}} (\numrange{{{plain(lo_r)}}}{{{plain(hi_r)}}})")
    costs = load("records/costs.json")
    assert set(costs["header"]) == {"uname_m", "nproc", "cpu_model"}
    assert costs["header"]["cpu_model"] == "Intel(R) Xeon(R) Processor"
    assert costs["header"]["uname_m"] == "x86_64"
    assert str(F["threads"]) == constants_table()["ice OpenBLAS threads"]
    one = cell(1000, 128, "block_cyclic")
    assert one["molecules"] == 1000 and one["beads"] == 128
    put("ice.thomas128", thomas128_time(one))
    put("ice.threads", num(str(F["threads"])))
    skipped = [r for r in F["rows"] if r.get("skipped")]
    gb = {(r["molecules"], r["beads"]): float(r["reason"].split()[2]) for r in skipped}
    limit = {float(r["reason"].split()[-2]) for r in skipped}
    assert len(limit) == 1
    put("ice.wsLimit", rf"\qty{{{sig(limit.pop(), 2)}}}{{\GB}}")
    put("ice.ws1728", rf"\qty{{{sig(gb[(1728, 32)], 3)}}}{{\GB}}")
    put("ice.ws1000", rf"\qty{{{sig(gb[(1000, 512)], 3)}}}{{\GB}}")
    hm = load("records/hill-mw1000.json")
    for key, name in (("hillDense", "dense_per_shift"), ("hillChol", "cholmod_per_shift")):
        s = hm[name]["seconds_all"]
        lo, hi = type7_ends(s)
        put(f"ice.{key}", with_iqr(float(np.median(s)), lo, hi))
    mem = load("h2h-analytic.json")["host"]["memtotal_kB"]
    put("host.mem", rf"\qty{{{sig(mem * 1024 / 2**30, 3)}}}{{\GiB}}")
    put("host.cpus", num(str(load("h2h-analytic.json")["host"]["cpus"])))


# --- run settings ---------------------------------------------------------------

REJECTED = re.compile(r"full Newton step rejected at residual (\S+) with (\d+) cosines")


def rejection(message):
    """Residual and cosine count of a rejected step, from its recorded message."""
    m = REJECTED.fullmatch(message)
    assert m, message
    return float(m.group(1)), int(m.group(2))


def beta_fraction(beta, beta_full):
    """beta/beta_full as the fraction with the least power-of-two denominator.

    The continuation starts at beta_full/2 and halves its step, so each
    ratio it records is dyadic.
    """
    r = beta / beta_full
    k = next(k for k in range(sys.float_info.mant_dig + 1) if math.ldexp(r, k).is_integer())
    return Fraction(int(math.ldexp(r, k)), 1 << k)


def path_rows(T, path, beta_full, tol):
    """Rows of the settings table for one recorded path of orbit.find_instanton."""
    rows = []

    def frac(beta):
        f = beta_fraction(beta, beta_full)
        return "1" if f == 1 else rf"\({f.numerator}/{f.denominator}\)"

    def stages(beta, recs):
        prev = None
        for s in recs:
            ds = "none" if prev is None else sci(abs(s["action"] - prev), 1)
            if prev is not None and s is recs[-1]:
                assert abs(s["action"] - prev) <= tol / 2
            rows.append([frac(beta), str(s["cosines"]), str(len(s["newton"])),
                         sci(s["residual"], 1), ds, ""])
            assert s["residual"] < tol / 2
            prev = s["action"]

    def rejected(beta, message):
        res, k = rejection(message)
        rows.append([frac(beta), str(k), "none", sci(res, 1), "none", "step rejected"])

    def walk(rec):
        fs = rec["from_saddle"]
        if "failed" in fs:
            rejected(rec["beta"], fs["failed"])
        else:
            stages(rec["beta"], fs["stages"])
            if fs["index"] != 1:
                rows[-1][-1] = f"index {fs['index']}"
        if "half_beta" in rec:
            walk(rec["half_beta"])
        for c in rec.get("continuation", []):
            if not c["accepted"] and "reason" in c:
                rejected(c["beta"], c["reason"])
                continue
            stages(c["beta"], c["stages"])
            if not c["accepted"]:
                rows[-1][-1] = f"index {c['index']}"

    walk(path)
    rows[0] = [T] + rows[0]
    for r in rows[1:]:
        r.insert(0, "")
    return [row(r) for r in rows]


def first_nq(k):
    """The starting sample count of orbit.fluctuation_nq: a power of two, at least 4M = 8K."""
    return 1 << (8 * k - 1).bit_length()


def settings_numbers():
    spec = load("cbe-analytic.json")
    tol = spec["t300"]["score"]["cutoff_tolerance"]
    rows = []
    for T in ("300", "150"):
        s = spec["t" + T]
        rows += path_rows(T, s["path"], s["path"]["beta"], tol)
        if T == "300":
            rows.append(r"\addlinespace")
        k = s["runs"][0]["cosine_modes"]
        nq = s["runs"][0]["nq"]
        assert all(r["nq"] == nq and r["cosine_modes"] == k for r in s["runs"])
        # The window search did not double the samples.
        assert nq == first_nq(k), (T, nq)
        assert s["score"]["modes"] < nq // 2 - 1
        put(f"set.nq{T}", num(str(nq)))
    malo = load("malo-spectral.json")
    assert malo["score"]["cutoff_tolerance"] == tol
    rows.append(r"\addlinespace")
    rows += path_rows(sig(malo["temperature_K"], 3), malo["path"], malo["path"]["beta"], tol)
    assert malo["nq"] == first_nq(malo["cosine_modes"]), malo["nq"]
    assert malo["score"]["modes"] < malo["nq"] // 2 - 1
    put("set.nq100", num(str(malo["nq"])))
    write_table("si-settings", rows)
    pm = malo["path"]["from_saddle"]
    brm = pm["bracket"]
    put("set.b100", fixed(load("records/stationary.json")["crossover_K"] / malo["temperature_K"], 3))
    put("set.ampStart100", rf"\qty{{{sci_str(brm['start'], 2)}}}{{\Bohr}}")
    put("set.amp100", rf"\qty{{{sig(brm['amplitude'], 3)}}}{{\Bohr}}")
    put("set.doublings100", num(str(brm["doublings"])))
    put("set.bisections100", num(str(brm["bisections"])))
    put("set.k100", ", ".join(str(s["cosines"]) for s in pm["stages"]))

    tc = load("cbe_curve_inf.json")["Tc"]
    for T in ("300", "150"):
        put(f"set.b{T}", fixed(tc / float(T), 3))
    assert tc / 300 < 2 < tc / 150
    p300, p150 = spec["t300"]["path"], spec["t150"]["path"]
    br = p300["from_saddle"]["bracket"]
    half = p150["half_beta"]
    # At 150 K the half-period orbit is the 300 K orbit: the same beta, the
    # same bracket, and the same stages.
    assert half["beta"] == p300["beta"] and half["from_saddle"] == p300["from_saddle"]
    put("set.ampStart", rf"\qty{{{sci_str(br['start'], 2)}}}{{\Bohr}}")
    put("set.amp", rf"\qty{{{sig(br['amplitude'], 3)}}}{{\Bohr}}")
    put("set.doublings", num(str(br["doublings"])))
    put("set.bisections", num(str(br["bisections"])))
    put("set.k300", ", ".join(str(st["cosines"]) for st in p300["from_saddle"]["stages"]))
    res, k = rejection(p150["from_saddle"]["failed"])
    put("set.rejK150", num(str(k)))
    put("set.rejRes150", sci(res, 1))
    cont = p150["continuation"]
    fr = [beta_fraction(c["beta"], p150["beta"]) for c in cont]
    put("set.contTried150", num(str(len(cont))))
    put("set.contRejected150", num(str(sum(not c["accepted"] for c in cont))))
    i_first = next(i for i, c in enumerate(cont) if c["accepted"])
    first = fr[i_first]
    put("set.contFirst150", f"{first.numerator}/{first.denominator}")
    last = cont[-1]
    # The text says that the aim after the first accepted one is beta itself.
    assert i_first == len(cont) - 2 and last["accepted"] and fr[-1] == 1
    put("set.kLast150", ", ".join(str(st["cosines"]) for st in last["stages"]))


def si_numbers():
    tail = load("tail.json")
    blk = tail["blocks"][0]
    assert blk["N"] == tail["primary_N"]
    pts = blk["points"]
    put("tl.N", num(str(blk["N"])))
    fit = slope([math.log(p["M"]) for p in pts], [math.log(abs(p["missing"])) for p in pts])
    assert abs(fit - tail["exponent_missing_primary"]) < 1e-9
    put("tl.exp", fixed(fit, 3))
    # A power law cannot be fitted through a sign change, so the residual rate
    # is taken over the windows before its first one.
    flip = next(i for i, p in enumerate(pts)
                if (p["residual_physical"] < 0) != (pts[0]["residual_physical"] < 0))
    pre = pts[:flip]
    put("tl.expRes", fixed(slope([math.log(p["M"]) for p in pre],
                                 [math.log(abs(p["residual_physical"])) for p in pre]), 2))
    put("tl.resLo", num(str(pre[0]["M"])))
    put("tl.resHi", num(str(pre[-1]["M"])))
    put("tl.flipJ", num(str(pts[flip]["M"])))
    put("tl.Jlo", num(str(pts[0]["M"])))
    put("tl.Jhi", num(str(pts[-1]["M"])))
    put("tl.rLo", fixed(pts[0]["ratio_physical"], 4))
    put("tl.rHi", fixed(pts[-1]["ratio_physical"], 4))
    excess = [p["ratio_physical"] - 1.0 for p in pre]
    halving = [a / b for a, b in zip(excess, excess[1:])]
    assert fixed(min(halving), 2) == fixed(max(halving), 2), halving
    put("tl.halve", fixed(min(halving), 2))
    write_table("si-tail", [row([str(p["M"]), sci(p["missing"], 2, True), sci(p["tail_physical"], 2, True),
                                 fixed(p["ratio_physical"], 4), sci(p["residual_physical"], 2, True)])
                            for p in pts])

    t = tsv()
    race = load("records/race-8koj.json")
    r512 = next(r for r in race["rows"] if r["N"] == 512)
    assert abs(r512["abs_vs_pivot"]["superlu"] - float(t["superlu_miss_n512"])) < 1e-12
    assert all(r["abs_vs_pivot"]["monodromy"] == 0.0 for r in race["rows"])
    assert all(r["pivot"]["digits"] == r512["pivot"]["digits"] for r in race["rows"])
    put("sr.N", num(str(r512["N"])))
    # The record's beta was set with the Boltzmann constant of every record,
    # KB_DEFAULT = 3.1668152e-6 hartree per kelvin (CONSTANTS.tsv).
    temp = 1.0 / (KB_DEFAULT * r512["beta"])
    assert all(r["beta"] == r512["beta"] for r in race["rows"])
    assert abs(temp - round(temp)) < 1e-9, temp
    put("sr.T", rf"\qty{{{round(temp)}}}{{\kelvin}}")
    put("sr.lam", sci(r512["lambda_min"], 2))
    put("sr.relLam", sci(r512["lambda_min"] / (4.0 * r512["s"]), 2))
    put("sr.digits", num(str(r512["pivot"]["digits"])))
    put("sr.miss", fixed(r512["abs_vs_pivot"]["superlu"], 3))
    put("sr.missTransfer", fixed(r512["abs_vs_pivot"]["transfer_old"], 3))
    put("sr.missHill", fixed(r512["abs_vs_pivot"]["hill_fixed_k64"], 3))
    put("sr.hillJ", num(str(r512["hill_fixed_k64"]["kcut"])))
    put("sr.selfN", num(str(race["self_test"]["N"])))
    others = [r for r in race["rows"] if r["N"] != 512]
    top = max(others, key=lambda r: r["N"])
    put("sr.Nlo", num(str(min(r["N"] for r in race["rows"]))))
    put("sr.Nhi", num(str(top["N"])))
    put("sr.luLo", sci(abs(min(others, key=lambda r: r["N"])["abs_vs_pivot"]["superlu"]), 2))
    put("sr.luHi", sci(abs(top["abs_vs_pivot"]["superlu"]), 2))
    put("sr.hillMax", sci(max(abs(r["abs_vs_pivot"]["hill_fixed_k64"]) for r in others), 2))
    rows = []
    for r in race["rows"]:
        a = r["abs_vs_pivot"]
        rows.append(row([str(r["N"]), sci(r["lambda_min"] / (4.0 * r["s"]), 2, True),
                         sci(a["superlu"], 2, True), sci(a["transfer_old"], 2, True),
                         sci(a["hill_fixed_k64"], 2, True)]))
    write_table("si-ring", rows)

    for key in ("dxtb", "tblite", "numpy", "scipy", "python"):
        put(f"env.gfn.{key}", t[f"v_{key}"].strip('"'))
    put("env.gfn.torch", t["v_torch"].strip('"').split("+")[0])
    wenv = load("worked-eckart.json")["environment"]
    for key in ("python", "numpy", "scipy"):
        put(f"env.wk.{key}", wenv[key])
    host = lambda name: load(name)["host"]
    st = load("structures.json")
    spec = load("cbe-analytic.json")
    malo = load("malo-spectral.json")
    for key, k in (("cbe150", spec["t150"]["runs"][0]["cosine_modes"]),
                   ("malo100", malo["cosine_modes"])):
        assert np.load(DATA / st[key]["file"]).shape[0] == st[key]["cosines"] == k, key
    put("st.cbeK", num(str(st["cbe150"]["cosines"])))
    put("st.maloK", num(str(st["malo100"]["cosines"])))
    h = host("h2h-analytic.json")
    put("host.family", h["cpu_family"])
    put("host.model", h["cpu_model_number"])
    put("host.gfortran", h["compilers"]["gfortran"].split()[-1])
    put("host.python", h["compilers"]["python3"].split()[-1])

    blocks = (
        ("A", "interleaved block",
         ("cbe-analytic", "h2h-analytic", "eckart", "doublewell")),
        ("B", r"H~+~CH\(_4\), i-PI, stored", ("ipi_eleven_300", "ipi_eleven_150")),
        ("C", "malonaldehyde, spectral", ("malo-spectral",)),
    )
    rows = []
    for name, what, recs in blocks:
        start = host(recs[0] + ".json")["timestamp_start"]
        end = host(recs[-1] + ".json")["timestamp_end"]
        files = ", ".join(r"\texttt{" + tex_text(r) + "}" for r in recs)
        rows.append(row([name, what, files, start[11:19], end[11:19]]))
    write_table("si-blocks", rows)
    dates = {host(r + ".json")[k][:10] for _, _, recs in blocks for r in recs
             for k in ("timestamp_start", "timestamp_end")}
    assert len(dates) == 1, dates
    put("blk.date", dates.pop())
    put("blk.n", num(str(len(blocks))))
    machine = ("cpu_model", "cpu_family", "cpu_model_number", "cpus", "memtotal_kB")
    hosts = [host(r + ".json") for _, _, recs in blocks for r in recs]
    assert len({tuple(hh[k] for k in machine) for hh in hosts}) == 1
    assert all(set(hh["thread_pinning"].values()) == {"1"} and len(hh["thread_pinning"]) == 4
               for hh in hosts)
    # Blocks A and B ran on one core. Block C uses one worker on each core.
    one_core = {tuple(host(r + ".json")["cpu_affinity"]) for name, _, recs in blocks if name in ("A", "B")
                for r in recs}
    assert len(one_core) == 1 and len(next(iter(one_core))) == 1, one_core
    put("blk.core", num(str(next(iter(one_core))[0])))
    assert len(host("malo-spectral.json")["cpu_affinity"]) == hosts[0]["cpus"]

    def sample_lists(d):
        if isinstance(d, dict):
            for k, v in d.items():
                if k == "samples" and isinstance(v, list) and v and isinstance(v[0], (int, float)):
                    yield v
                else:
                    yield from sample_lists(v)
        elif isinstance(d, list):
            for v in d:
                yield from sample_lists(v)

    interleaved = [load(r + ".json") for r in blocks[0][2]]
    lengths = {len(s) for d in interleaved for s in sample_lists(d)}
    assert lengths == {6}, lengths
    ipi_n = {len(s) for name in blocks[1][2] for s in sample_lists(load(name + ".json"))}
    assert ipi_n == {11}, ipi_n

    rows = []
    scores = (("300", spec["t300"]["score"]), ("150", spec["t150"]["score"]),
              ("100", malo["score"]))
    for i, (T, score) in enumerate(scores):
        if i:
            rows.append(r"\addlinespace")
        for c in score["cutoff_tried"]:
            final = "none"
            if "matsubara_remainder" in c:
                final = sci(abs(c["third_order"]) + c["vertex_remainder"]
                            + c["matsubara_remainder"], 2)
            rows.append(row([T, str(c["modes"]), sci(c["bound"], 1), sci(c["third_band"], 2),
                             final, "yes" if c["test_met"] else "no"]))
        first = score["cutoff_tried"][0]
        put(f"cut.vn{T}", num(str(first["vertex_nmax"])))
        put(f"cut.vrel{T}", fixed(first["vertex_relative"], 2))
    write_table("si-cut", rows)

    def libraries(name):
        h = host(name)
        lib = h["libraries"]
        return (f"Python {h['compilers']['python3'].split()[-1]}, NumPy {lib['numpy']}, "
                f"SciPy {lib['scipy']}, Numba {lib['numba']}")

    timed = [r + ".json" for name, _, recs in blocks if name in ("A", "B") for r in recs]
    assert len({libraries(r) for r in timed}) == 1
    assert len({host(r)["compilers"]["gfortran"] for r in timed}) == 1
    eng = malo["engines"]
    # The ice compiler and SuiteSparse are the builds listed in the v4
    # Supporting Information; the ice record stores only its OpenBLAS.
    gp_hw = load("gp-run7.json")["hardware"]
    builds = (
        ("worked example",
         f"Python {wenv['python']}, NumPy {wenv['numpy']}, SciPy {wenv['scipy']}"),
        ("blocks A and B", f"{libraries(timed[0])}, gfortran {V['host.gfortran']}, i-PI 3.3.1"),
        ("block C", f"{libraries('malo-spectral.json')}, dxtb {eng['dxtb']}, "
                    f"PyTorch {eng['torch'].split('+')[0]}, tad-libcint {eng['tad_libcint']}"),
        ("malonaldehyde rings",
         f"Python {V['env.gfn.python']}, dxtb {V['env.gfn.dxtb']}, tblite {V['env.gfn.tblite']}, "
         f"PyTorch {V['env.gfn.torch']}, NumPy {V['env.gfn.numpy']}, SciPy {V['env.gfn.scipy']}"),
        ("surrogate search", f"Python {gp_hw['python']}, NumPy {gp_hw['numpy']}"),
        ("mW ice", f"g++ 13.3.0, OpenBLAS {t['openblas_ice']}, SuiteSparse 7.6.1"),
    )
    write_table("si-builds", [row(list(b)) for b in builds])

    record_map()


# Each display and the records that scripts/make_numbers.py and
# scripts/make_figures.py read for it.
DISPLAYS = (
    (r"Figure~\MSref{fig:worked}; Tables~\ref{tab:si-worked-orbit}--\ref{tab:si-worked-beads}",
     ("worked-eckart.json",)),
    (r"Figure~\MSref{fig:structures}",
     ("structures.json", "orbit-cbe150-k64.npy", "orbit-malo100-k64.npy")),
    (r"Table~\MSref{tab:h2h}; Figures~\MSref{fig:timing} and \MSref{fig:conv}a,b; "
     r"Tables~\ref{tab:si-ref}, \ref{tab:si-h2h}, and \ref{tab:si-mw}",
     ("cbe-analytic.json", "h2h-analytic.json", "ipi_eleven_300.json", "ipi_eleven_150.json")),
    (r"Section~\MSref{sec:malo}; Figure~\MSref{fig:conv}c",
     ("malo-spectral.json", "records/malo-saddle-hessian.json", "records/stationary.json",
      "records/ladder.json", "records/kappa-bound.json")),
    (r"Table~\MSref{tab:curve}; Figure~\MSref{fig:kappa}", ("cbe_curve_inf.json",)),
    (r"Table~\MSref{tab:lit}", ("eckart.json", "doublewell.json", "cbe-rate.json")),
    (r"Figure~\MSref{fig:chol}",
     ("fair8.json", "records/hill-mw1000.json", "records/costs.json")),
    (r"Table~\ref{tab:si-ring}", ("records/race-8koj.json",)),
    (r"Table~\ref{tab:si-tail}", ("tail.json",)),
    (r"Tables~\ref{tab:si-settings} and \ref{tab:si-cut}", ("cbe-analytic.json", "malo-spectral.json")),
    (r"Tables~\ref{tab:si-blocks} and \ref{tab:si-builds}",
     ("cbe-analytic.json", "h2h-analytic.json", "eckart.json", "doublewell.json",
      "ipi_eleven_300.json", "ipi_eleven_150.json", "malo-spectral.json", "worked-eckart.json",
      "gp-run7.json", "records/numbers-v13g.tsv")),
    (r"Tables~\ref{tab:si-ladder}, \ref{tab:si-temple}, \ref{tab:si-lu}, \ref{tab:si-mid}",
     ("records/numbers-v13g.tsv",)),
    (r"Section~\ref{sec:si-gp}", ("gp-run7.json",)),
)

# Sources in the TSV whose rows the SI tables of the bead sequence read.
TSV_SOURCES = ("rung-", "fd-mid-", "lu-block", "kappa-bound", "stationary")

# Records that do not store the command that wrote them, with the driver the
# v4 Supporting Information names for each.
UNSTAMPED = {
    "cbe_curve_inf.json": "python3 src/run_curve_inf.py",
    "fair8.json": "OPENBLAS_NUM_THREADS=8 python3 src/run_scale.py",
}


TSV_RECORD = "records/numbers-v13g.tsv"


def rust_matched_numbers():
    """Released Rust solver on H + CH4 at the inverse temperature of the reference."""
    rec = load("records/rust-cbe-matched-beta.json")
    ref = cbe_ref()
    kb = rec["kb"]
    put("comp.kbShift", sci(kb["reference_hartree_per_K"] / kb["crate_default_hartree_per_K"] - 1, 2))
    for run in rec["runs"]:
        ln_ref = math.log(ref[run["case"]]["kappa_mid"])
        rel = math.expm1(run["ln_kappa"] - ln_ref)
        key = "rustMatchedErr" if run["matched"] else "rustNominalErr"
        put(f"comp.cbe{run['case']}.{key}", sci(rel, 2, sign=True))


def hill_interpolation_numbers():
    """Compiled solver on H + CH4 with nested-grid Hill interpolation switched on.

    benchmarks/elja/hill_interpolation_profile.txt holds six repeats of the
    crate's profile test on the host of the comparison record; the rows
    without interpolation must reproduce the counts of that record.
    """
    import statistics

    rows = {}
    for line in (ROOT / "records" / "benchmarks" / "elja" / "hill_interpolation_profile.txt").read_text().splitlines():
        if "PROFILE" not in line:
            continue
        f = dict(tok.split("=", 1) for tok in line.split() if "=" in tok)
        rows.setdefault((f["interp"], f["T"]), []).append(f)
    for T in ("300", "150"):
        base, interp = rows[("false", T)], rows[("true", T)]
        assert len(base) == len(interp) == 6
        for group in (base, interp):
            assert len({(r["equiv"], r["ln_kappa"]) for r in group}) == 1
        assert base[0]["ln_kappa"] == interp[0]["ln_kappa"]
        b, i = int(base[0]["equiv"]), int(interp[0]["equiv"])
        assert i < b
        put(f"comp.cbe{T}.interpBaseGrads", f"{b:,}")
        put(f"comp.cbe{T}.interpGrads", f"{i:,}")
        put(f"comp.cbe{T}.interpSavedPct", f"{100.0 * (b - i) / b:.0f}")
        put(f"comp.cbe{T}.interpErr", sci(float(interp[0]["gap"]), 2, sign=True))
        put(f"comp.cbe{T}.interpSec", f"{statistics.median(float(r['wall']) for r in interp):.2f}")
        put(f"comp.cbe{T}.interpBaseSec", f"{statistics.median(float(r['wall']) for r in base):.2f}")


def matched_error_numbers():
    """Compiled solver on H + CH4 with its ln kappa target loosened.

    benchmarks/elja/matched_error_profile.txt holds three repeats of
    scripts/si/matched_error/main.rs on the host of the comparison record.
    For each temperature the row reported is the loosest target whose error
    stays within the error of the converged ring-polymer ladder.
    """
    import re
    import statistics

    nums = (ROOT / "results" / "snellius-nums.tex").read_text()
    rows = {}
    for line in (ROOT / "records" / "benchmarks" / "elja" / "matched_error_profile.txt").read_text().splitlines():
        if "MATCHED_ERROR" not in line:
            continue
        f = dict(tok.split("=", 1) for tok in line.split() if "=" in tok)
        assert "error" not in f, line
        rows.setdefault((f["T"], float(f["target"]), f["interp"]), []).append(f)
    for T in ("300", "150"):
        ladder = abs(float(re.search(rf"comp\.cbe{T}\.ipiLadderErr}}{{\\num{{([^}}]+)}}", nums)[1]))
        ladder_calls = int(re.search(rf"comp\.cbe{T}\.ipiLadderGrads}}{{([\d,]+)}}", nums)[1].replace(",", ""))
        targets = sorted({k[1] for k in rows if k[0] == T})
        for target in targets:
            for interp in ("false", "true"):
                group = rows[(T, target, interp)]
                assert len(group) == 3
                assert len({(r["equivalents"], r["gap"]) for r in group}) == 1
            assert rows[(T, target, "false")][0]["gap"] == rows[(T, target, "true")][0]["gap"]
        ok = [t for t in targets if abs(float(rows[(T, t, "false")][0]["gap"])) <= ladder]
        t = max(ok)
        base, interp = rows[(T, t, "false")], rows[(T, t, "true")]
        put(f"comp.cbe{T}.matchedTarget", sci(t, 2))
        tight = int(rows[(T, min(targets), "false")][0]["equivalents"])
        put(f"comp.cbe{T}.matchedDropPct", f"{100.0 * (tight - int(base[0]['equivalents'])) / tight:.1f}")
        put(f"comp.cbe{T}.matchedErr", sci(float(base[0]["gap"]), 2, sign=True))
        put(f"comp.cbe{T}.matchedGrads", f"{int(base[0]['equivalents']):,}")
        put(f"comp.cbe{T}.matchedInterpGrads", f"{int(interp[0]['equivalents']):,}")
        put(f"comp.cbe{T}.matchedSec", f"{statistics.median(float(r['wall']) for r in base):.2f}")
        put(f"comp.cbe{T}.matchedOverLadder", f"{int(interp[0]['equivalents']) / ladder_calls:.2f}")
        loose = rows[(T, max(targets), "true")]
        put(f"comp.cbe{T}.looseErr", sci(float(loose[0]["gap"]), 2, sign=True))
        put(f"comp.cbe{T}.looseInterpGrads", f"{int(loose[0]['equivalents']):,}")


def call_switches_numbers():
    """Compiled solver on H + CH4 with its optional call-saving switches.

    benchmarks/elja/call_switches_profile.txt holds three repeats of
    scripts/si/call_switches/main.rs on the host of the comparison record, at
    a commit after the release of that record.
    """
    import re
    import statistics

    nums = (ROOT / "results" / "snellius-nums.tex").read_text()
    text = (ROOT / "records" / "benchmarks" / "elja" / "call_switches_profile.txt").read_text()
    put("comp.switches.commit", re.search(r"si_commit=([0-9a-f]{40})", text)[1][:7])
    rows = {}
    for line in text.splitlines():
        if "CALL_SWITCHES" not in line:
            continue
        f = dict(tok.split("=", 1) for tok in line.split() if "=" in tok)
        assert "error" not in f, line
        rows.setdefault((f["T"], f["interp"], f["root"]), []).append(f)
    for group in rows.values():
        assert len(group) == 3
        assert len({(r["equivalents"], r["gap"], r["bar"]) for r in group}) == 1
    # Neither switch changes the 300 K orbit; interpolation changes its count.
    for interp in ("false", "true"):
        assert rows[("300", interp, "true")][0]["equivalents"] == rows[("300", interp, "false")][0]["equivalents"]
    ladder_calls = int(re.search(r"comp\.cbe150\.ipiLadderGrads}{([\d,]+)}", nums)[1].replace(",", ""))
    names = {("false", "false"): "reuse", ("true", "false"): "reuseInterp",
             ("false", "true"): "root", ("true", "true"): "rootInterp"}
    for (interp, root), name in names.items():
        group = rows[("150", interp, root)]
        put(f"comp.cbe150.{name}Grads", f"{int(group[0]['equivalents']):,}")
        put(f"comp.cbe150.{name}Sec", f"{statistics.median(float(r['wall']) for r in group):.2f}")
    both = rows[("150", "true", "true")][0]
    assert both["gap"] == rows[("150", "false", "true")][0]["gap"]
    put("comp.cbe150.rootErr", sci(float(both["gap"]), 2, sign=True))
    put("comp.cbe150.rootBar", sci(float(both["bar"]), 2))
    put("comp.cbe150.reuseErr", sci(float(rows[("150", "false", "false")][0]["gap"]), 2, sign=True))
    put("comp.cbe150.rootInterpOverLadder", f"{int(both['equivalents']) / ladder_calls:.3f}")


def call_carry_numbers():
    """Compare the verified four-option calculation with the three i-PI rings."""
    import json
    import re

    summary = json.loads((ROOT / "results/checks/carry.json").read_text())
    cases = summary["cases"]
    nums = (ROOT / "results/snellius-nums.tex").read_text()
    reference = re.search(r"comp\.cbe150\.ipiLadderGrads}{([\d,]+)}", nums)
    ladder = int(reference[1].replace(",", ""))
    best = cases["150/irsc"]
    calls = best["equivalents"]
    assert calls < ladder and abs(best["relative_error"]) < best["estimate"]
    assert cases["300/ic"]["equivalents"] == cases["300/i"]["equivalents"]
    record = (ROOT / "records/benchmarks/elja/call_carry_profile.txt").read_text()
    put("comp.carry.commit", re.search(r"si_commit=([0-9a-f]{40})", record)[1][:7])
    put("comp.cbe150.carryGrads", f"{calls:,}")
    put("comp.cbe150.carryDefaultGrads", f"{cases['150/t']['equivalents']:,}")
    put("comp.cbe150.carrySec", f"{best['median_seconds']:.2f}")
    put("comp.cbe150.carryErr", sci(best["relative_error"], 2, sign=True))
    put("comp.cbe150.carryBar", sci(best["estimate"], 2))
    put("comp.cbe150.carryOverLadder", f"{calls / ladder:.3f}")
    put("comp.cbe150.carryBelowLadderPct", f"{100 * (1 - calls / ladder):.0f}")
    for t in ("300", "200", "100"):
        put(f"comp.cbe{t}.carryGrads", f"{cases[t + '/irsc']['equivalents']:,}")
        if t != "300":
            put(f"comp.cbe{t}.carryDefaultGrads", f"{cases[t + '/t']['equivalents']:,}")


def family_inversion_numbers():
    """Inverted-barrier transmission beside G on the benchmark families."""
    import math
    import re

    text = (ROOT / "records" / "benchmarks" / "family_inversion_multisystem.txt").read_text()
    row = re.compile(r"(\S+)\.row rho=([\d.]+) exact=([\d.]+).*?G=([+-][\d.]+)% G_dyn=([+-][\d.]+)%")
    inv = re.compile(r"(\S+)\.(inv|inv-path) x=([\d.]+) beta=\S+ ln_kappa=(\S+)")
    rows, plain, path = {}, {}, {}
    for line in text.splitlines():
        m = row.match(line)
        if m:
            rows[(m[1], m[2])] = (float(m[3]), float(m[4]), float(m[5]))
        m = inv.match(line)
        if m:
            (plain if m[2] == "inv" else path)[(m[1], m[3])] = float(m[4])
    tags = {
        "gaussian.a6": "gau6", "gaussian.a12": "gau12", "broad-sech.a8": "broad8",
        "broad-sech.a12": "broad12", "lorentz2.a8": "lor8", "lorentz2.a12": "lor12",
        "asym-eckart-0.5.a6": "asymA6", "asym-eckart-0.5.a12": "asymA12",
        "asym-eckart-1.0.a6": "asymB6", "asym-eckart-1.0.a12": "asymB12",
    }
    sym_all, sym_window, sym_g, asym_inv, asym_path, asym_g, sym_rows = [], [], [], [], [], [], 0
    for name, tag in tags.items():
        errs = {"G": [], "Gdyn": [], "inv": [], "path": []}
        for (family, rho), (exact, g, gdyn) in rows.items():
            if family != name:
                continue
            e_inv = 100 * math.expm1(plain[(family, rho)] - exact)
            errs["G"].append(abs(g))
            errs["Gdyn"].append(abs(gdyn))
            errs["inv"].append(abs(e_inv))
            if (family, rho) in path:
                errs["path"].append(abs(100 * math.expm1(path[(family, rho)] - exact)))
            if name.startswith("asym"):
                continue
            sym_rows += 1
            sym_all.append(abs(e_inv))
            sym_g.append(abs(g))
            if float(rho) <= 2.0:
                sym_window.append(abs(e_inv))
            if rho == "3.0000":
                put(f"inv.{tag}.r3.G", f"{g:+.1f}")
                put(f"inv.{tag}.r3.inv", f"{e_inv:+.2f}")
        put(f"inv.{tag}.maxG", f"{max(errs['G']):.2f}")
        put(f"inv.{tag}.maxGdyn", f"{max(errs['Gdyn']):.2f}")
        put(f"inv.{tag}.maxInv", f"{max(errs['inv']):.2f}")
        if errs["path"]:
            put(f"inv.{tag}.maxPath", f"{max(errs['path']):.3f}")
            asym_inv.append(max(errs["inv"]))
            asym_path.append(max(errs["path"]))
            asym_g.append(max(errs["G"]))
    put("inv.sym.rows", str(sym_rows))
    put("inv.sym.maxInv", f"{max(sym_all):.2f}")
    put("inv.sym.maxInvTwo", f"{max(sym_window):.3f}")
    put("inv.sym.maxG", f"{max(sym_g):.0f}")
    put("inv.asym.maxInv", f"{max(asym_inv):.2f}")
    put("inv.asym.minInv", f"{min(asym_inv):.2f}")
    put("inv.asym.maxPath", f"{max(asym_path):.3f}")
    put("inv.asym.maxG", f"{max(asym_g):.2f}")
    put("inv.asym.minG", f"{min(asym_g):.3f}")
    # H + CH4: the inverted barrier against the second-order flux integral.
    flux = {m[1]: float(m[2]) for m in re.finditer(r"cbe\.row T=([\d.]+) .*?log_flux=([\d.]+)", text)}
    inverted = {m[1]: float(m[2]) for m in re.finditer(r"cbe\.inv x=([\d.]+) beta=\S+ ln_kappa=([\d.]+)", text)}
    gaps = [abs(100 * math.expm1(inverted[f"{float(t):.4f}"] - v)) for t, v in flux.items()]
    put("inv.cbe.maxGap", f"{max(gaps):.1f}")
    put("inv.cbe.t300.gap", f"{100 * math.expm1(inverted['300.0000'] - flux['300.0']):+.2f}")


def _oracle_ln():
    out = {}
    for l in (DATA / "records" / "eckart-morse" / "acc1x-rows.txt").read_text().splitlines():
        if l.startswith("oracle eckart-morse-oracle"):
            parts = l.split()
            out[parts[2].split("=")[1]] = float(parts[7])
    return out


def fluctuation_factor_numbers():
    """Sampled anharmonic factor of the fluctuations perpendicular to the orbit."""
    import math
    import re

    text = (ROOT / "records" / "benchmarks" / "fluctuation_factor.txt").read_text()
    for m in re.finditer(
        r"eckart-morse\.sigma=([\d.]+) transverse=true exact_shift=([+-][\d.]+) .*?sampled_annealed=([+-][\d.]+) first_order=Ok\(([\d.]+)",
        text,
    ):
        tag = {"0.5": "half", "1": "one", "2": "two"}[m[1]]
        # The exact shift is the converged coupled-channel reference.
        put(f"fluct.em.{tag}.exact", f"{_oracle_ln()[m[1]] - _oracle_ln()['uncoupled']:+.3f}")
        put(f"fluct.em.{tag}.sampled", f"{float(m[3]):+.3f}")
        put(f"fluct.em.{tag}.first", f"{float(m[4]):+.3f}")
    for path in ("orbit", "reactant"):
        m = re.search(rf"cbe\.annealed T=300 path={path} mean=([+-][\d.]+) bar=([\d.]+)", text)
        put(f"fluct.cbe.t300.{path}", f"{float(m[1]):+.2f}")
        put(f"fluct.cbe.t300.{path}Bar", f"{float(m[2]):.2f}")
    m = re.search(r"cbe\.anharmonic T=300 .*?ln_ratio=([+-][\d.]+) bar=([\d.]+)", text)
    put("fluct.cbe.t300.ratio", f"{float(m[1]):+.2f}")
    put("fluct.cbe.t300.ratioBar", f"{float(m[2]):.2f}")
    m = re.search(r"cbe\.anharmonic T=250 .*?ln_ratio=([+-][\d.]+) bar=([\d.]+)", text)
    put("fluct.cbe.t250.ratio", f"{float(m[1]):+.2f}")
    put("fluct.cbe.t250.ratioBar", f"{float(m[2]):.2f}")
    put("fluct.cbe.t250.factor", f"{math.exp(float(m[1])):.2f}")
    m = re.search(r"cbe-nq256\.anharmonic T=300 .*?ln_ratio=([+-][\d.]+) bar=([\d.]+)", text)
    put("fluct.cbe.t300.ratioFine", f"{float(m[1]):+.2f}")
    put("fluct.cbe.t300.ratioFineBar", f"{float(m[2]):.2f}")
    m = re.search(r"cbe\.reactant separation=(\d+)", text)
    put("fluct.cbe.separation", m[1])


def goswami_headtohead_numbers():
    """Crossover theories on the symmetric Eckart barrier (closed-form record)."""
    rec = load("records/goswami-eckart-headtohead.json")
    names = {0.6: "r06", 1.0: "r1", 1.2: "r12", 1.5: "r15", 2.0: "r2", 3.0: "r3", 6.0: "r6"}
    cols = {"uniform_lo": "uni", "instanton_pc_linear": "pcLin", "instanton_pc_cumulant": "pcExp", "w0w2": "flux", "sctst2": "sctst"}
    window = []
    for row in rec["rows"]:
        if 0.6 <= row["rho"] <= 1.5:
            window.append(abs(100 * row["rel_err"]["uniform_lo"]))
        tag = names.get(round(row["rho"], 3))
        if tag is None:
            continue
        for col, short in cols.items():
            value = row["rel_err"][col]
            if value is not None:
                put(f"gos.h2h.eck{row['alpha']}.{tag}.{short}", f"{100 * value:+.1f}" if abs(100 * value) >= 1 else f"{100 * value:+.2f}")
    short = {"gaussian": "gau", "lorentz2": "lor", "broad-sech": "broad"}
    win = []
    for row in rec["non_eckart_rows"]:
        err = 100 * row["rel_err"]["sctst2"]
        if 0.59 <= row["rho"] <= 1.51:
            win.append((abs(err), abs(100 * row["rel_err"]["goswami_benchmark"])))
        tag = {1.0: "r1", 1.5: "r15"}.get(round(row["rho"], 3))
        if tag:
            put(f"gos.h2h.{short[row['barrier']]}{row['alpha']}.{tag}.sctst", f"{err:+.1f}")
    put("gos.h2h.nonEck.rows", str(len(win)))
    put("gos.h2h.nonEck.sctstMax", f"{max(s for s, _ in win):.0f}")
    put("gos.h2h.nonEck.gMax", f"{max(g for _, g in win):.1f}")
    put("gos.h2h.nonEck.gWins", str(sum(g < s for s, g in win)))
    put("gos.h2h.uniCheck", sci(rec["uniform_lo_check"]["max_abs_diff_ln_kappa"], 1))
    fourth = rec["fourth_order_rows"]
    put("gos.h2h.svpt.exactGap", sci(max(abs(r["kappa_exact_here"] / r["kappa_exact_published"] - 1) for r in fourth), 1))
    for r in fourth:
        if r["u"] in (6, 12, 20):
            for col, short in (("svpt4", "s4"), ("msvpt2", "m2"), ("msvpt4", "m4"), ("w0w2", "G")):
                put(f"gos.h2h.svpt.u{r['u']}.{short}", f"{100 * r['rel_err'][col]:+.2f}")
    put("gos.h2h.uniWinMin", f"{min(window):.0f}")
    put("gos.h2h.uniWinMax", f"{max(window):.0f}")


def natural(name):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", name.split("/")[-1])]


def tsv_commands():
    """Driver commands behind the TSV rows the bead-sequence tables read.

    Each maps to the records it wrote. Collector scripts that only copied a
    value are left out.
    """
    out = {}
    for line in (DATA / TSV_RECORD).read_text().splitlines()[1:]:
        _, _, _, source, command = line.split("\t")
        name = source.split("/")[-1]
        if not name.startswith(TSV_SOURCES) or command.startswith(("python3 collect_", "python3 build_")):
            continue
        if (DATA / "records" / name).exists():
            name = "records/" + name
        names = out.setdefault(command, [])
        if name not in names:
            names.append(name)
    return {c: sorted(n, key=natural) for c, n in out.items()}


def record_map():
    rows, items, shown = [], [], set()

    def item(command, names):
        # The records store the command in the layout of the code
        # repository they were written in, where these drivers sat under
        # code/; here they sit under scripts/.
        command = re.sub(r"(^|\s)code/", r"\1scripts/", command)
        if command in shown:
            return
        shown.add(command)
        files = ", ".join(r"\texttt{" + tex_text(n) + "}" for n in names)
        items.append(row([r"\item \texttt{" + tex_text(command) + "} writes " + files], end=""))

    for display, recs in DISPLAYS:
        for r in recs:
            assert (DATA / r).exists(), r
            rec = load(r) if r.endswith(".json") else None
            own = rec.get("command") if isinstance(rec, dict) else None
            own = own or UNSTAMPED.get(r)
            if own:
                item(own, [r])
            if r == TSV_RECORD:
                for command, names in tsv_commands().items():
                    item(command, names)
        files = ", ".join(r"\texttt{" + tex_text(r) + "}" for r in recs)
        rows.append(row([display, files]))
    write_table("si-map", rows)
    write_table("si-commands", items)


def borane_numbers():
    """Compare absolute rates at matched inverse temperatures on the reconstructed surface."""
    with (DATA / "borane-rates.csv").open() as handle:
        records = list(csv.DictReader(handle))
    with (DATA / "borane-chirped-outcomes.csv").open() as handle:
        outcomes = list(csv.DictReader(handle))

    def curve(label):
        rows = sorted((float(r["1000_over_T"]), float(r["log10_rate_per_s"]))
                      for r in records if r["method"] == label)
        x, y = np.array(rows).T
        if not np.all(np.diff(x) > 0):
            raise ValueError(f"duplicate inverse temperatures in {label}")
        return x, y

    search = load("borane-li-search-comparison.json")
    for label, arm in search["arms"].items():
        prefix = f"borane.search.{label}."
        for name, key in (("iterations", "iterations"), ("fresh", "fresh_calculations"),
                          ("nativeHits", "native_geometry_hits"), ("archiveHits", "archive_hits")):
            put(prefix + name, str(arm[key]))
        for key in ("optimization", "path_preparation", "total"):
            put(prefix + key.replace("_", ""), str(arm["phase_requests"][key]))
        put(prefix + "temperature", f"{arm['temperature_K']:.3f}")
        put(prefix + "rate", f"{arm['log10_rate_per_s']:.5f}")
        put(prefix + "force", f"{arm['max_bead_residual_eV_per_angstrom']:.5f}")
    put("borane.search.extra", str(-search["fresh_calculations_saved"]))
    put("borane.search.predictions", str(search["arms"]["gpridge"]["search_counts"]["model_predictions"]))
    put("borane.search.tolerance", f"{search['arms']['direct']['residual_tolerance_eV_per_angstrom']:.5f}")

    mep = load("borane-mep-solve.json")
    rate = load("borane-mep-rate.json")
    put("borane.mep.temperature", f"{rate['temperature_K']:.3f}")
    put("borane.mep.logRate", f"{rate['log10_rate_per_s']:.5f}")
    put("borane.mep.optimization", str(mep["surface_calls"]["optimization"]))
    put("borane.mep.requests", str(mep["total_requests"]))
    put("borane.mep.fresh", str(mep["fresh_electronic_gradients"]))
    exact = load("borane-exact-temperature.json")
    assert exact["temperature_K"] == rate["temperature_K"]
    assert exact["log10_rate_per_s"]["LI240"] == rate["log10_rate_per_s"]
    for key in ("iPI32", "iPI64", "iPI_extrapolated"):
        difference = exact["LI_relative_difference_percent"][key]
        put(f"borane.exact.{key.replace('_', '')}", f"{difference:.2f}")
    dlfind = load("borane-dlfind-32.json")
    assert dlfind["temperature_K"] == exact["temperature_K"]
    assert 2 * dlfind["half_path_images"] == dlfind["ipi_beads"] == 32
    assert dlfind["iPI_log10_rate_per_s"] == exact["log10_rate_per_s"]["iPI32"]
    put("borane.dlfind.rate", f"{dlfind['DL_FIND_rate_per_s'] * 1e11:.4f}")
    put("borane.dlfind.gap", f"{100 * (dlfind['DL_FIND_over_iPI'] - 1):.2f}")
    fine_dlfind = load("borane-dlfind-64.json")
    assert fine_dlfind["temperature_K"] == exact["temperature_K"]
    assert 2 * fine_dlfind["half_path_images"] == fine_dlfind["ipi_beads"] == 64
    assert fine_dlfind["iPI_log10_rate_per_s"] == exact["log10_rate_per_s"]["iPI64"]
    put("borane.dlfind.fineRate", f"{fine_dlfind['DL_FIND_rate_per_s'] * 1e11:.4f}")
    put("borane.dlfind.fineGap", f"{100 * (fine_dlfind['DL_FIND_over_iPI'] - 1):.2f}")
    put("borane.dlfind.liGap", f"{100 * (fine_dlfind['LI_over_DL_FIND'] - 1):.2f}")
    optimizers = load("borane-ipi-optimizers.json")
    assert optimizers["NicholsOptimizer"]["log10_rate_per_s"] == exact["log10_rate_per_s"]["iPI64"]
    for name, label in (("LanczosOptimizer", "lanczos"), ("NROptimizer", "newton")):
        put(f"borane.ipi.{label}Gap", f"{optimizers[name]['difference_from_Nichols_percent']:.3f}")
    max_force = max(row["max_residual_eV_per_angstrom"] for row in optimizers.values())
    put("borane.ipi.maxForce", f"{max_force:.6f}")
    initial_phases = mep["surface_calls"]
    assert initial_phases["total"] + mep["preparation"]["requests"] == mep["total_requests"]
    requests = mep["total_requests"]
    fresh_gradients = [mep["fresh_electronic_gradients"]]
    continuation_rows = [
        f"0.05 & {rate['temperature_K']:.3f} & {rate['log10_rate_per_s']:.5f} & "
        f"{initial_phases['optimization']} & {initial_phases['rate']} & "
        f"{mep['total_requests']} & -- & -- & {mep['fresh_electronic_gradients']}" + r" \\"
    ]
    levels = load("borane-mep-continuation.json")["levels"]
    for level in levels:
        phases = level["phase_requests"]
        worker = level["worker_counts"]
        assert phases["total"] == sum(n for key, n in phases.items() if key != "total")
        assert phases["total"] == worker["requests"]
        assert worker["requests"] == (
            worker["ase_calculate"] + worker["live_cache_hits"] + worker["coalesced"]
        )
        requests += worker["requests"]
        fresh_gradients.append(worker["ase_calculate"])
        continuation_rows.append(
            f"{level['depth_eV']:.2f} & {level['temperature_K']:.3f} & "
            f"{level['log10_rate_per_s']:.5f} & {phases['optimization']} & "
            f"{phases['rate']} & {phases['total']} & {worker['live_cache_hits']} & "
            f"{worker['coalesced']} & {worker['ase_calculate']}" + r" \\"
        )
    (TABLES / "borane-continuation.tex").write_text("\n".join(continuation_rows) + "\n")
    put("borane.continuation.requests", f"{requests:,}")
    put("borane.continuation.fresh", f"{sum(fresh_gradients):,}")
    put("borane.continuation.minFresh", f"{min(fresh_gradients):,}")
    put("borane.continuation.maxFresh", f"{max(fresh_gradients):,}")
    surfaces = load("borane-ipi-cold-surface-residuals.json")
    put("borane.surfaces.temperature", f"{surfaces['temperature_K']:.2f}")
    put("borane.surfaces.geometries", str(surfaces["distinct_geometries"]))
    put("borane.surfaces.tolerance", f"{surfaces['tolerance_eV_per_angstrom']:.5f}")
    for name, surface in surfaces["surfaces"].items():
        for method, result in surface["discretization_comparison"].items():
            put(f"borane.surfaces.{name}.{method}", f"{result['max_eV_per_angstrom']:.6f}")

    replay = load("borane-orca-provider-comparison.json")
    np.testing.assert_allclose(replay["temperature_K"], surfaces["temperature_K"], rtol=0, atol=1e-12)
    assert replay["distinct_geometries"] == surfaces["distinct_geometries"]
    put("borane.orcaReplay.energy", sci(replay["differences"]["energy_eV"]["max_abs"]))
    put("borane.orcaReplay.gradient", sci(replay["differences"]["gradient_eV_per_angstrom"]["max_abs"]))

    restart = load("borane-exact-restart-temperature.json")
    native_restart = load("borane-restart-native.json")
    band = native_restart["lineb"]
    counts = native_restart["evaluation_counts"]
    cache = counts["rgpot_results"]
    calibration = native_restart["source_level_evaluation_counts"]
    assert band["temperature"] == restart["temperature_K"]
    assert counts["potential_calls"]["total"] == cache["computed"] + cache["served"]
    assert cache["computed"] == native_restart["physical_launches"] == native_restart["scf_convergence_reports"]
    assert sum(band["rate_calls"].values()) == counts["surface_calls"]["rate"]
    for key, number in {
        "requests": counts["potential_calls"]["total"],
        "computed": cache["computed"],
        "served": cache["served"],
        "displacements": band["rate_calls"]["curvature"],
        "orbit": band["rate_calls"]["bead"],
        "optimization": counts["surface_calls"]["optimization"],
        "calibration": calibration["rgpot_results"]["computed"],
        "seed": counts["surface_calls"]["seed"],
        "pathPrep": counts["surface_calls"]["path_preparation"],
        "dynamics": counts["surface_calls"]["dynamics"],
        "quadrature": counts["surface_calls"]["quadrature"],
        "output": counts["potential_calls"]["output"],
    }.items():
        put(f"borane.restart.{key}", str(number))
    surface = counts["surface_calls"]
    assert surface["total"] == sum(v for k, v in surface.items() if k != "total")
    assert counts["potential_calls"]["total"] == surface["total"] + counts["potential_calls"]["output"]
    force_checks = load("borane-restart-force-checks.json")
    assert restart["temperature_K"] == force_checks["temperature_K"]
    put("borane.restart.temperature", f"{restart['temperature_K']:.3f}")
    rates = restart["log10_rate_per_s"]
    for ring in force_checks["rings"]:
        size = ring["beads"]
        assert rates[f"iPI{size}"] == ring["printed_log10_rate_per_s"]
        assert ring["provider_results"] == {"computed": size // 2, "served": 0}
        assert ring["phase_check_additional_requests"] == 0
        for residual in ring["discretization_comparison"].values():
            assert residual["max_eV_per_angstrom"] < force_checks["tolerance_eV_per_angstrom"]
        gap = restart["LI_relative_difference_percent"][f"iPI{size}"]
        put(f"borane.restart.gap{size}", f"{gap:.2f}")
    refinement = 100 * math.expm1(math.log(10) * (rates["iPI128"] - rates["iPI64"]))
    put("borane.restart.refinement", f"{refinement:.2f}")

    cold = load("borane-exact-cold-temperature.json")
    endpoint = min(levels, key=lambda row: row["temperature_K"])
    assert cold["temperature_K"] == endpoint["temperature_K"]
    cold_rates = cold["log10_rate_per_s"]
    assert cold_rates["LI240"] == endpoint["log10_rate_per_s"]

    cold_dlfind = load("borane-cold-dlfind-64.json")
    assert cold_dlfind["temperature_K"] == cold["temperature_K"]
    assert cold_dlfind["iPI_log10_rate_per_s"] == cold_rates["iPI64"]
    assert cold_dlfind["LI_log10_rate_per_s"] == cold_rates["LI240"]
    assert 2 * cold_dlfind["half_path_images"] == cold_dlfind["ipi_beads"] == 64
    put("borane.cold.dlfindRate", f"{cold_dlfind['DL_FIND_rate_per_s'] * 1e18:.4f}")
    put("borane.cold.dlfindGap", f"{100 * (cold_dlfind['DL_FIND_over_iPI'] - 1):.2f}")
    put("borane.cold.liBelow", f"{100 * (1 - cold_dlfind['LI_over_DL_FIND']):.2f}")
    for stage in ("orbit", "rate"):
        count = cold_dlfind[f"{stage}_counts"]["electronic_gradients"]
        put(f"borane.cold.{stage}Gradients", f"{count:,}")

    put("borane.cold.temperature", f"{cold['temperature_K']:.3f}")
    for label, key in (("fine", "iPI64"), ("finest", "iPI128"), ("limit", "iPI_extrapolated")):
        difference = 100 * math.expm1(math.log(10) * (cold_rates["LI240"] - cold_rates[key]))
        np.testing.assert_allclose(difference, cold["LI_relative_difference_percent"][key], atol=1e-12, rtol=0)
        put("borane.cold." + label, f"{difference:+.2f}")
    comparison = np.genfromtxt(DATA / "borane-native-ipi-bead-limit.csv", delimiter=",", names=True)
    native = comparison["log10_LI_interpolated"]
    coarse, fine = comparison["log10_iPI32"], comparison["log10_iPI64"]
    limit = fine + (fine - coarse) / 3
    np.testing.assert_allclose(limit, comparison["log10_iPI_extrapolated"], rtol=0, atol=1e-13)
    put("borane.cross.count", str(len(native)))
    put("borane.cross.lowT", f"{min(comparison['temperature_K']):.2f}")
    put("borane.cross.highT", f"{max(comparison['temperature_K']):.2f}")
    for label, reference in (("finite", fine), ("limit", limit)):
        gap = 100 * np.abs(np.expm1(np.log(10) * (native - reference)))
        put(f"borane.cross.{label}", f"{max(gap):.2f}")
    for label, method in (("uniform", "Spectral (uniform time)"), ("chirped", "Spectral (chirped time)")):
        x_ref, spectral_rate = curve(method)
        matches = np.isclose(1000 / comparison["temperature_K"][:, None], x_ref, rtol=1e-13, atol=0)
        li_row, spectral_row = np.nonzero(matches)
        gap = 100 * np.abs(np.expm1(np.log(10) * (spectral_rate[spectral_row] - fine[li_row])))
        put(f"borane.cross.{label}Count", str(len(gap)))
        put(f"borane.cross.{label}", f"{max(gap):.2f}")
    with (DATA / "borane-continuation-ring-residuals.csv").open() as handle:
        residuals = list(csv.DictReader(handle))
    temperatures = {row["temperature_K"] for row in residuals}
    assert len(temperatures) == len(residuals)
    assert all(int(row["beads"]) == int(row["exact_coordinate_matches"])
               and int(row["rounded_coordinate_matches"]) == 0 for row in residuals)
    maxima = [float(row["max_force_eV_per_angstrom"]) for row in residuals]
    put("borane.continuation.checked", str(len(residuals)))
    first_turn = sum(int(row["max_force_bead"]) == 0 for row in residuals)
    second_turn = sum(2 * int(row["max_force_bead"]) == int(row["beads"]) for row in residuals)
    put("borane.continuation.firstTurn", str(first_turn))
    put("borane.continuation.secondTurn", str(second_turn))
    put("borane.continuation.minMaxForce", f"{min(maxima):.5f}")
    put("borane.continuation.maxMaxForce", f"{max(maxima):.5f}")
    with (DATA / "borane-isotope-harmonics.csv").open() as handle:
        isotope_rows = list(csv.DictReader(handle))
    by_mass = sorted(isotope_rows, key=lambda row: float(row["boron_mass"]))
    for label, row in zip(("light", "natural", "heavy"), by_mass, strict=True):
        put(f"borane.isotope.{label}", f"{float(row['crossover_K']):.2f}")

    fixed = load("borane-fixed-band.json")
    worker = fixed["worker"]
    put("borane.fixed.temperature", f"{fixed['temperature_K']['candidate']:.3f}")
    put("borane.fixed.referenceTemperature", f"{fixed['temperature_K']['archived']:.3f}")
    put("borane.fixed.rate", f"{fixed['log10_rate_per_s']['candidate']:.5f}")
    put("borane.fixed.referenceRate", f"{fixed['log10_rate_per_s']['archived']:.5f}")
    put("borane.fixed.requests", str(worker["requests"]))
    put("borane.fixed.electronic", str(worker["ase_calculate"]))
    mode = load("borane-saddle-mode.json")
    unstable, = [w for w in mode["signed_frequencies_cm-1"] if w < 0]
    put("borane.saddle.imaginary", f"{abs(unstable):.1f}")
    harmonics = load("borane-harmonics.json")
    markers = np.genfromtxt(DATA / "borane-published-markers.csv", delimiter=",", names=True)
    log_gap = abs(markers["thesis_log10_rate_per_s"] - markers["journal_log10_rate_per_s"])
    put("borane.thesis.markers", str(len(markers)))
    put("borane.thesis.maxGap", f"{log_gap.max():.3f}")
    classical = np.genfromtxt(DATA / "borane-thesis-htst.csv", delimiter=",", names=True)
    slope, _ = np.polyfit(classical["inverse_temperature_1000_per_K"], classical["log10_rate_per_s"], 1)
    barrier = -slope * 1000 * 8.617333262145e-5 * np.log(10)
    put("borane.thesis.barrier", f"{barrier:.4f}")
    put("borane.pyscf.electronic", f"{harmonics['models']['pyscf']['electronic_barrier_eV']:.4f}")
    for model in ("pyscf", "conventional"):
        result = harmonics["models"][model]
        put(f"borane.{model}.zpe", f"{result['zpe_corrected_barrier_eV']:.4f}")
        put(f"borane.{model}.crossover", f"{result['crossover_K']:.1f}")
    for label, field in (("text", "crossover_text_K"), ("caption", "crossover_figure_caption_K")):
        put(f"borane.paper.crossover.{label}", str(harmonics["paper"][field]))
    put("borane.paper.zpe", f"{harmonics['paper']['zpe_corrected_barrier_eV']:.2f}")

    li_label = "LI-NEB (10 images, 240 beads)"
    x, li = curve(li_label)
    with (DATA / "borane-ring-residuals.csv").open() as handle:
        rings = list(csv.DictReader(handle))
    temperatures = np.array([float(row["temperature_K"]) for row in rings])
    if len(rings) != len(x) or not np.allclose(np.sort(1000 / temperatures), x, rtol=1e-12, atol=0):
        raise ValueError("LI force residuals and rate records must cover the same temperatures")
    maxima = [float(row["max_force_eV_per_angstrom"]) for row in rings]
    put("borane.ring.count", str(len(rings)))
    put("borane.ring.min", f"{min(maxima):.3f}")
    put("borane.ring.max", f"{max(maxima):.3f}")
    xi, ipi = curve("i-PI (64 beads)")
    inside = (x >= xi.min()) & (x <= xi.max())
    max_gap = np.max(np.abs(li[inside] - np.interp(x[inside], xi, ipi)))
    paper_x, paper = np.array(sorted(
        (float(r["1000_over_T"]), float(r["log10_rate_minus_paper"]))
        for r in records if r["method"] == li_label and r["log10_rate_minus_paper"]
    )).T
    # Any affine correction is a convex combination of its endpoint values.
    # Half the largest deviation from the endpoint chord bounds its maximum error below.
    chord = np.interp(paper_x, paper_x[[0, -1]], paper[[0, -1]])
    affine_error_bound = np.max(np.abs(paper - chord)) / 2
    put("borane.li.paper.affineBound", f"{10**affine_error_bound:.3f}")
    xu, uniform = curve("Spectral (uniform time)")
    xc, chirped = curve("Spectral (chirped time)")
    indices = np.searchsorted(xu, xc)
    if not np.array_equal(xu[indices], xc):
        raise ValueError("chirped and uniform temperatures do not match")
    put("borane.li.ipi.percent", f"{100 * np.expm1(np.log(10) * max_gap):.2f}")
    put("borane.li.paper.count", str(len(paper)))
    put("borane.li.paper.low", f"{10**min(paper):.2f}")
    put("borane.li.paper.high", f"{10**max(paper):.2f}")
    matches = np.isclose(xc[:, None], xi, rtol=1e-14, atol=0)
    if not np.all(matches.sum(axis=1) == 1):
        raise ValueError("each returned chirped rate requires one i-PI rate at its temperature")
    ratios = 10 ** (chirped - ipi[matches.argmax(axis=1)])
    put("borane.spectral.ipi.low", f"{ratios.min():.5f}")
    put("borane.spectral.ipi.high", f"{ratios.max():.5f}")
    put("borane.spectral.count", str(len(chirped)))
    put("borane.spectral.refused", str(sum(r["outcome"] == "refused" for r in outcomes)))
    put("borane.spectral.gap", sci(np.max(np.abs(uniform[indices] - chirped)), 2))
    with (DATA / "borane-costs.csv").open() as handle:
        costs = list(csv.DictReader(handle))
    paired = {r["temperature_K"] for r in outcomes if r["outcome"] == "returned_rate"}
    with (DATA / "borane-spectral-phase-counts.csv").open() as handle:
        phase_counts = list(csv.DictReader(handle))
    paired_counts = {}
    for method, key in (("Spectral (uniform)", "uniform"), ("Spectral (chirped-strict)", "chirped")):
        rows = [r for r in costs if r["method"] == method and r["temperature_K"] in paired]
        if (len(rows) != len(paired) or {r["temperature_K"] for r in rows} != paired
                or any(r["outcome"] != "returned_rate" for r in rows)):
            raise ValueError(f"incomplete paired cost records for {method}")
        arm = "uniform" if key == "uniform" else "chirped-strict"
        by_temperature = {}
        for row in rows:
            temperature = row["temperature_K"]
            phases = [p for p in phase_counts if p["arm"] == arm and p["temperature_K"] == temperature]
            if (len(phases) != 4 or {p["phase"] for p in phases} != {"seed", "optimization", "surrogate", "rate"}
                    or any(p["outcome"] != "returned_rate" for p in phases)):
                raise ValueError(f"incomplete spectral phases for {arm} at {temperature} K")
            requested = sum(int(row[phase]) for phase in ("search", "output", "rate"))
            computed = int(row["computed_gradient_callbacks"])
            if computed != requested - int(row["cache_hits"]) or row["ase_calculations"]:
                raise ValueError(f"inconsistent callback boundary for {arm} at {temperature} K")
            hessians = int(row["electronic_hessians"])
            counts = {"requested": requested, "computed": computed, "hessians": hessians}
            for name, column in (("requested", "callback_requested"), ("computed", "callback_computed"),
                                 ("hessians", "electronic_hessians")):
                if counts[name] != sum(int(p[column] or 0) for p in phases):
                    raise ValueError(f"phase and whole-attempt {name} differ for {arm} at {temperature} K")
            counts["search"] = int(row["search"])
            counts["rate"] = int(row["rate"])
            by_temperature[temperature] = counts
        paired_counts[key] = by_temperature
        put(f"borane.hessians.{key}", str(sum(c["hessians"] for c in by_temperature.values())))
        put(f"borane.callbacks.{key}", str(sum(c["requested"] for c in by_temperature.values())))
        put(f"borane.callbacks.computed.{key}", str(sum(c["computed"] for c in by_temperature.values())))
    for field in ("requested", "computed", "hessians"):
        lower = sum(paired_counts["chirped"][t][field] < paired_counts["uniform"][t][field] for t in paired)
        put(f"borane.chirp.lower.{field}", str(lower))
    for field, sign in (("search", 1), ("rate", -1)):
        difference = sum(paired_counts["chirped"][t][field] - paired_counts["uniform"][t][field] for t in paired)
        put(f"borane.chirp.{field}.change", str(sign * difference))
    refused = [r for r in costs if r["method"] == "Spectral (chirped-strict)" and r["outcome"] == "refused"]
    put("borane.hessians.refused", str(sum(int(r["electronic_hessians"]) for r in refused)))
    put("borane.cost.chirped.refusedHess", f"{sum(int(r['electronic_hessians']) for r in refused):,}")
    for method, key in (
        ("i-PI", "ipi"),
        ("LI-NEB", "lineb"),
        ("Spectral (uniform)", "uniform"),
        ("Spectral (chirped-strict)", "chirped"),
    ):
        mrows = [r for r in costs if r["method"] == method]
        ok = [r for r in mrows if r["outcome"] == "returned_rate"]
        tots_ok = [int(r["search"]) + int(r["output"]) + int(r["rate"]) for r in ok]
        tots_all = [int(r["search"]) + int(r["output"]) + int(r["rate"]) for r in mrows]
        put(f"borane.cost.{key}.count", str(len(ok)))
        put(f"borane.cost.{key}.median", f"{int(round(float(np.median(tots_ok)))):,}")
        put(f"borane.cost.{key}.total", f"{sum(tots_ok):,}")
        put(f"borane.cost.{key}.totalAll", f"{sum(tots_all):,}")
        fresh = [int(r["computed_gradient_callbacks"]) for r in ok if r["computed_gradient_callbacks"]]
        hess = [int(r["electronic_hessians"]) for r in ok if r["electronic_hessians"]]
        if fresh:
            put(f"borane.cost.{key}.medianFresh", f"{int(round(float(np.median(fresh)))):,}")
            put(f"borane.cost.{key}.totalFresh", f"{sum(fresh):,}")
        if hess:
            put(f"borane.cost.{key}.medianHess", f"{int(round(float(np.median(hess)))):,}")
            put(f"borane.cost.{key}.totalHess", f"{sum(hess):,}")
    u_tot = sum(int(r["search"]) + int(r["output"]) + int(r["rate"]) for r in costs if r["method"] == "Spectral (uniform)" and r["outcome"] == "returned_rate")
    u_fresh = sum(int(r["computed_gradient_callbacks"]) for r in costs if r["method"] == "Spectral (uniform)" and r["outcome"] == "returned_rate")
    ipi_tot = sum(int(r["search"]) + int(r["output"]) + int(r["rate"]) for r in costs if r["method"] == "i-PI" and r["outcome"] == "returned_rate")
    li_tot = sum(int(r["search"]) + int(r["output"]) + int(r["rate"]) for r in costs if r["method"] == "LI-NEB" and r["outcome"] == "returned_rate")
    cont_req = int(V["borane.continuation.requests"].replace(",", ""))
    cont_fresh = int(V["borane.continuation.fresh"].replace(",", ""))
    put("borane.cost.ipiOverUniform", f"{ipi_tot / u_tot:.1f}")
    put("borane.cost.linebOverUniform", f"{li_tot / u_tot:.1f}")
    put("borane.cost.contOverUniform", f"{cont_req / u_tot:.1f}")
    put("borane.cost.contFreshOverUniform", f"{cont_fresh / u_fresh:.1f}")
    cold_orbit = int(V["borane.cold.orbitGradients"].replace(",", ""))
    cold_rate = int(V["borane.cold.rateGradients"].replace(",", ""))
    put("borane.cold.dlfindTotal", f"{cold_orbit + cold_rate:,}")


def nlo_evidence_numbers():
    """Projected NLO, reaction-measure, composition, resonant-block and loop record."""
    import math

    rec = load("records/nlo-evidence.json")
    nlo = rec["projected_nlo"]
    put("nlo.gamma", f"{nlo['gamma']:.4f}")
    put("nlo.calls", str(nlo["directional_calls"]))
    ladder = nlo["ladder"]
    put("nlo.hbarMax", f"{ladder[0]['hbar']:g}")
    put("nlo.hbarMin", f"{ladder[-1]['hbar']:g}")
    put("nlo.resMax", sci(abs(ladder[0]["residual"]), 2))
    put("nlo.resMin", sci(abs(ladder[-1]["residual"]), 2))
    put("nlo.lnMax", sci(abs(ladder[0]["log_ratio"]), 2))
    ratios = [a["residual"] / b["residual"] for a, b in zip(ladder, ladder[1:])]
    put("nlo.ratioMin", f"{min(ratios):.2f}")
    put("nlo.ratioMax", f"{max(ratios):.2f}")

    meas = rec["reaction_measure"]
    put("meas.masses", f"{meas['masses']:,}")
    put("meas.lanczos", str(meas["lanczos"]))
    for r in meas["ranks"]:
        tag = {0.2: "a", 0.5: "b", 1.0: "c", 2.0: "d"}[r["beta"]]
        put(f"meas.rank.{tag}", str(r["rank"]))
    put("meas.allHold", "all" if all(b["holds"] for b in meas["brackets"]) else "not all")
    w16 = [b for b in meas["brackets"] if b["rank"] == 16 and b["beta"] == 1.0][0]
    put("meas.r16b1Lo", sci(abs(w16["lower"]), 1))
    put("meas.r16b1Hi", sci(abs(w16["upper"]), 1))

    comp = rec["composition"]
    put("comp1d.t1", f"{comp['local_transmission']:.2f}")
    put("comp1d.resonant", f"{comp['resonant']:.6f}")
    put("comp1d.antiresonant", sci(comp["antiresonant"], 3))
    put("comp1d.lower", sci(comp["coherent_range"][0], 3))
    put("comp1d.mean", f"{comp['phase_mean']:.6f}")
    put("comp1d.series", f"{comp['series_resistance']:.6f}")
    put("comp1d.swing", f"{comp['resonant'] / comp['antiresonant']:.0f}")

    res = rec["resonant_blocks"]["ladder"]
    put("res.hbarMax", f"{res[0]['hbar']:g}")
    put("res.hbarMin", f"{res[-1]['hbar']:g}")
    put("res.loMax", f"{100 * res[0]['lo']:.2f}")
    put("res.loMin", f"{100 * res[-1]['lo']:.3f}")
    put("res.nloMax", f"{100 * res[0]['nlo']:.3f}")
    put("res.nloMin", sci(100 * res[-1]["nlo"], 2))
    rr = [a["nlo"] / b["nlo"] for a, b in zip(res, res[1:])]
    put("res.ratioMin", f"{min(rr):.2f}")
    put("res.ratioMax", f"{max(rr):.2f}")

    rows = rec["ordered_loops"]["rows"]
    dense = [r for r in rows if r["dense_sec"] is not None]
    put("loops.maxGap", sci(max(r["relative_gap"] for r in dense), 1))
    big = dense[-1]
    put("loops.denseN", f"{big['samples']:,}")
    put("loops.denseMs", f"{1e3 * big['dense_sec']:.1f}")
    put("loops.prefixMs", f"{1e3 * big['prefix_sec']:.3f}")
    put("loops.speedup", f"{big['dense_sec'] / big['prefix_sec']:.0f}")
    top = rows[-1]
    put("loops.topN", f"{top['samples']:,}")
    put("loops.topMs", f"{1e3 * top['prefix_sec']:.1f}")
    put("loops.topGiB", f"{top['dense_green_bytes'] / 2**30:.0f}")
    put("loops.rank", str(rec["ordered_loops"]["rank"]))

    nf = rec["normal_form"]
    bench = nf["benchmark"]
    exact = {
        "a": 3 / 8,
        "b": -244 * math.sqrt(2) / 5895,
        "c": 52 / 9825,
        "d_weyl": -9 / 13100,
        "d": -1171 / 12576,
    }
    put("qnf.coefGap", sci(max(abs(bench[k] / v - 1) for k, v in exact.items()), 1))
    put("qnf.buildUs", f"{1e6 * bench['build_seconds']:.0f}")
    with open(ROOT / "records" / "data/records/resonant-scattering/resonant-scattering.csv") as fh:
        ref = {(float(r["h"]), float(r["e"])): float(r["ref"]) for r in csv.DictReader(fh)}
    worst = {}
    for row in nf["resonant"]["rows"]:
        r = ref[(row["hbar"], row["e"])]
        lo, nl = abs(row["lo"] / r - 1), abs(row["nlo"] / r - 1)
        w = worst.setdefault(row["hbar"], [0.0, 0.0])
        w[0], w[1] = max(w[0], lo), max(w[1], nl)
    hs = sorted(worst, reverse=True)
    put("qnf.resLoMax", f"{100 * worst[hs[0]][0]:.2f}")
    put("qnf.resNloMax", f"{100 * worst[hs[0]][1]:.3f}")
    put("qnf.resLoMin", f"{100 * worst[hs[-1]][0]:.2f}")
    put("qnf.resNloMin", f"{100 * worst[hs[-1]][1]:.4f}")
    rq = [worst[a][1] / worst[b][1] for a, b in zip(hs, hs[1:])]
    put("qnf.resRatioMin", f"{min(rq):.2f}")
    put("qnf.resRatioMax", f"{max(rq):.2f}")
    put("qnf.hMax", f"{hs[0]:g}")
    put("qnf.hMin", f"{hs[-1]:g}")
    put("qnf.coupling", f"{nf['resonant']['block_coupling']:.3f}")
    eck = nf["eckart"]
    put("qnf.eckNloMax", sci(eck[0]["nlo"], 1))
    put("qnf.eckNloMin", sci(eck[-1]["nlo"], 1))
    put("qnf.eckHMax", f"{eck[0]['hbar']:g}")
    put("qnf.eckHMin", f"{eck[-1]['hbar']:g}")
    er = [a["nlo"] / b["nlo"] for a, b in zip(eck, eck[1:])]
    put("qnf.eckRatioMin", f"{min(er):.2f}")
    put("qnf.eckRatioMax", f"{max(er):.2f}")

    mt = rec["matched_thermal"]["rows"]
    hs = sorted({r["hbar"] for r in mt}, reverse=True)
    wm = {h: max(abs(r["matched"]) for r in mt if r["hbar"] == h) for h in hs}
    wl = {h: max(abs(r["leading"]) for r in mt if r["hbar"] == h) for h in hs}
    put("mt.hMax", f"{hs[0]:g}")
    put("mt.hMin", f"{hs[-1]:g}")
    put("mt.rMin", f"{min(r['ratio'] for r in mt):g}")
    put("mt.rMax", f"{max(r['ratio'] for r in mt):g}")
    put("mt.loMax", f"{100 * wl[hs[0]]:.1f}")
    put("mt.loMin", f"{100 * wl[hs[-1]]:.2f}")
    put("mt.nloMax", f"{100 * wm[hs[0]]:.2f}")
    put("mt.nloMin", f"{100 * wm[hs[-1]]:.4f}")
    rr = [wm[a] / wm[b] for a, b in zip(hs, hs[1:])]
    put("mt.ratioMin", f"{min(rr):.2f}")
    put("mt.ratioMax", f"{max(rr):.2f}")
    at1 = [r for r in mt if r["ratio"] == 1.0 and r["hbar"] == hs[-1]][0]
    put("mt.crossNlo", f"{100 * abs(at1['matched']):.4f}")
    q = [r for r in mt if r["qnf"] is not None and r["hbar"] == hs[-1]]
    put("mt.qnfAt95", f"{100 * abs([r for r in q if r['ratio'] == 0.95][0]['qnf']):.0f}")
    put("mt.qnfAt99", f"{abs([r for r in q if r['ratio'] == 0.99][0]['qnf']):.0f}")



def _kv(line):
    return dict(re.findall(r"(\w+)=(\S+)", line))


def cbe_matched_numbers():
    """Leading-order matched transform on the CBE H + CH4 surface."""
    lines = (DATA / "records" / "cbe-matched" / "cbe-matched.txt").read_text().splitlines()
    nf = _kv(next(l for l in lines if l.startswith("nf lambda")))
    fam = _kv(next(l for l in lines if l.startswith("family ")))
    top = _kv(next(l for l in lines if l.startswith("top ")))
    solved = [l for l in lines if l.startswith("node ") and "log_kappa" in l]
    refused = [l for l in lines if l.startswith("node ") and "refused" in l]
    gaps = [abs(float(_kv(l)["action_gap"])) for l in lines if l.startswith("amplitude ")]
    rows = {}
    for l in lines:
        if l.startswith("row "):
            kv = _kv(l)
            rows[float(kv["T"])] = kv
    put("mcbe.products", f"{int(nf['products']):,}")
    put("mcbe.cubicGap", sci(float(nf["cubic_gap"]), 1))
    put("mcbe.quarticGap", sci(float(nf["quartic_gap"]), 1))
    put("mcbe.nodes", str(len(solved)))
    put("mcbe.refused", str(len(refused)))
    put("mcbe.orbits", str(len(solved) + len(refused)))
    put("mcbe.forces", f"{int(fam['forces']):,}")
    put("mcbe.hvps", f"{int(fam['hvps']):,}")
    slope_gap = abs(float(top["period_slope_family"]) / float(top["period_slope_nf"]) - 1)
    put("mcbe.slopeGap", f"{100 * slope_gap:.2f}")
    put("mcbe.lnA0", sci(float(top["ln_a_extrapolated"]), 1))
    put("mcbe.actionGap", sci(max(gaps), 1))
    put("mcbe.quadGap", sci(max(float(kv["quadrature_gap"]) for kv in rows.values()), 1))
    rate = load("cbe-rate.json")["rates"]
    for t in (250, 300):
        kv = rows[float(t)]
        r = rate[str(t)]
        ln_u = float(kv["ln_kappa_u"])
        ln_inst = float(kv["ln_kappa_inst"])
        ln_ref = math.log(r["beyer_mctdh"] / r["k_TST"])
        put(f"mcbe.t{t}.lnU", f"{ln_u:.3f}")
        put(f"mcbe.t{t}.lnInst", f"{ln_inst:.3f}")
        put(f"mcbe.t{t}.lnRef", f"{ln_ref:.3f}")
        put(f"mcbe.t{t}.ratio", f"{math.exp(ln_u - ln_ref):.2f}")
        put(f"mcbe.t{t}.ratioInst", f"{math.exp(ln_inst - ln_ref):.2f}")
    tc = min(rows, key=lambda t: abs(float(rows[t]["rho"]) - 1))
    put("mcbe.tc.lnU", f"{float(rows[tc]['ln_kappa_u']):.3f}")
    put("mcbe.tc.T", f"{tc:.1f}")
    put("mcbe.t460.lnU", f"{float(rows[460.0]['ln_kappa_u']):.3f}")
    put("mcbe.t200.lnU", f"{float(rows[200.0]['ln_kappa_u']):.2f}")
    put("mcbe.t200.lnInst", f"{float(rows[200.0]['ln_kappa_inst']):.2f}")
    put("mcbe.cubicDetuning", sci(float(nf["cubic_detuning"]), 1))
    hot = dict(kv.split("=") for kv in rows[460.0]["block"].split(","))
    put("mcbe.t460.blockLo", f"{float(hot['lo']):.3f}")
    put("mcbe.t460.blockRatio", f"{float(hot['k1_over_k0']):.3f}")
    write_csv("cbe-matched", ["T_K", "tau_over_c", "ln_kappa_matched", "ln_kappa_instanton",
                              "primitive", "boundary"],
              [[t, rows[t]["rho"], rows[t]["ln_kappa_u"], rows[t]["ln_kappa_inst"],
                rows[t]["primitive"], rows[t]["boundary"]] for t in sorted(rows)])


EM_PUBLISHED = {  # J. Chem. Phys. 164, 024104 (2026), Table II, exact, 1e-11
    "uncoupled": 2.94, "0.25": 3.00, "0.5": 3.18, "1": 3.42, "2": 3.52, "4": 3.68,
    "8": 3.57, "16": 3.61, "32": 3.63, "64": 3.63, "128": 3.64, "256": 3.64,
}


def eckart_morse_numbers():
    """Coupled-channel oracle against its two exact limits and Table II."""
    lines = (DATA / "records" / "eckart-morse" / "acc1x-rows.txt").read_text().splitlines()
    oracle = {}
    for l in lines:
        if l.startswith("oracle eckart-morse-oracle"):
            parts = l.split()
            sigma = parts[2].split("=")[1]
            oracle[sigma] = {"rate": float(parts[5]), "ln": float(parts[7]), "bar": float(parts[9])}
    exact = load("records/eckart-morse/limits.json")
    limit = exact["wide_shift"]
    exact_unc = exact["uncoupled_ln_kappa"]
    crate_limit = float(_kv(next(l for l in lines if l.startswith("eckart-morse adiabatic-limit")))["ln_ratio"])
    sig = sorted((s for s in oracle if s != "uncoupled"), key=float)
    a, b = sig[-2], sig[-1]
    rich = oracle[b]["ln"] + (oracle[b]["ln"] - oracle[a]["ln"]) / 3
    shift = rich - oracle["uncoupled"]["ln"]
    put("em.uncGap", sci(abs(oracle["uncoupled"]["ln"] - exact_unc), 1))
    put("em.uncBar", sci(oracle["uncoupled"]["bar"], 1))
    put("em.limit", f"{limit:.7f}")
    put("em.naive", f"{exact['partition_ratio_without_closed_channels']:.7f}")
    put("em.closedGap", sci(exact["partition_ratio_without_closed_channels"] - limit, 2))
    put("em.crateLimitGap", sci(abs(crate_limit - limit), 1))
    put("em.limitShift", f"{shift:.7f}")
    put("em.limitGap", sci(abs(shift - limit), 1))
    put("em.sigmaRatio", f"{(oracle[sig[-3]]['ln'] - oracle[a]['ln']) / (oracle[a]['ln'] - oracle[b]['ln']):.2f}")
    put("em.sigA", a)
    put("em.sigB", b)
    put("em.maxBar", sci(max(o["bar"] for o in oracle.values()), 1))
    for key, tag in (("4", "four"), (b, "wide")):
        ours = oracle[key]["rate"] * 1e11
        put(f"em.{tag}.ours", f"{ours:.4f}")
        put(f"em.{tag}.published", f"{EM_PUBLISHED[key]:.2f}")
        put(f"em.{tag}.lnGap", f"{math.log(EM_PUBLISHED[key] / ours):.3f}")
    small = [s for s in ["uncoupled"] + sig if s == "uncoupled" or float(s) <= 2]
    put("em.agreeMax", sci(max(abs(math.log(EM_PUBLISHED[s] / (oracle[s]["rate"] * 1e11))) for s in small), 1))
    put("em.departMin", f"{min(abs(math.log(EM_PUBLISHED[s] / (oracle[s]['rate'] * 1e11))) for s in sig if float(s) >= 4):.3f}")
    put("em.departMax", f"{max(abs(math.log(EM_PUBLISHED[s] / (oracle[s]['rate'] * 1e11))) for s in sig if float(s) >= 4):.3f}")
    # The published large-sigma rate implies a shift above the exact limit.
    pub_shift = math.log(EM_PUBLISHED["256"] / EM_PUBLISHED["uncoupled"])
    put("em.pubShift", f"{pub_shift:.3f}")
    put("em.pubExcess", f"{pub_shift - limit:.3f}")
    rows = []
    for s in ["uncoupled"] + sig:
        o = oracle[s]
        pub = EM_PUBLISHED.get(s)
        rows.append([s, f"{o['rate'] * 1e11:.5f}", f"{o['ln']:.6f}", sci(o["bar"], 1),
                     f"{pub:.2f}" if pub else "", f"{math.log(pub / (o['rate'] * 1e11)):+.3f}" if pub else ""])
    write_csv("eckart-morse-oracle", ["sigma_e", "rate_1e-11", "ln_kappa", "bar",
                                      "published_1e-11", "ln_published_over_ours"], rows)


def green_transfer_numbers():
    """Covariance-gauge Green transfer of the next-order Wick sums."""
    path = DATA / "records" / "green-transfer" / "gt-rows.txt"
    if not path.exists():
        return
    lines = path.read_text().splitlines()
    checks = [_kv(l) for l in lines if l.startswith("check ")]
    serial = [_kv(l) for l in lines if l.startswith("serial ")]
    strong = [_kv(l) for l in lines if l.startswith("strong ")]
    gaps = [float(c[k]) for c in checks for k in ("quartic_gap", "tadpole_gap", "sunset_gap")]
    put("gt.denseGap", sci(max(gaps), 1))
    put("gt.checkN", checks[0]["n"])
    put("gt.d", serial[0]["d"])
    put("gt.r", serial[0]["r"])
    put("gt.normMax", f"{max(float(r['norm_sq']) for r in serial):.6f}")
    first, last = serial[0], serial[-1]
    put("gt.nMin", f"{int(first['n']):,}".replace(",", "{,}"))
    put("gt.nMax", f"{int(last['n']):,}".replace(",", "{,}"))
    put("gt.wallMax", f"{float(last['factor_s']) + float(last['contract_s']):.2f}")
    gib = float(last["dense_gib"])
    put("gt.denseSize", f"{gib / 1024:.0f}~TiB" if gib >= 1024 else f"{gib:.0f}~GiB")
    # Cost per node across the serial sweep.
    per = [(float(r["factor_s"]) + float(r["contract_s"])) / int(r["n"]) for r in serial]
    put("gt.perNodeSpread", f"{max(per) / min(per):.2f}")
    put("gt.perNodeUs", f"{per[-1] * 1e6:.1f}")
    t1 = float(strong[0]["wall_s"])
    put("gt.strongN", f"{int(strong[0]['n']):,}".replace(",", "{,}"))
    # The fastest row: past the physical cores, hyperthreads add no speed.
    best = min(strong, key=lambda row: float(row["wall_s"]))
    put("gt.threadsMax", best["threads"])
    put("gt.speedupMax", f"{t1 / float(best['wall_s']):.1f}")
    put("gt.efficiencyMax", f"{100 * t1 / float(best['wall_s']) / int(best['threads']):.0f}")
    put("gt.threadsTop", strong[-1]["threads"])
    put("gt.chunkGap", sci(max(max(float(r["sunset_gap"]), float(r["gamma_gap"])) for r in strong), 1))
    write_csv("green-transfer-serial", ["n", "factor_s", "contract_s", "gamma", "norm_sq", "dense_gib"],
              [[r["n"], r["factor_s"], r["contract_s"], r["gamma"], r["norm_sq"], r["dense_gib"]] for r in serial])
    weak = [_kv(l) for l in lines if l.startswith("weak ")]
    if weak:
        w1 = float(weak[0]["wall_s"])
        top = weak[-1]
        put("gt.weakPer", f"{int(top['per']):,}".replace(",", "{,}"))
        put("gt.weakNMax", f"{int(top['n']):,}".replace(",", "{,}"))
        put("gt.weakThreads", top["threads"])
        put("gt.weakEfficiency", f"{100 * w1 / float(top['wall_s']):.0f}")
        # A two-socket node: the largest row on one socket.
        cpus = int(next(l for l in lines if l.startswith("# host=")).split("cpus=")[1])
        socket = max((r for r in weak if int(r["threads"]) <= cpus // 2), key=lambda r: int(r["threads"]))
        put("gt.weakSocketThreads", socket["threads"])
        put("gt.weakSocketN", f"{int(socket['n']):,}".replace(",", "{,}"))
        put("gt.weakSocketEfficiency", f"{100 * w1 / float(socket['wall_s']):.0f}")
        write_csv("green-transfer-weak", ["threads", "n", "wall_s", "efficiency"],
                  [[r["threads"], r["n"], r["wall_s"], f"{w1 / float(r['wall_s']):.4f}"] for r in weak])
    write_csv("green-transfer-strong", ["threads", "wall_s", "speedup", "sunset_gap", "gamma_gap"],
              [[r["threads"], r["wall_s"], f"{t1 / float(r['wall_s']):.4f}", r["sunset_gap"], r["gamma_gap"]] for r in strong])


def disciplinary_transfers_numbers():
    """Feshbach-Schur Hill elimination, Wiener-chaos tree, and soft-mode crossover."""
    path = DATA / "records" / "disciplinary-transfers.json"
    if not path.exists():
        return
    rec = load("records/disciplinary-transfers.json")

    # 1. Feshbach-Schur certified elimination on a 2D coupled periodic Hill operator.
    fs = rec["feshbach_schur"]
    by_p = {r["terms"]: r for r in fs["rows"]}
    put("fs.d", str(fs["d"]))
    put("fs.jLow", str(fs["j_low"]))
    put("fs.jHigh", str(fs["j_high"]))
    put("fs.nLow", str(fs["n_low"]))
    put("fs.nHigh", str(fs["n_high"]))
    put("fs.beta", f"{fs['beta']:.0f}")
    put("fs.eta", f"{fs['eta']:.4f}")
    put("fs.shift", sci(fs["schur_coupling_log_det_shift"], 2))
    put("fs.neg", str(by_p[8]["certified_negative"]))
    for p in (1, 2, 4, 8):
        r = by_p[p]
        put(f"fs.p{p}.schurBound", sci(r["schur_error_bound"], 2))
        put(f"fs.p{p}.schurActual", sci(r["schur_frobenius_error"], 2))
        put(f"fs.p{p}.invBound", sci(r["inverse_error_bound"], 2))
    fs_rows = []
    for r in fs["rows"]:
        fs_rows.append(
            " & ".join([
                str(r["terms"]),
                sci(r["resolvent_error_bound"], 2),
                sci(r["schur_error_bound"], 2),
                sci(r["schur_frobenius_error"], 2),
                sci(r["inverse_error_bound"], 2),
                sci(r["log_det_schur_error_bound"], 2),
                str(r["certified_negative"]),
            ]) + r" \\"
        )
    write_table("si-feshbach", fs_rows)

    # 2. Wiener-chaos cumulant Gaussian elimination tree on periodic NLO rings.
    wc_rows_data = rec["wiener_chaos_elimination"]["rows"]
    by_m = {r["sites"]: r for r in wc_rows_data}
    put("wc.d", str(wc_rows_data[0]["site_dim"]))
    put("wc.localVars", str(wc_rows_data[0]["tree_local_vars"]))
    put("wc.mMin", str(wc_rows_data[0]["sites"]))
    put("wc.mMax", str(wc_rows_data[-1]["sites"]))
    put("wc.nMax", str(wc_rows_data[-1]["total_vars"]))
    put("wc.mMax.denseEntries", f"{wc_rows_data[-1]['dense_quartic_entries']:,}".replace(",", "{,}"))
    put("wc.m4.denseDiff", "0.0" if by_m[4]["tree_vs_dense_abs_diff"] == 0.0 else sci(by_m[4]["tree_vs_dense_abs_diff"], 1))
    put("wc.m32.treeSeqDiff", sci(by_m[32]["tree_vs_seq_abs_diff"], 1))
    put("wc.m32.logDetDiff", sci(by_m[32]["log_abs_det_diff"], 1))
    naive_pcts = [100.0 * r["partial_avg_rel_error"] for r in wc_rows_data]
    put("wc.naiveMinPct", f"{min(naive_pcts):.1f}")
    put("wc.naiveMaxPct", f"{max(naive_pcts):.0f}")
    wc_tex = []
    for r in wc_rows_data:
        dense_diff = (
            "0.0" if r["tree_vs_dense_abs_diff"] == 0.0
            else (sci(r["tree_vs_dense_abs_diff"], 1) if r["tree_vs_dense_abs_diff"] is not None else "--")
        )
        seq_diff = "0.0" if r["tree_vs_seq_abs_diff"] == 0.0 else sci(r["tree_vs_seq_abs_diff"], 1)
        wc_tex.append(
            " & ".join([
                str(r["sites"]),
                str(r["total_vars"]),
                str(r["tree_local_vars"]),
                f"{r['dense_quartic_entries']:,}".replace(",", "{,}"),
                f"{r['tree_nlo']:.6f}",
                seq_diff,
                dense_diff,
                f"{100.0 * r['partial_avg_rel_error']:.1f}\\%",
            ]) + r" \\"
        )
    write_table("si-wiener-tree", wc_tex)

    # 3. Soft-mode Lyapunov-Schmidt reduction, erfcx crossover, and relaxed reduced action.
    sm = rec["soft_mode_crossover"]
    put("sm.lsIdentityDiff", "0.0" if sm["ls_log_jet_identity_abs_diff"] == 0.0 else sci(sm["ls_log_jet_identity_abs_diff"], 1))
    barriers = {b["name"]: b for b in sm["barriers"]}
    sym = barriers["symmetric_eckart"]
    asym = barriers["asymmetric_eckart_0p5"]
    sym_by_rho = {round(r["beta_over_beta_c"], 2): r for r in sym["rows"]}
    asym_by_rho = {round(r["beta_over_beta_c"], 2): r for r in asym["rows"]}
    put("sm.sym.tcErrPct", f"{sym_by_rho[1.0]['rel_err_ls_pct']:.2f}")
    put("sm.sym.maxErfcxPct", f"{sym['max_rel_err_ls_pct']:.2f}")
    put("sm.sym.b14RelaxLoPct", f"{sym_by_rho[1.4]['rel_err_relaxed_lo_pct']:.2f}")
    put("sm.sym.maxRelaxLoPct", f"{sym['max_rel_err_relaxed_lo_pct']:.2f}")
    put("sm.sym.maxRelaxNloPct", f"{sym['max_rel_err_relaxed_nlo_pct']:.2f}")
    put("sm.asym.tcBarePct", f"{asym_by_rho[1.0]['rel_err_bare_pct']:.1f}")
    put("sm.asym.maxBarePct", f"{asym['max_rel_err_bare_pct']:.1f}")
    put("sm.asym.tcLsPct", f"{asym_by_rho[1.0]['rel_err_ls_pct']:.2f}")
    put("sm.asym.maxLsPct", f"{asym['max_rel_err_ls_pct']:.1f}")
    put("sm.asym.tcRelaxLoPct", f"{asym_by_rho[1.0]['rel_err_relaxed_lo_pct']:.2f}")
    put("sm.asym.tcRelaxNloPct", f"{asym_by_rho[1.0]['rel_err_relaxed_nlo_pct']:.2f}")
    put("sm.asym.b11RelaxNloPct", f"{asym_by_rho[1.1]['rel_err_relaxed_nlo_pct']:.2f}")
    put("sm.asym.b12RelaxLoPct", f"{asym_by_rho[1.2]['rel_err_relaxed_lo_pct']:.2f}")
    put("sm.asym.maxRelaxLoPct", f"{asym['max_rel_err_relaxed_lo_pct']:.2f}")
    cs = sm["coupled_saddle"]
    put("sm.coupled.perpShift", sci(cs["perpendicular_shift"], 2, sign=True))
    put("sm.coupled.perpPct", f"{100.0 * abs(cs['perpendicular_shift']) / cs['q_eff_uncoupled']:.1f}")
    sm_tex = []
    for label, b in ((r"Sym.\ Eckart", sym), (r"Asym.\ Eckart ($A=0.5$)", asym)):
        for r in b["rows"]:
            sm_tex.append(
                " & ".join([
                    label,
                    f"{r['beta_over_beta_c']:.1f}",
                    f"{r['kappa_exact']:.4f}",
                    f"{r['rel_err_bare_pct']:.2f}\\%",
                    f"{r['rel_err_ls_pct']:.2f}\\%",
                    f"{r['rel_err_relaxed_lo_pct']:.2f}\\%",
                    f"{r['rel_err_relaxed_nlo_pct']:.2f}\\%",
                ]) + r" \\"
            )
    write_table("si-soft-mode", sm_tex)

    # 4. Unified compositional log-jet calculus: telescoping compression, signed factor + DWR,
    #    two-solve temporal inversion, and moment-Abel tomography.
    if "telescoping_compression" in rec:
        tc = rec["telescoping_compression"]
        put("tc.actualErr", sci(tc["actual_gamma_error"], 2))
        put("tc.bound", sci(tc["telescoping_bound"], 2))
        put("tc.qActual", sci(tc["stage1_actual_q_l2"], 2))
        put("tc.nelsonBound", sci(tc["stage1_nelson_q_bound"], 2))

        sd = rec["signed_factor_and_dwr"]
        sf = sd["signed_factor"]
        rd = sd["radii_and_dwr"]
        put("sd.deltaNorm", sci(sf["delta_norm"], 2))
        put("sd.fBound", sci(sf["f_norm_bound"], 2))
        put("sd.factorBound", sci(sf["factor_error_bound"], 2))
        put("sd.rhoMin", sci(rd["rho_min"], 2))
        put("sd.rhoMax", f"{rd['rho_max']:.2f}")
        put("sd.contraction", sci(rd["contraction"], 2))
        put("sd.rawS", sci(rd["raw_action_error"], 2))
        put("sd.dwrS", sci(rd["dwr_action_error"], 2))
        put("sd.boundS", sci(rd["dwr_action_bound"], 2))
        put("sd.gainS", f"{rd['raw_action_error'] / rd['dwr_action_error']:.0f}")
        put("sd.rawA", sci(rd["raw_logamp_error"], 2))
        put("sd.dwrA", sci(rd["dwr_logamp_error"], 2))
        put("sd.boundA", sci(rd["dwr_logamp_bound"], 2))
        put("sd.gainA", f"{rd['raw_logamp_error'] / rd['dwr_logamp_error']:.0f}")

        ti = rec["temporal_inversion_nlo"]
        put("ti.f2", f"{ti['f2']:.3f}")
        put("ti.absDiff", sci(ti["abs_diff"], 2))
        put("ti.gammaCanon", f"{ti['gamma_canonical']:.4f}")
        put("ti.gammaTime", f"{ti['gamma_time']:.4f}")

        mt2 = rec["moment_abel_tomography"]
        put("mt2.orbits", str(mt2["orbits"]))
        put("mt2.asym", f"{mt2['asymmetry']:.3f}")
        put("mt2.curvRes", sci(mt2["curvature_residual"], 2))
        put("mt2.potErr", sci(mt2["max_potential_error"], 2))

        uni_rows = [
            " & ".join([
                "Telescoping compression (2-stage)",
                r"$|\Gamma_{\mathrm{exact}}-\Gamma_{\mathrm{comp}}|$",
                sci(tc["actual_gamma_error"], 2),
                sci(tc["telescoping_bound"], 2),
                "depth-free sum of local chaos bounds",
            ]) + r" \\",
            " & ".join([
                "Nelson hypercontractivity ($3^3=27$)",
                r"$\|Q'-\widetilde Q'\|_2$",
                sci(tc["stage1_actual_q_l2"], 2),
                sci(tc["stage1_nelson_q_bound"], 2),
                "intermediate $L^2$ retained quartic certificate",
            ]) + r" \\",
            " & ".join([
                "Signed-factor coupling ($10^{-6}$ gap)",
                r"$\|T[(I+F)^{-1/2}-I]\|_2$",
                r"$\le$" + sci(sf["factor_error_bound"], 2),
                sci(sf["factor_error_bound"], 2),
                r"indefinite Schur ($\|F\|_2\le$" + sci(sf["f_norm_bound"], 2) + ")",
            ]) + r" \\",
            " & ".join([
                "Radii polynomial + DWR action",
                r"$|S_*-S_{\mathrm{corr}}|$",
                sci(rd["dwr_action_error"], 2),
                sci(rd["dwr_action_bound"], 2),
                f"{rd['raw_action_error'] / rd['dwr_action_error']:.0f}" + r"$\times$ below raw $|S_*-S|$",
            ]) + r" \\",
            " & ".join([
                "Radii polynomial + DWR log-prefactor",
                r"$|A_*-A_{\mathrm{corr}}|$",
                sci(rd["dwr_logamp_error"], 2),
                sci(rd["dwr_logamp_bound"], 2),
                f"{rd['raw_logamp_error'] / rd['dwr_logamp_error']:.0f}" + r"$\times$ below raw $|A_*-A|$",
            ]) + r" \\",
            " & ".join([
                "Two-solve temporal elimination",
                r"$|\Gamma_{\mathrm{2\text{-}solve}}-\Gamma_{\mathrm{joint}}|$",
                sci(ti["abs_diff"], 2),
                "exact identity",
                r"$F''=" + f"{ti['f2']:.3f}" + r"$, zero $\tau$ finite differences",
            ]) + r" \\",
            " & ".join([
                "Moment-Abel tomography ($A$-free)",
                r"$\max|V_{\mathrm{rec}}-V|$",
                sci(mt2["max_potential_error"], 2),
                sci(mt2["curvature_residual"], 2) + " (curv.)",
                f"{mt2['orbits']} orbits, asymmetry {mt2['asymmetry']:.3f}",
            ]) + r" \\",
        ]
        write_table("si-unified-calculus", uni_rows)

    # 5. Wave-3 extensions: OH-TST geometric relaxation, Kubo-Mori composition,
    #    4th-order Gauss-Lobatto compression, variational Schur + Hutch++,
    #    positive rational Ohmic + continuum dissipative Hill, forbidden-core
    #    enclosures, and two-pass scalar-terminal contraction.
    if "ohtst_response" in rec:
        oh2 = rec["ohtst_response"]["beta2"]
        oh10 = rec["ohtst_response"]["beta10"]
        put("oh.b2.redPct", f"{oh2['flux_reduction_pct']:.2f}")
        put("oh.b2.relaxPct", f"{oh2['relaxation_fraction_pct']:.2f}")
        put("oh.b2.frozen", f"{oh2['frozen_curvature']:.6f}")
        put("oh.b2.opt", f"{oh2['optimized_curvature']:.10f}")
        put("oh.b2.fd", f"{oh2['fd_reoptimized_curvature']:.10f}")
        put("oh.b2.diff", sci(oh2["abs_diff"], 2))
        put("oh.b10.opt", f"{oh10['optimized_curvature']:.10f}")
        put("oh.b10.diff", sci(oh10["abs_diff"], 2))

        km = rec["kubo_mori_composition"]
        pl = km["pauli"]
        gl = km["gauss_lobatto_compression"]
        put("km.naive", f"{pl['naive_product_factor']:.6f}")
        put("km.joint", f"{pl['joint_factor']:.6f}")
        put("km.errPct", f"{pl['naive_relative_error_pct']:.2f}")
        put("km.inter", f"{pl['exact_log_interaction']:.8f}")
        put("km.interDiff", sci(pl["interaction_abs_diff"], 2))
        put("km.attrA", f"{pl['path_attribution'][0]:.6f}")
        put("km.attrB", f"{pl['path_attribution'][1]:.6f}")
        put("km.gl16Pct", f"{gl[0]['worst_rel_width_pct']:.2f}")
        put("km.gl256Pct", f"{gl[-1]['worst_rel_width_pct']:.5f}")

        hp = rec["hpc_dissipative_enclosures"]
        vs = hp["variational_schur"]
        dh = hp["dissipative_hill"]
        ts = hp["transmission_and_scalar_terminal"]
        put("hp.schurRank", str(vs["subspace_rank"]))
        put("hp.schurW8", sci(vs["rel_width_e0p8"], 2))
        put("hp.schurW95", sci(vs["rel_width_e0p95"], 2))
        put("hp.hutchRes", sci(vs["hutchpp_split_residual"], 1))
        put("hp.ohmicPoles8", str(dh["ohmic_poles_1e8"]))
        put("hp.ohmicPoles12", str(dh["ohmic_poles_1e12"]))
        put("hp.ohmicMaxRel", sci(dh["ohmic_max_rel_1e12"], 2))
        put("hp.ohmicBound", sci(dh["ohmic_bound_1e12"], 2))
        put("hp.dissDiff", sci(dh["det_m48_vs_m96_diff"], 2))
        put("hp.dissRad", sci(dh["det_m96_tail_radius"], 2))
        put("hp.forbRel", sci(ts["forbidden_rel_width"], 2))
        put("hp.scalarDiff", sci(ts["scalar_terminal_32site_abs_diff"], 2))

        comp_rows = [
            " & ".join([
                r"OH-TST geometric relaxation ($\beta=2$)",
                r"$L_{\mathrm{opt}}''(\beta)$ vs FD",
                sci(oh2["abs_diff"], 2),
                f"{oh2['relaxation_fraction_pct']:.2f}\\% shift",
                f"flux $-{oh2['flux_reduction_pct']:.2f}\\%$, $L_{{\\mathrm{{opt}}}}''={oh2['optimized_curvature']:.7f}$",
            ]) + r" \\",
            " & ".join([
                r"OH-TST geometric relaxation ($\beta=10$)",
                r"$L_{\mathrm{opt}}''(\beta)$ vs FD",
                sci(oh10["abs_diff"], 2),
                r"exact $-c^{\mathsf T}H^{-1}c$",
                f"$L_{{\\mathrm{{opt}}}}''={oh10['optimized_curvature']:.9f}$",
            ]) + r" \\",
            " & ".join([
                "Kubo--Mori composition (2-ch. Pauli)",
                r"$|\Delta_{\mathrm{int}}-\iint L_{12}|$",
                sci(pl["interaction_abs_diff"], 2),
                rf"naive err.\ $+{pl['naive_relative_error_pct']:.2f}\%$",
                rf"joint ${pl['joint_factor']:.6f}$ vs prod.\ ${pl['naive_product_factor']:.6f}$",
            ]) + r" \\",
            " & ".join([
                r"4th-order Gauss--Lobatto ($\beta\in[0.5,8]$)",
                r"worst $(U-L)/Z$",
                f"{gl[-1]['worst_rel_width_pct']:.5f}\\% (256)",
                f"{gl[0]['worst_rel_width_pct']:.2f}\\% (16)",
                "reusable across all $\\beta$, zero re-evals",
            ]) + r" \\",
            " & ".join([
                r"Variational closed-sector Schur ($r=" + str(vs["subspace_rank"]) + r"$)",
                r"Loewner trace width",
                sci(vs["rel_width_e0p8"], 2) + r" ($E=0.8$)",
                sci(vs["rel_width_e0p95"], 2) + r" ($E=0.95$)",
                r"Hutch++ cross-term residual $" + sci(vs["hutchpp_split_residual"], 1) + r"$",
            ]) + r" \\",
            " & ".join([
                r"Positive rational Ohmic ($s\in[1,10^6]$)",
                r"$\max|\hat r/\sqrt{s}-1|$",
                sci(dh["ohmic_max_rel_1e12"], 2),
                sci(dh["ohmic_bound_1e12"], 2) + " (bound)",
                f"{dh['ohmic_poles_1e8']} poles ($10^{{-8}}$), {dh['ohmic_poles_1e12']} poles ($10^{{-12}}$)",
            ]) + r" \\",
            " & ".join([
                "Continuum dissipative Hill (no beads)",
                r"$|\ln|\det|_{48}-\ln|\det|_{96}|$",
                sci(dh["det_m48_vs_m96_diff"], 2),
                sci(dh["det_m96_tail_radius"], 2) + " (tail)",
                r"closed-form digamma $\operatorname{tr}C$ + cubic tail",
            ]) + r" \\",
            " & ".join([
                "Forbidden-core Volterra enclosure",
                r"$(T_{\mathrm{hi}}-T_{\mathrm{lo}})/\sqrt{T_{\mathrm{lo}}T_{\mathrm{hi}}}$",
                sci(ts["forbidden_rel_width"], 2),
                r"$O(n^{-2})$ monotone",
                "Gaussian barrier ($E=0.2$, $\\hbar=0.2$, 2048 cells)",
            ]) + r" \\",
            " & ".join([
                "Two-pass scalar-terminal NLO (32-site ring)",
                r"$|\Gamma_{\mathrm{2\text{-}pass}}-\Gamma_{\mathrm{tree}}|$",
                sci(ts["scalar_terminal_32site_abs_diff"], 2),
                "zero quartic msgs",
                "odd-$P$ upward pass + Takahashi covariance pass",
            ]) + r" \\",
        ]
        if "isotope_channel_goal" in rec:
            icg = rec["isotope_channel_goal"]
            iso = icg["isotope_transport"]
            ch = icg["channel_operator"]
            ga = icg["goal_acquisition"]
            put("icg.iso.z3", f"{iso['z_ratio_3d']:.6f}")
            put("icg.iso.rayGain", f"{iso['ray_gain_3d']:.1f}")
            put("icg.iso.rbGain", f"{iso['rb_gain_3d']:.1f}")
            put("icg.iso.dimHd", str(iso["dim_hd"]))
            put("icg.iso.cvDirHd", f"{iso['cv2_direct_hd']:.2f}")
            put("icg.iso.cvRayHd", f"{iso['cv2_ray_hd']:.4f}")
            put("icg.iso.cvWhHd", f"{iso['cv2_whitened_hd']:.4f}")
            put("icg.iso.whGainHd", f"{iso['whitened_vs_direct_gain_hd']:.0f}")

            put("icg.ch.relDiff", sci(ch["schur_vs_full_rel_diff"], 2))
            put("icg.ch.tailErr", sci(ch["actual_tail_error"], 2))
            put("icg.ch.tailBound", sci(ch["certified_tail_bound"], 2))
            put("icg.ch.maxSv", f"{ch['max_singular_value']:.4f}")
            put("icg.ch.rank", str(ch["retained_rank"]))
            put("icg.ch.cdim", str(ch["center_dim"]))

            put("icg.ga.remActual", sci(ga["signed_rem_actual"], 2))
            put("icg.ga.remBound", sci(ga["signed_rem_bound"], 2))
            put("icg.ga.remR", f"{ga['signed_rem_r']:.3f}")
            put("icg.ga.initVar", f"{ga['initial_goal_var']:.3f}")
            put("icg.ga.bestVar", sci(ga["goal_var_after_best"], 2))
            put("icg.ga.margVar", f"{ga['goal_var_after_marginal']:.3f}")
            put("icg.ga.idDeltaL", f"{ga['identifiability_delta_l']:.4f}")
            put("icg.ga.idDiff", sci(ga["identifiability_abs_diff"], 2))

            comp_rows.extend([
                " & ".join([
                    "Isotope ray + Rao--Blackwell (3D / 16D)",
                    r"$\mathrm{CV}^2$ reduction",
                    rf"{iso['ray_gain_3d']:.1f}$\times$ / {iso['whitened_vs_direct_gain_hd']:.0f}$\times$",
                    rf"RB {iso['rb_gain_3d']:.1f}$\times$ (3D)",
                    rf"$Z_B/Z_A={iso['z_ratio_3d']:.6f}$; 16D whitened $\mathrm{{CV}}^2={iso['cv2_whitened_hd']:.4f}$",
                ]) + r" \\",
                " & ".join([
                    r"Optical Schur CAP channel ($" + str(ch["center_dim"]) + r"\to " + str(ch["retained_rank"]) + r"$)",
                    r"$|P_{\mathrm{Schur}}-P_{\mathrm{full}}|/P$",
                    sci(ch["schur_vs_full_rel_diff"], 2),
                    r"tail $\le$" + sci(ch["certified_tail_bound"], 2),
                    rf"actual tail {sci(ch['actual_tail_error'], 2)}, $\sigma_{{\max}}={ch['max_singular_value']:.4f}\le 1$",
                ]) + r" \\",
                " & ".join([
                    "On-shell GP goal + signed remainder",
                    r"$|\ln|\det(I+M)|-\operatorname{tr}M|$",
                    sci(ga["signed_rem_actual"], 2),
                    sci(ga["signed_rem_bound"], 2) + rf" ($r={ga['signed_rem_r']:.3f}$)",
                    rf"goal var {ga['initial_goal_var']:.3f}$\to${sci(ga['goal_var_after_best'], 2)}; lemma diff {sci(ga['identifiability_abs_diff'], 2)}",
                ]) + r" \\",
            ])
        write_table("si-composition-hpc-parity", comp_rows)


# --- symmetry-protected doublet of H + CH4 ---------------------------------------

def cbe_doublet_numbers():
    """The soft E doublet of the 150 K H + CH4 ring: symmetry, disk and replays.

    Records under data/records/cbe-doublet/, byte-identical to the four
    evidence archives named in its README.
    """
    base = "records/cbe-doublet/"
    if not (DATA / base / "symmetry.json").exists():
        return

    def pct(x, digits):
        return f"{100.0 * x:.{digits}f}"

    def signed(x, digits):
        text = f"{x:+.{digits}f}"
        return num(text.lstrip("+-") if float(text) == 0 else text)

    # 1. Stabilizer and representation content.
    sym = load(base + "symmetry.json")
    eig = sym["eigenvalues"]
    put("dbl.cycleErr", sci(sym["cycle_error"], 3))
    put("dbl.mirrorErr", sci(sym["mirror_error"], 3))
    put("dbl.commRot", sci(sym["comm"], 3))
    put("dbl.commMir", sci(sym["comm_mirror"], 3))
    put("dbl.lamNeg", sci(eig[0], 4))
    put("dbl.lamEa", sci(eig[1], 11))
    put("dbl.lamEb", sci(eig[2], 11))
    put("dbl.lamSplit", sci((eig[2] - eig[1]) / eig[1], 2))
    rot = sym["mode_symmetry"]
    mir = sym["mode_reflection"]
    put("dbl.chiRotA", signed(rot[0][0], 3))
    put("dbl.chiMirA", signed(mir[0][0], 3))
    put("dbl.chiRotE", signed(rot[1][1] + rot[2][2], 3))
    put("dbl.chiMirE", signed(mir[1][1] + mir[2][2], 3))
    put("dbl.mixAE", sci(max(abs(rot[0][1]), abs(rot[0][2]),
                             abs(mir[0][1]), abs(mir[0][2])), 1))

    # 2. Cubic and hard-relaxed quartic of the reduced action.
    jet = load(base + "soft-doublet.json")
    lam, gam, kap = jet["lambda_soft"], abs(jet["cubic"]), jet["quartic"]
    fine = jet["jet"][-1]
    bare = sum(v["D4_bare"] for v in fine) / len(fine)
    relax = sum(v["D4_relax"] for v in fine) / len(fine)
    put("dbl.lambda", sci(lam, 6))
    put("dbl.rth", num(sig(jet["r_thermal"], 6)))
    put("dbl.gamma", sci(gam, 6))
    put("dbl.kappa", sci(kap, 6))
    put("dbl.gammaScaled", sci(abs(jet["scaled_cubic"]), 5))
    put("dbl.kappaScaled", num(sig(jet["scaled_quartic"], 6)))
    put("dbl.dFourBare", sci(bare, 6))
    put("dbl.dFourRelax", sci(relax, 6))
    put("dbl.cancelPct", pct(1.0 - 24.0 * kap / bare, 2))
    put("dbl.hardMinPos", sci(jet["hard_min_pos"], 4))
    put("dbl.statErr", sci(jet["projected_stationarity"], 2))
    put("dbl.jetAngles", str(len(fine)))
    put("dbl.jetSteps", str(len(jet["jet"])))
    put("dbl.critRatio", sci(9.0 * gam * gam / (16.0 * kap * lam), 2))
    put("dbl.quarticRatio", num(sig(jet["outer"]["quartic_to_harmonic"], 7)))
    put("dbl.quarticTail", sci(jet["outer"]["analytic_tail"], 2))

    # 3. Hard-stationary continuation over the thermal disk.
    chart = load(base + "continue-fine.json")
    nodes = [v for ray in chart for v in ray]
    assert all(v["compatible"] and v["hard_neg"] == 1 for v in nodes)
    disk = load(base + "disk-integrals.json")
    fine_key = f"{len(chart[0])}x{len(chart)}"
    rows = []
    for key in sorted(disk, key=lambda k: int(k.split("x")[0])):
        d = disk[key]
        nr, na = key.split("x")
        rows.append(" & ".join([
            rf"\({nr}\times{na}\)", f"{d['action']:.7f}", f"{d['hard']:.7f}",
            f"{d['hard_and_gauge']:.7f}"]) + r" \\")
    write_table("si-doublet-disk", rows)
    full = disk[fine_key]
    put("dbl.diskNodes", str(len(nodes)))
    put("dbl.diskRadial", str(len(chart[0])))
    put("dbl.diskAngular", str(len(chart)))
    put("dbl.diskRadius", f"{chart[0][-1]['s']:.0f}")
    put("dbl.diskAction", f"{full['action']:.7f}")
    put("dbl.diskHard", f"{full['hard']:.7f}")
    put("dbl.diskFull", f"{full['hard_and_gauge']:.7f}")
    put("dbl.diskCorrPct", pct(1.0 - full["hard_and_gauge"], 1))
    put("dbl.diskChange", sci(abs(full["hard_and_gauge"] - disk["17x3"]["hard_and_gauge"]), 3))
    put("dbl.diskResidual", sci(max(v["hard_error"] for v in nodes), 3))
    put("dbl.outerLo", f"{full['action_at_outer'][0]:.2f}")
    put("dbl.outerHi", f"{full['action_at_outer'][1]:.2f}")

    # 4. Gaussian moments of the quartic carrier under an uncertain curvature.
    mom = {r["calls"]: r for r in load(base + "doublet-moments.json")}
    post = {r["calls"]: r for r in load(base + "signed-posterior.json")}
    put("dbl.sigmaCrit", sci(2.0 * math.sqrt(kap), 3))
    rows = []
    for calls in sorted(mom):
        m = mom[calls]
        sigma = m["per_cut_sig"] * lam
        free = m["unconditioned"]
        rows.append(" & ".join([
            str(calls), sci(sigma, 3), sci(m["branch_bad"], 2) if m["branch_bad"] else "0",
            "yes" if m["threshold_second"] else "no",
            f"{m['conditioned_mean']:.4f}", f"{m['conditioned_sd']:.4f}",
            f"{free[0]['value']:.4f}" if free[0] else "--",
            f"{m['unconditioned_sd']:.4f}" if m["unconditioned_sd"] is not None else "--",
        ]) + r" \\")
        if calls in (25, 57, 73):
            tag = {25: "A", 57: "B", 73: "C"}[calls]
            put(f"dbl.mom{tag}.calls", str(calls))
            put(f"dbl.mom{tag}.sigma", sci(sigma, 3))
            put(f"dbl.mom{tag}.mean", f"{m['conditioned_mean']:.4f}")
            put(f"dbl.mom{tag}.sd", f"{m['conditioned_sd']:.4f}")
    write_table("si-doublet-moments", rows)
    put("dbl.momA.badPct", pct(mom[25]["branch_bad"], 2))
    put("dbl.momB.bad", sci(mom[57]["branch_bad"], 2))
    put("dbl.momQuad", sci(max(m["relative_quadrature"] for m in mom.values()), 2))
    put("dbl.momTail", sci(max(m["conditioned_tail"] for m in mom.values()), 2))
    raw = post[25]["raw_std"]
    put("dbl.rawMixLo", sci(min(raw[1], raw[2]), 3))
    put("dbl.rawMixHi", sci(max(raw[1], raw[2]), 3))

    # 5. Paired-gradient acquisition replays on the frozen orbit.
    guarded = load(base + "gatecurv-guarded.json")
    ablate = load(base + "gatecurv-ablations.json")
    arms = [
        ("on-orbit gradient variance", guarded["force"]),
        ("saddle-axis pairs, variance ranked", guarded["axis"]),
        ("local pairs, variance ranked", ablate["ward-soft-variance-fixed"]),
        ("block and linear log score", ablate["ward-soft-linear-fixed"]),
        ("block and moment gate", guarded["ward-soft-fixed"]),
        ("block and moment gate, refit length", guarded["ward-soft"]),
    ]
    budgets = (25, 33, 49, 73)
    rows = []
    for label, arm in arms:
        by = {r["calls"]: r for r in arm}
        cells = [label]
        for b in budgets:
            cells.append(str(by[b]["ward_neg"]) if b in by else "--")
        last = arm[-1]
        cells += [str(last["calls"]), f"{last['ward_overlap']:.3f}",
                  f"{abs(last['ward_log_error']):.3f}"]
        rows.append(" & ".join(cells) + r" \\")
    write_table("si-doublet-acquisition", rows)
    force = {r["calls"]: r for r in guarded["force"]}
    axis = {r["calls"]: r for r in guarded["axis"]}
    gate = {r["calls"]: r for r in guarded["ward-soft-fixed"]}
    refit = {r["calls"]: r for r in guarded["ward-soft"]}
    lin = {r["calls"]: r for r in ablate["ward-soft-linear-fixed"]}
    var = {r["calls"]: r for r in ablate["ward-soft-variance-fixed"]}
    put("dbl.acq.seed", str(gate[9]["calls"]))
    put("dbl.acq.seedNeg", str(gate[9]["nneg"]))
    put("dbl.acq.seedWardNeg", str(gate[9]["ward_neg"]))
    put("dbl.acq.batch", str(gate[17]["calls"] - gate[9]["calls"]))
    put("dbl.acq.forceCalls", str(max(force)))
    put("dbl.acq.forceNeg", str(force[max(force)]["nneg"]))
    put("dbl.acq.forceWardNeg", str(force[max(force)]["ward_neg"]))
    put("dbl.acq.axisWardNegEarly", str(axis[33]["ward_neg"]))
    put("dbl.acq.axisWardNegLate", str(axis[73]["ward_neg"]))
    first = min(c for c, r in gate.items() if r["ward_neg"] == 1)
    put("dbl.acq.gateFirst", str(first))
    put("dbl.acq.gateFirstOverlap", f"{gate[first]['ward_overlap']:.4f}")
    lost = [c for c, r in gate.items() if c > first and r["ward_neg"] != 1]
    put("dbl.acq.gateLost", ", ".join(str(c) for c in lost))
    put("dbl.acq.gateErr", f"{abs(gate[73]['ward_log_error']):.3f}")
    put("dbl.acq.gateErrMid", f"{abs(gate[65]['ward_log_error']):.3f}")
    put("dbl.acq.refitErr", f"{abs(refit[73]['ward_log_error']):.3f}")
    put("dbl.acq.linErr", f"{abs(lin[73]['ward_log_error']):.3f}")
    put("dbl.acq.linErrMid", f"{abs(lin[65]['ward_log_error']):.3f}")
    put("dbl.acq.varNeg", str(var[73]["ward_neg"]))
    put("dbl.acq.varOverlap", f"{var[73]['ward_overlap']:.3f}")
    put("dbl.acq.last", str(max(gate)))
    irrep = load(base + "irrep-gate.json")
    trace = {r["calls"]: r for r in irrep["trace"]}
    spread = {r["calls"]: r for r in irrep["variance"]}
    put("dbl.acq.traceStd", sci(trace[25]["Estd"], 3))
    put("dbl.acq.spreadStd", sci(spread[25]["Estd"], 3))
    put("dbl.acq.traceOverlap", f"{trace[49]['E_overlap']:.5f}")
    put("dbl.acq.traceErr", f"{trace[49]['log_error']:.2f}")

    # 6. Posterior over the disk integral.
    diag = load(base + "disk-diagnostics.json")
    pwl = {r["calls"]: r for r in diag["pwl"]["exact"]}
    poly = {r["calls"]: r for r in diag["poly"]["exact"]}
    soft = {r["calls"]: r for r in diag["poly"]["soft"]}
    put("dbl.post.start", str(min(pwl)))
    put("dbl.post.end", str(max(pwl)))
    put("dbl.post.pwlPoint", signed(pwl[73]['point_error'], 3))
    put("dbl.post.pwlMean", signed(pwl[73]['predictive_mean_error'], 2))
    put("dbl.post.pwlOutsidePct", pct(pwl[73]["posterior_mean_outside_s2"], 1))
    put("dbl.post.pwlSecondPct", pct(pwl[73]["posterior_product_second_moment_touching_shell"], 1))
    lo, hi = pwl[73]["ellipsoid_log_interval_rel_truth"]
    put("dbl.post.pwlLo", signed(lo, 2))
    put("dbl.post.pwlHi", signed(hi, 2))
    put("dbl.post.pwlPointEnd", signed(pwl[81]['point_error'], 3))
    put("dbl.post.pwlMeanEnd", signed(pwl[81]['predictive_mean_error'], 2))
    put("dbl.post.polyPoint", signed(poly[73]['point_error'], 4))
    put("dbl.post.polyMean", signed(poly[73]['predictive_mean_error'], 1))
    put("dbl.post.softPointEnd", signed(soft[81]['point_error'], 4))
    put("dbl.post.softMeanEnd", signed(soft[81]['predictive_mean_error'], 2))
    logloss = load(base + "disk-log.json")
    lfirst = {r["calls"]: r["disks"]["4.0"] for r in logloss["log-first"]}
    lupper = {r["calls"]: r["disks"]["4.0"] for r in logloss["log-upper"]}
    put("dbl.post.logMeanMid", f"{lfirst[65]['log_predictive_error']:.2f}")
    put("dbl.post.pwlMeanMid", f"{pwl[65]['predictive_mean_error']:.2f}")
    put("dbl.post.logPointLo", f"{lfirst[81]['log_point_error']:.2f}")
    put("dbl.post.logPointHi", f"{lupper[81]['log_point_error']:.2f}")
    noise = load(base + "symmetry-noise.json")
    put("dbl.post.forbiddenRank", str(noise["rank"]))
    put("dbl.post.forbiddenRms", sci(noise["trace_normalized_cart_rms"], 3))
    put("dbl.post.forbiddenRel", sci(noise["site_force_forbidden_relative"], 3))

    # 7. Signed hard chart from sparse anchors.
    replay = load(base + "signed-replay.json")
    spline = load(base + "signed-logdet.json")
    rows = []
    for stride in sorted(replay, key=int):
        r, sp = replay[stride], spline[stride]
        rows.append(" & ".join([
            f"{4.0 * int(stride) / 32:g}", str(r["anchor_nodes"]), str(r["trial_nodes"]),
            sci(abs(r["action_rel_error"]), 2), str(r["action_interval_failures"]),
            sci(r["max_gauge_log_error"], 2),
            sci(abs(sp["linear"]["rel_error"]), 2),
            sci(abs(sp["symmetry_clamped"]["rel_error"]), 2),
            sci(sp["symmetry_clamped"]["max_log_amp_error"], 2),
        ]) + r" \\")
    write_table("si-doublet-signed-chart", rows)
    r8, s8 = replay["8"], spline["8"]
    put("dbl.sc.refAction", f"{r8['action_ref']:.9f}")
    put("dbl.sc.trials", str(r8["trial_nodes"]))
    put("dbl.sc.actionErr", sci(abs(r8["action_rel_error"]), 3))
    put("dbl.sc.gaugeErr", sci(r8["max_gauge_log_error"], 3))
    put("dbl.sc.linPct", pct(abs(s8["linear"]["rel_error"]), 3))
    put("dbl.sc.clampPct", pct(abs(s8["symmetry_clamped"]["rel_error"]), 4))
    put("dbl.sc.ampErr", sci(s8["symmetry_clamped"]["max_log_amp_error"], 4))
    put("dbl.sc.clampFine", sci(abs(spline["4"]["symmetry_clamped"]["rel_error"]), 3))
    put("dbl.sc.clampCoarse", sci(abs(spline["16"]["symmetry_clamped"]["rel_error"]), 3))
    put("dbl.sc.misses", str(r8["action_interval_failures"]))
    cost = load(base + "anchor-cost-8.json")
    put("dbl.sc.anchorGrad", str(cost["total"][0]))
    put("dbl.sc.anchorHess", str(cost["total"][1]))

    def anchors(node):
        if isinstance(node, dict):
            yield node
        elif isinstance(node, list):
            for child in node:
                yield from anchors(child)

    solved = list(anchors(cost["nodes"]))
    assert [sum(n["cost"][i] for n in solved) for i in (0, 1)] == cost["total"]
    put("dbl.sc.anchorCount", str(len(solved)))
    put("dbl.sc.fallbacks", str(sum(len(n["fallback"]) for n in solved)))
    gaps = load(base + "signed-gap-blend-8.json")
    assert all(g["alpha"] > 0 and g["beta"] > 0
               and g["bracket"][0] <= g["truth"] <= g["bracket"][1] for g in gaps)
    put("dbl.sc.midpoints", str(len(gaps)))

    # 8. The same quantities from the crate driver, on its own orbit.
    if not (DATA / base / "native-150k.json").exists():
        return
    nat = load(base + "native-150k.json")
    nd, nk = nat["doublet"], nat["disk"]
    nfull = nk["integrals"][fine_key]

    def rel(x, ref):
        return sci(abs(x - ref) / abs(ref), 2)

    put("dbl.nat.version", nat["version"])
    put("dbl.nat.lamRel", rel(nd["lambda_soft"], lam))
    put("dbl.nat.gammaRel", rel(abs(nd["cubic"]), gam))
    put("dbl.nat.kappaRel", rel(nd["quartic"], kap))
    put("dbl.nat.quarticRatio", num(sig(nd["quartic_to_harmonic"], 7)))
    put("dbl.nat.diskAction", f"{nfull['action']:.7f}")
    put("dbl.nat.diskHard", f"{nfull['hard']:.7f}")
    put("dbl.nat.diskFull", f"{nfull['hard_and_gauge']:.7f}")
    put("dbl.nat.actionRel", rel(nfull["action"], full["action"]))
    put("dbl.nat.hardRel", rel(nfull["hard"], full["hard"]))
    put("dbl.nat.fullRel", rel(nfull["hard_and_gauge"], full["hard_and_gauge"]))
    put("dbl.nat.residual", sci(nk["max_hard_residual"], 3))
    put("dbl.nat.cycleErr", sci(nat["symmetry"]["cycle_error"], 3))
    put("dbl.nat.gradients", str(nat["calls"]["gradients"]))
    assert nk["compatible"] and nk["radial"] == len(chart[0]) and nk["angular"] == len(chart)
    assert nat["beads"] == 64 and nd["refused"] is None

def main():
    borane_numbers()
    tol, half = tolerance_and_reference()
    rec = h2h_numbers(tol, half)
    worked_numbers()
    curve_numbers(rec)
    malo_numbers(tol)
    gp_numbers()
    literature_numbers()
    ice_numbers()
    settings_numbers()
    si_numbers()
    rust_matched_numbers()
    hill_interpolation_numbers()
    matched_error_numbers()
    call_switches_numbers()
    call_carry_numbers()
    goswami_headtohead_numbers()
    family_inversion_numbers()
    fluctuation_factor_numbers()
    nlo_evidence_numbers()
    cbe_matched_numbers()
    eckart_morse_numbers()
    green_transfer_numbers()
    disciplinary_transfers_numbers()
    cbe_doublet_numbers()
    lines = ["% Generated by scripts/make_numbers.py from data/. Do not edit."]
    for key in sorted(V):
        lines.append(rf"\defV{{{key}}}{{{V[key]}}}")
    (ROOT / "results" / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote numbers.tex with {len(V)} numbers")


if __name__ == "__main__":
    main()
