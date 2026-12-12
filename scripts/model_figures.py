"""Separate rate models, finite sums and the fixed-path response."""
from pathlib import Path
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from illustrate import clean, save, COPPER, TEAL, INK, SLATE, PALE
import figstyle


def models():
    with Path("results/csv/cbe-rate-ratios.csv").open() as stream:
        rates = {int(r["T"]): {k:float(v) for k,v in r.items()} for r in csv.DictReader(stream)}
    fig, (a,b) = plt.subplots(1,2,figsize=(figstyle.DOUBLE, 2.64),
                              gridspec_kw={"width_ratios":[1.28,1]})
    fig.subplots_adjust(left=.177, bottom=.185, top=.799, right=.985, wspace=.32)
    for ax in (a,b):
        clean(ax)
    a.set_title("(a)  Same potential, different rate models", color=INK, fontsize=9, pad=13)
    b.set_title("(b)  Uniform partial sums", color=INK, fontsize=9, pad=13)
    cols = ("conventional","flux","matched","energy","n4")
    yy = np.arange(len(cols))[::-1]
    a.set_yticks(yy,["Isolated orbit",r"Orbit times $G$","Matched integral",
                     "Energy window",r"Uniform to $n=4$"])
    a.set_xlim(.935,2.4)
    a.set_ylim(-.53,4.52)
    a.set_xticks([1,1.3,1.6,1.9,2.2])
    a.set_xlabel(r"Rate divided by MCTDH rate")
    a.axvline(1, color=SLATE, ls=(0,(3,2)), lw=.8)
    a.tick_params(axis="y",length=0,pad=5)
    b.set(xlim=(.7,4.3), ylim=(.99,1.16), yticks=[1,1.04,1.08,1.12,1.16],
          xticks=range(1,5), xlabel=r"Largest repeat $n$")
    b.axhline(1, color=SLATE, ls=(0,(3,2)), lw=.8)
    b.text(4.24,1.005,"MCTDH",color=SLATE,ha="right",fontsize=7)
    a.axhspan(-.42,.42,color=PALE, zorder=-1)
    for t,marker,c,dy in ((250,"o",TEAL,.169),(300,"s",COPPER,-.169)):
        row = rates[t]
        xx = [row[key] for key in cols]
        a.plot(xx, yy+dy, marker, mec="white", mew=.5, ms=5.2, color=c, ls="none",
               label=f"{t} K")
        for x,y in zip(xx,yy+dy):
            a.annotate(f"{x:.2f}", (x,y), xytext=(5,0), textcoords="offset points",
                       color=c,va="center",fontsize=7.1)
        b.plot(range(1,5),[row[k] for k in ("first","n2","n3","n4")],
               marker=marker, ls="-" if t==250 else "--", color=c, lw=1.1,
               mec="white",mew=.45,ms=5)
    a.legend(loc="center right", bbox_to_anchor=(1,.43), frameon=False, handletextpad=.1,
             borderpad=.1, fontsize=8)
    b.text(2.93,1.138,"250 K",ha="center",color=TEAL)
    b.text(2.93,1.069,"300 K",ha="center",color=COPPER)
    save(fig,"fig-rate-models")


def parity():
    rows = json.loads(Path("results/checks/half-shift.json").read_text())
    fig,(a,b) = plt.subplots(1,2,figsize=(figstyle.DOUBLE,2.56))
    fig.subplots_adjust(left=.09, right=.98, bottom=.195, top=.831, wspace=.38)
    for ax in (a,b):
        clean(ax)
    a.set_title("(a)  A vanishing first derivative", color=INK, fontsize=9, pad=10)
    b.set_title("(b)  Interpolating the full curvature", color=INK, fontsize=9, pad=10)
    a.set(xlim=(-1.08,1.08),ylim=(-.004,.065),xlabel=r"Off-diagonal scale $t$",
          ylabel=r"Log prefactor change $L(t)$",xticks=[-1,-.5,0,.5,1])
    a.axhline(0,color=SLATE,lw=.8,ls=":")
    a.text(0,.054,"330 K, 64 beads",ha="center",color=INK)
    a.text(0,.040,"signed determinant",ha="center",color=COPPER)
    a.text(0,.032,"quadratic term",ha="center",color=TEAL)
    data = next(r for r in rows if r["temperature"] == 330)
    t = np.linspace(-1,1,201)
    a.plot(t,t**2*data["quadratic"],color=TEAL,lw=1.15)
    p = np.array(data["points"])
    t = np.r_[-p[:0:-1,0], p[:,0]]
    a.plot(t, np.r_[p[:0:-1,1],p[:,1]],"o",ls="none",ms=4.5,mfc="white",mew=1.1,mec=COPPER)
    b.set_yscale("log")
    b.set(ylim=(1e-13,1e-1),xlim=(2.5,9.5),xticks=[3,5,9],
          xlabel="Hessian sites per half period",ylabel="Relative prefactor error")
    b.set_yticks([1e-12,1e-9,1e-6,1e-3])
    b.axhline(1e-7,color=SLATE,ls=":",lw=.8)
    for r, color, marker in zip(rows,[COPPER,TEAL,"#395b9b","#6d4777"],["o","s","^","D"],strict=True):
        pts = r["full_sparse"][:3]
        b.plot([x["samples"] for x in pts],
               [abs(x["relative_prefactor_error"]) for x in pts],color=color,
               lw=.9, marker=marker,mfc="white",mew=1,ms=4,
               label=f"{r['temperature']} K, {r['n']} beads")
    b.legend(loc="upper right",handlelength=1.3,frameon=False,borderpad=.05,
             labelspacing=.24,fontsize=7)
    save(fig,"fig-half-period")


if __name__ == "__main__":
    figstyle.apply()
    models()
    parity()
