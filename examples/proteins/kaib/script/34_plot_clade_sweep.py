"""SI figure of the clade-threshold sweep of 34_msat_clade_sweep.py, from its CSV.

Precision of the top-L contacts predicted by the MSA Transformer against the ground
state, for clade-matched sets at each clade threshold (mean ± sd over the draws, one line
per cluster size n in --ns, default 32), with the Δ cluster at each n (dotted, same
color) and random sets of the same sizes (dashed gray, ± sd band;
11_msat_identity_controls.py). The mean number of members per set replaced from a
coarser clade is printed for each threshold.

Reads output/<run>/seed_<seed>/identity_baseline/msat_clade_sweep.csv and writes
msat_clade_sweep_si.{pdf,png,eps} there.
"""

import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from run_options import MIXTURE

plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)
parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--state", default="GS")
parser.add_argument("--ns", type=int, nargs="+", default=[32])
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)
out = f"./output/{run}/seed_{args.seed}/identity_baseline"
key = f"{args.state}_all"

with open(f"{out}/msat_clade_sweep.csv") as f:
    rows = list(csv.DictReader(f))
clade = [r for r in rows if r["arm"] == "clade"]
levels = sorted({float(r["level"]) for r in clade}, reverse=True)
ns = sorted({int(r["n"]) for r in rows} & set(args.ns))

fig, ax = plt.subplots(figsize=(7, 5))
colors = (
    ["tab:blue"]
    if len(ns) == 1
    else plt.get_cmap("viridis")(np.linspace(0, 0.85, len(ns)))
)
for n, c in zip(ns, colors):
    m, s, fb = [], [], []
    for t in levels:
        sel = [r for r in clade if float(r["level"]) == t and int(r["n"]) == n]
        v = np.array([float(r[key]) for r in sel])
        m.append(v.mean())
        s.append(v.std())
        fb.append(np.mean([int(r["n_coarser"]) + int(r["n_anywhere"]) for r in sel]))
    m, s, fb = np.array(m), np.array(s), np.array(fb)
    ax.plot(levels, m, "-", color=c, label="clade-matched" if len(ns) == 1 else f"n = {n}")
    ax.fill_between(levels, m - s, m + s, color=c, alpha=0.15, lw=0)
    ax.plot(levels, m, "o", color=c, ms=7)
    d = next(float(r[key]) for r in rows if r["arm"] == "delta" and int(r["n"]) == n)
    ax.axhline(d, color=c, ls=":", lw=1.2)
    print(
        f"n={n}: Δ {d:.2f}; "
        + ", ".join(
            f"{t:.0%} {mm:.2f} (fallback {f:.0f})" for t, mm, f in zip(levels, m, fb)
        )
    )

rnd = f"{out}/msat_identity_baseline.csv"
if os.path.exists(rnd):
    with open(rnd) as f:
        v = np.array(
            [
                float(r[key])
                for r in csv.DictReader(f)
                if r["arm"] == "random" and int(r["n"]) in ns
            ]
        )
    ax.axhspan(v.mean() - v.std(), v.mean() + v.std(), color="0.88", zorder=0, lw=0)
    ax.axhline(v.mean(), color="0.5", ls="--", lw=1, zorder=0)
    print(f"random sets: {v.mean():.2f} ± {v.std():.2f}")

ax.invert_xaxis()
ax.set_xticks(levels, [f"{t:.0%}" for t in levels])
ax.set_xlabel("Clade threshold (identity)")
ax.set_ylabel(f"Precision ({args.state} contacts)")
handles, _ = ax.get_legend_handles_labels()
handles += [
    Line2D([], [], color=colors[0] if len(ns) == 1 else "0.3", ls=":", label="Δ cluster"),
    Line2D([], [], color="0.5", ls="--", label="random"),
]
if len(ns) == 1:
    ax.legend(
        handles=handles,
        fontsize=11,
        frameon=False,
        loc="upper right",
        bbox_to_anchor=(1.0, 0.86),
    )
else:
    ax.legend(handles=handles, fontsize=11, frameon=False, ncol=2, loc="lower left")
fig.tight_layout()
for ext in ("pdf", "png", "eps"):
    fig.savefig(f"{out}/msat_clade_sweep_si.{ext}", dpi=300)
print(f"Saved {out}/msat_clade_sweep_si.{{pdf,png,eps}}")
