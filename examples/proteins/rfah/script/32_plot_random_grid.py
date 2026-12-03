"""AF2 predictions of the Δ cluster of seed --seed (side --side) and of random sets of
the RfaH MSA, as a grid of counts.

Row 1: the state of the one prediction from the Δ cluster at each size (Active,
Autoinhibited, Transient-like, or "–" for none of them). Rows 2 to 4: the number of the
random draws (query plus n random sequences of the MSA, 13_write_control_msas.py)
whose top-ranked prediction is in the active, transient-like and autoinhibited states
(within --cutoff Å, as labelled by 14_summarize_af2_controls.py), out of the draws at
that size, with the number of those with mean pLDDT ≥ --plddt in parentheses for the
active state. Cells are shaded by the fraction, in the color of the state.

Reads output/<run>/seed_<seed>/fold/controls/af2_controls_side<side>.csv and writes
output/<run>/seed_<seed>/fold/controls/random_grid.{pdf,png,eps}.
"""

import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from run_options import MIXTURE

plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)
parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--seed", type=int, default=9)
parser.add_argument("--side", type=int, default=0)
parser.add_argument("--sizes", type=int, nargs="+", default=[25, 50, 100, 150, 250])
parser.add_argument("--plddt", type=float, default=70.0)
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)

base = f"./output/{run}/seed_{args.seed}/fold/controls"
with open(f"{base}/af2_controls_side{args.side}.csv") as f:
    rows = list(csv.DictReader(f))

STATES = [
    ("Active", "active", "tab:blue"),
    ("Transient", "transient-like", "tab:green"),
    ("Autoinhibited", "autoinhibited", "tab:orange"),
]
SHORT = {"Active": "Active", "Transient": "Transient", "Autoinhibited": "Autoinh."}
COLOR = {s: c for s, _, c in STATES}

nr, nc = 1 + len(STATES), len(args.sizes)
img = np.ones((nr, nc, 3))
text = [["" for _ in range(nc)] for _ in range(nr)]
frac = np.zeros((nr, nc))


def shade(color, f):
    return 1 - 0.8 * f * (1 - np.array(to_rgb(color)))


for j, n in enumerate(args.sizes):
    d = [r for r in rows if r["arm"] == "delta" and int(r["n"]) == n]
    st = d[0]["state"] if d else None
    text[0][j] = SHORT.get(st, "–") if d else "n/a"
    if st in COLOR:
        img[0, j] = shade(COLOR[st], 1)
        frac[0, j] = 1
    sel = [r for r in rows if r["arm"] == "random" and int(r["n"]) == n]
    for i, (s, _, c) in enumerate(STATES, start=1):
        hit = [r for r in sel if r["state"] == s]
        frac[i, j] = len(hit) / len(sel)
        img[i, j] = shade(c, frac[i, j])
        text[i][j] = f"{len(hit)}/{len(sel)}"
        if s == "Active" and hit:
            conf = sum(float(r["plddt"]) >= args.plddt for r in hit)
            text[i][j] += f"\n({conf})"
    print(f"n={n:4d}: Δ {text[0][j]}; random " + ", ".join(
        f"{s} {text[i][j].split()[0]}" for i, (s, _, _) in enumerate(STATES, 1)
    ))

fig, ax = plt.subplots(figsize=(6.6, 4.6))
ax.imshow(img, aspect="auto")
for i in range(nr):
    for j in range(nc):
        ax.text(
            j,
            i,
            text[i][j],
            ha="center",
            va="center",
            fontsize=14 if i else 13,
            color="white" if frac[i, j] > 0.6 else "black",
            fontweight="bold" if i == 0 else "normal",
        )
ax.set_xticks(range(nc), [str(n) for n in args.sizes])
ax.set_yticks(
    range(nr), ["Δ cluster"] + [f"random: {lab}" for _, lab, _ in STATES]
)
ax.xaxis.tick_top()
ax.annotate(
    "Cluster size $n$",
    fontsize=plt.rcParams["xtick.labelsize"],
    xy=(0, 1),
    xycoords="axes fraction",
    xytext=(-8, plt.rcParams["xtick.major.pad"]),
    textcoords="offset points",
    ha="right",
    va="bottom",
)
ax.axhline(0.5, color="black", lw=1.5)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
fig.tight_layout()
out = f"{base}/random_grid"
for ext in ("pdf", "png", "eps"):
    fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
print(f"Saved {out}.{{pdf,png,eps}}")
