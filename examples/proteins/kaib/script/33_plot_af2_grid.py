"""Panel a of the controls figure as a grid of counts: AF2 predictions in the ground state
from the Δ cluster and its control sets.

Rows: the Δ cluster of seed --seed, side --side (one prediction per size; the cell gives
the state of that prediction, GS, FS or "–" for neither), and the control arms of
13_write_control_msas.py / 14_summarize_af2_controls.py (identity-matched, clade-matched
at 62% and 50% identity, random; the cell gives the number of the draws whose top-ranked
prediction is within --cutoff Å of the ground state, out of the draws at that size).
Columns: the cluster sizes --sizes. Cells are shaded by the fraction in the ground state
(the Δ cluster: 1 if its prediction is in the ground state, else 0).

Reads output/<run>/seed_<seed>/fold/controls/af2_controls_side<side>.csv (state labels
of step 14), and the draws added in fold/controls_extra/ if they exist, and writes output/<run>/figure_controls/controls_af2_grid<suffix>.{pdf,png,eps}.
"""

import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
from run_options import MIXTURE

plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)
parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--side", type=int, default=0)
parser.add_argument("--state", default="GS")
parser.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 250, 500])
parser.add_argument("--width", type=float, default=5.85)
parser.add_argument("--height", type=float, default=4.95)
parser.add_argument("--suffix", default="_fig4")
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)
s = args.side

base = f"./output/{run}/seed_{args.seed}/fold"
with open(f"{base}/controls/af2_controls_side{s}.csv") as f:
    rows = list(csv.DictReader(f))
## draws added later (13_write_control_msas.py --first_draw, set controls_extra),
## without their copy of the Δ cluster rows
extra = f"{base}/controls_extra/af2_controls_extra_side{s}.csv"
if os.path.exists(extra):
    with open(extra) as f:
        rows += [r for r in csv.DictReader(f) if r["arm"] != "delta"]
ARMS = [
    ("delta", "Δ cluster"),
    (f"matched{s}", "identity-matched"),
    (f"clade62_{s}", "clade (62%)"),
    (f"clade50_{s}", "clade (50%)"),
    ("random", "random"),
]

frac = np.zeros((len(ARMS), len(args.sizes)))
text = [["" for _ in args.sizes] for _ in ARMS]
for i, (arm, _) in enumerate(ARMS):
    for j, n in enumerate(args.sizes):
        sel = [r for r in rows if r["arm"] == arm and int(r["n"]) == n]
        if not sel:
            text[i][j] = "n/a"
            continue
        k = sum(r["state"] == args.state for r in sel)
        frac[i, j] = k / len(sel)
        if arm == "delta":
            st = sel[0]["state"]
            text[i][j] = st if st in ("GS", "FS") else "–"
        else:
            text[i][j] = f"{k}/{len(sel)}"
        print(f"{arm:12s} n={n:4d}: {text[i][j]}")

fig, ax = plt.subplots(figsize=(args.width, args.height))
ax.imshow(frac, cmap="Blues", vmin=0, vmax=1.25, aspect="auto")
for i in range(len(ARMS)):
    for j in range(len(args.sizes)):
        ax.text(
            j,
            i,
            text[i][j],
            ha="center",
            va="center",
            fontsize=15,
            color="white" if frac[i, j] > 0.6 else "black",
            fontweight="bold" if i == 0 else "normal",
        )
ax.set_xticks(range(len(args.sizes)), [str(n) for n in args.sizes])
ax.set_yticks(range(len(ARMS)), [lab for _, lab in ARMS])
## cluster sizes along the top, the title above them
ax.xaxis.set_label_position("top")
ax.xaxis.tick_top()
## the label of the sizes in the left column, level with them, like a row label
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
ax.set_title(f"AF2 predictions in {args.state}", fontsize=16, pad=40)
## a line under the Δ cluster row, which is one prediction, not a fraction of draws
ax.axhline(0.5, color="black", lw=1.5)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
fig.tight_layout()
out = f"./output/{run}/figure_controls/controls_af2_grid{args.suffix}"
for ext in ("pdf", "png", "eps"):
    fig.savefig(f"{out}.{ext}", dpi=300)
print(f"Saved {out}.{{pdf,png,eps}}")
