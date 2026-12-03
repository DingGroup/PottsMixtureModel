"""SI figure: AF2 predictions from random subsets of the KaiB MSA, by state.

For each size n, n sequences are drawn at random from the filtered MSA, the query is
prepended, and the subset is folded with ColabFold; 30 draws per n for n = 5, 10, ...,
100. The subsets are written, folded and summarized as a set of their own:

  uv run python script/13_write_control_msas.py --name kaib --seed 3 --side 0 --sizes \
      --random_sizes $(seq 5 5 100) --random_draws 30 --skip_coverage --set random_subsets
  sbatch --array=0-<N-1> script/07_colabfold.sh pottsmix/seed_3 random_subsets
  uv run python script/14_summarize_af2_controls.py --name kaib --seed 3 --side 0 \
      --set random_subsets

N is the number of sub-MSAs that step 13 writes (it prints it; 680 with the 80 of its
ident_top arm, which this figure does not use). 14_summarize_af2_controls.py gives the CA RMSD of each top-ranked model to the ground
state (2QKE) and the fold-switched state (5JYT) over the residue windows of conf.yaml,
and its mean pLDDT. Each prediction is labelled with the state within --cutoff Å, as in
10_summarize_seeds_af2.py (else "other"), and the figure stacks, for each n, the
fraction of predictions in the ground state, in the fold-switched state, and in
neither; the hatched part of each bar is the predictions with mean pLDDT below
--plddt.

Reads output/<run>/seed_<seed>/fold/random_subsets/af2_random_subsets_side0.csv and
writes random_subsets_states.{pdf,png,eps} next to it.
"""

import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from run_options import MIXTURE

plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)
parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--cutoff", type=float, default=3.0, help="RMSD cutoff (A)")
parser.add_argument("--plddt", type=float, default=70.0)
parser.add_argument("--seed", type=int, default=3)
parser.add_argument(
    "--csv", help="the summary of 14_summarize_af2_controls.py (default: from --seed)"
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()

path = args.csv or (
    f"./output/{MIXTURE.dir_name(args)}/seed_{args.seed}"
    "/fold/random_subsets/af2_random_subsets_side0.csv"
)
rows = [
    {
        "size": r["n"],
        "rmsd_ref0": r["rmsd_GS"],
        "rmsd_ref1": r["rmsd_FS"],
        "mean_plddt": r["plddt"],
    }
    for r in csv.DictReader(open(path))
    if r["arm"] == "random"
]


def state(r):
    gs, fs = float(r["rmsd_ref0"]), float(r["rmsd_ref1"])
    if gs < args.cutoff and gs <= fs:
        return "GS"
    if fs < args.cutoff:
        return "FS"
    return "other"


ns = sorted({int(r["size"]) for r in rows})
STATES = [
    ("GS", "tab:blue", "ground state"),
    ("FS", "tab:orange", "fold-switched state"),
    ("other", "0.7", "neither"),
]
frac = {s: [] for s, _, _ in STATES}
low = {s: [] for s, _, _ in STATES}
for n in ns:
    sel = [r for r in rows if int(r["size"]) == n]
    for s, _, _ in STATES:
        hit = [r for r in sel if state(r) == s]
        frac[s].append(len(hit) / len(sel))
        low[s].append(sum(float(r["mean_plddt"]) < args.plddt for r in hit) / len(sel))
    print(
        f"n={n:3d} ({len(sel)} draws): "
        + ", ".join(
            f"{s} {round(frac[s][-1] * len(sel))} ({round(low[s][-1] * len(sel))} low pLDDT)"
            for s, _, _ in STATES
        )
    )

fig, ax = plt.subplots(figsize=(9, 4.6))
bottom = np.zeros(len(ns))
for s, color, label in STATES:
    f, lo = np.array(frac[s]), np.array(low[s])
    ## the confident part, then the low-confidence part hatched on top of it
    ax.bar(ns, f - lo, bottom=bottom, width=4, color=color, label=label, lw=0)
    ax.bar(
        ns,
        lo,
        bottom=bottom + f - lo,
        width=4,
        color=color,
        hatch="///",
        edgecolor="white",
        lw=0,
    )
    bottom += f
ax.set_xlabel("Number of sequences $n$")
ax.set_ylabel("Fraction of predictions")
ax.set_xticks(np.arange(10, max(ns) + 1, 10))
ax.set_xlim(0, max(ns) + 3)
ax.set_ylim(0, 1)
handles, _ = ax.get_legend_handles_labels()
handles.append(
    Patch(
        facecolor="0.55",
        hatch="///",
        edgecolor="white",
        label=f"pLDDT < {args.plddt:g}",
    )
)
ax.legend(
    handles=handles,
    fontsize=12,
    frameon=False,
    ncol=4,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.0),
)
out = os.path.join(os.path.dirname(path), "random_subsets_states")
for ext in ("pdf", "png", "eps"):
    fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
print(f"Saved {out}.{{pdf,png,eps}}")
