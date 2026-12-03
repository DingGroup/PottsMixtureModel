"""Panel of the controls figure: component preference under the IS mixture against Potts.

Δ(x) of every sequence of the MSA under independent-site solution --ind_solution
(22_independent_site_mixture.py) against Δ(x) under Potts seed --seed, both oriented so
that positive is the ground-state side (as panel a of 26_plot_independent_site_si.py),
with the query as a black star and the Spearman correlation.

Writes output/<run>/figure_controls/controls_delta_is_vs_potts<suffix>.{pdf,png,eps}.
"""

import argparse
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
from run_options import MIXTURE
from scipy.stats import spearmanr

plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)
parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--ind_dir", default="independent_site_train")
parser.add_argument("--ind_solution", type=int, default=1)
parser.add_argument("--ind_label", default="IS mixture")
parser.add_argument("--size", type=float, default=4.8, help="figure height (inches)")
parser.add_argument("--suffix", default="_fig4")
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)


def column(path, name):
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
        i = header.index(name)
        return np.array([float(ln.split("\t")[i]) for ln in f if ln.strip()])


## the Potts Δ with the ground-state side (cluster 0 of seed 3, low Δ) positive
potts = -column(f"./output/{run}/phylogeny/delta_by_seed.tsv", f"delta_seed{args.seed}")
ind = column(
    f"./output/{run}/{args.ind_dir}/opt_{args.ind_solution}/delta.tsv", "delta_ind"
)
if spearmanr(potts[1:], ind[1:])[0] < 0:
    ind = -ind
with open("./output/msa.pkl", "rb") as f:
    X = np.asarray(pickle.load(f)["msa"])
q = X[0]
identity = ((X == q) & (q != 0)).sum(1) / (q != 0).sum()

rest = np.arange(len(X)) > 0
fig, ax = plt.subplots(figsize=(args.size, args.size))
ax.scatter(potts[rest], ind[rest], color="0.45", alpha=0.5, s=6, lw=0, rasterized=True)
## the query, as the black star of Figure S5
ax.plot(potts[0], ind[0], "*", ms=17, color="black", zorder=5)
ax.axhline(0, color="0.5", lw=0.8, ls="--", zorder=0)
ax.axvline(0, color="0.5", lw=0.8, ls="--", zorder=0)
ax.set_box_aspect(1)
rho = spearmanr(potts[rest], ind[rest])[0]
ax.set_title(f"$\\rho$ = {rho:.2f}", fontsize=16)
ax.set_xlabel(r"$\Delta(x)$, Potts mixture")
ax.set_ylabel(rf"$\Delta(x)$, {args.ind_label}")
fig.tight_layout()
out = f"./output/{run}/figure_controls/controls_delta_is_vs_potts{args.suffix}"
for ext in ("pdf", "png", "eps"):
    fig.savefig(f"{out}.{ext}", dpi=300)
print(f"ρ = {rho:.3f}; saved {out}.{{pdf,png,eps}}")
