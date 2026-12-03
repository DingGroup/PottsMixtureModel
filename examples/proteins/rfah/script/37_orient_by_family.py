"""Orient the components of every seed by paralog family, one group of seeds at a time.

--groups lists groups of seeds with similar rankings, the first seed of each group its
reference. The reference is oriented by family: the n_first sequences at either end of
its Δ ranking (the query left out; end 0 the lowest Δ, as in 06_rank_sequences.py) are
counted (output/phylogeny/family.tsv of 29_family_annotation.py), and its components are
to be swapped (flip = 1) if end 1 holds more NusG sequences than end 0, so that its
cluster 0 is its NusG-rich end. Every other seed of the group is oriented so that its
ranking agrees with that of the reference (positive Spearman correlation of Δ), so that
cluster 0 is the same end for every seed of a group. Also prints the NusG fraction at
either end for a few sizes, after the flips.

Writes output/<run>/orient_nusg.tsv (seed, reference, flip, and the NusG fraction among the first
--n_first sequences of either end, as fitted), read by --flips of
10_summarize_seeds_af2.py, 19_plot_precision_all_seeds.py and 35_coupling_contacts.py.
"""

import argparse

import numpy as np
import pandas as pd
from run_options import MIXTURE
from scipy.stats import spearmanr

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument(
    "--groups",
    nargs="+",
    default=["9 1", "6 0 5 7", "8", "2", "3", "4"],
    help="groups of seeds, the first of each its reference",
)
parser.add_argument("--n_first", type=int, default=100)
parser.add_argument("--report_sizes", type=int, nargs="*", default=[25, 100, 250])
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)

family = pd.read_csv("./output/phylogeny/family.tsv", sep="\t").set_index("tree_name")[
    "family"
]
delta = pd.read_csv(f"./output/{run}/phylogeny/delta_by_seed.tsv", sep="\t", index_col=0)
delta = delta.iloc[1:]  ## the query is the first row


def nusg_fraction(names):
    return float((family.reindex(names) == "NusG").mean())


rows = []
for grp in args.groups:
    seeds = [int(x) for x in grp.split()]
    ref = seeds[0]
    for s in seeds:
        order = delta[f"delta_seed{s}"].sort_values().index  ## end 0: lowest Δ
        ends = (order, order[::-1])
        f = [nusg_fraction(e[: args.n_first]) for e in ends]
        if s == ref:
            flip = int(f[1] > f[0])
            ref_flip = flip
        else:
            rho = spearmanr(delta[f"delta_seed{s}"], delta[f"delta_seed{ref}"])[0]
            flip = ref_flip ^ int(rho < 0)
        rows.append((s, ref, flip, f[0], f[1]))
        report = " | ".join(
            f"cluster {k}: "
            + " ".join(
                f"{n}:{nusg_fraction(ends[k ^ flip][:n]):.2f}" for n in args.report_sizes
            )
            for k in (0, 1)
        )
        print(f"seed {s} (reference {ref}): flip {flip}; NusG fraction {report}")

out = f"./output/{run}/orient_nusg.tsv"
pd.DataFrame(rows, columns=["seed", "reference", "flip", "nusg_end0", "nusg_end1"]).to_csv(
    out, sep="\t", index=False, float_format="%.3f"
)
print(f"Wrote {out}")
