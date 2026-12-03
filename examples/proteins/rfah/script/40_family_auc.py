"""How well each Potts mixture fit separates NusG from RfaH (Supplementary Table 5, AUC).

For every seed, the area under the ROC curve of its component preference Δ(x)
(output/<run>/phylogeny/delta_by_seed.tsv, 12_tree_stats.py) for telling the NusG from
the RfaH sequences, over the sequences labelled from UniProt (the uniprot_label column of
output/phylogeny/family.tsv, 29_family_annotation.py), the query excluded. The sign of Δ
is arbitrary, so the larger of AUC and 1 - AUC is reported. Also prints the Spearman
correlation between the AUC and the validation log-likelihood of the fits
(output/<run>/ll_logs.pkl, 04_evaluate_pottsmix.py).
"""

import argparse
import pickle

import numpy as np
import pandas as pd
from run_options import MIXTURE
from scipy.stats import rankdata, spearmanr

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)

delta = pd.read_csv(f"./output/{run}/phylogeny/delta_by_seed.tsv", sep="\t")
fam = pd.read_csv("./output/phylogeny/family.tsv", sep="\t")
d = delta.merge(fam[["tree_name", "msa_id", "uniprot_label"]], on="tree_name")
d = d[(d.msa_id != "query") & d.uniprot_label.isin(["NusG", "RfaH"])]
is_nusg = (d.uniprot_label == "NusG").to_numpy()
print(f"{is_nusg.sum()} NusG and {(~is_nusg).sum()} RfaH sequences labelled from UniProt")


def auc(score, positive):
    """Mann-Whitney AUC: P(score of a positive > score of a negative), ties halved."""
    r = rankdata(score)
    n1, n0 = positive.sum(), (~positive).sum()
    return (r[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


with open(f"./output/{run}/ll_logs.pkl", "rb") as f:
    ll_val = pickle.load(f)["ll_val_log"]

rows = []
for s in args.seeds:
    a = auc(d[f"delta_seed{s}"].to_numpy(), is_nusg)
    rows.append((s, max(a, 1 - a), float(np.max(ll_val[s]))))
    print(f"seed {s}: AUC {max(a, 1 - a):.2f}  max validation ll {np.max(ll_val[s]):.2f}")
res = pd.DataFrame(rows, columns=["seed", "auc", "max_ll_val"])
rho = spearmanr(res.auc, res.max_ll_val).statistic
print(f"Spearman rho between AUC and maximum validation log-likelihood: {rho:.2f}")
res.round(4).to_csv(f"./output/{run}/family_auc.tsv", sep="\t", index=False)
print(f"Wrote ./output/{run}/family_auc.tsv")
