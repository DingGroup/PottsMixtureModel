"""MSA Transformer contact precision of the clusters of several rankings, with replicates.

The precision of step 08 (the top-L contacts predicted from the query and the n - 1
sequences at one end of a ranking, reduced to 128 by greedy diversity selection,
against all the contacts of each reference state), for several rankings of the
filtered MSA side by side, and its spread: besides the full cluster, --n_reps
replicates each keep a random --frac of the cluster's n - 1 sequences (the query
always), so that the spread shows how much the precision depends on the particular
members.

Rankings (--models), each oriented so that cluster 0 is the end matching cluster 0 of
seed --align_to:
  potts_<s>   Δ of Potts seed s (output/<run>/phylogeny/delta_by_seed.tsv)
  ind_<j>     Δ_ind of solution j of 22_independent_site_mixture.py

Writes output/<run>/<--dir>/msat_replicates.csv (model, cluster, n, rep, with
rep -1 the full cluster, and the precision against each reference) and prints the mean
and standard deviation over the replicates, with the full-cluster value.
"""

import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import argparse
import csv
import pickle

import esm
import gemmi
import numpy as np
import torch
import yaml
from run_options import MIXTURE
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from pottsmix.msa import int2aa

torch.set_grad_enabled(False)
parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True, choices=["kaib", "rfah"])
parser.add_argument(
    "--models", nargs="+", default=["potts_2", "potts_3", "potts_9", "ind_0", "ind_1"]
)
parser.add_argument("--align_to", type=int, default=3)
parser.add_argument(
    "--dir",
    default="independent_site_train",
    help="the output directory of 22_independent_site_mixture.py, under output/<run>",
)
parser.add_argument(
    "--sizes", type=int, nargs="+", default=[8, 16, 32, 64, 128, 256, 512, 1024]
)
parser.add_argument("--n_reps", type=int, default=20)
parser.add_argument("--frac", type=float, default=0.8)
parser.add_argument("--seed", type=int, default=0)
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)

with open("./output/msa.pkl", "rb") as f:
    X = np.asarray(pickle.load(f)["msa"])
seqs = ["".join(int2aa(int(a)) for a in row) for row in X]
query = seqs[0]


def read_tsv(path):
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
        rows = [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]
    return header, rows


header, rows = read_tsv(f"./output/{run}/phylogeny/delta_by_seed.tsv")
col = {h: i for i, h in enumerate(header)}
ref = -np.array([float(r[col[f"delta_seed{args.align_to}"]]) for r in rows])
ranking = {}
for m in args.models:
    kind, k = m.split("_")
    if kind == "potts":
        v = -np.array([float(r[col[f"delta_seed{k}"]]) for r in rows])
    else:
        _, rr = read_tsv(f"./output/{run}/{args.dir}/opt_{k}/delta.tsv")
        v = np.array([float(r[1]) for r in rr])
    if spearmanr(v[1:], ref[1:])[0] < 0:
        v = -v
    ## natural sequences only, most cluster-0-like first
    ranking[m] = np.argsort(-v[1:], kind="stable") + 1


def greedy_select(msa, num_seqs):
    """As in 08_plot_contact_precision.py: keep the first, then add the sequence with
    the largest mean Hamming distance to those kept."""
    if len(msa) <= num_seqs:
        return msa
    array = np.array([list(s) for _, s in msa], dtype=np.bytes_).view(np.uint8)
    all_indices = np.arange(len(msa))
    indices = [0]
    pd = np.zeros((0, len(msa)))
    for _ in range(num_seqs - 1):
        pd = np.concatenate([pd, cdist(array[indices[-1:]], array, "hamming")])
        shifted = np.delete(pd, indices, axis=1).mean(0)
        indices.append(np.delete(all_indices, indices)[np.argmax(shifted)])
    return [msa[i] for i in sorted(indices)]


model, alphabet = esm.pretrained.esm_msa1b_t12_100M_UR50S()
model = model.eval().cuda() if torch.cuda.is_available() else model.eval()
converter = alphabet.get_batch_converter()

with open("./script/conf.yaml") as f:
    conf = yaml.safe_load(f)
L = len(conf["query_seq"][args.name])
STATE = {"2qke": "GS", "5jyt": "FS", "2lcl": "Active", "5ond": "Autoinhibited"}
far = np.triu(np.ones((L, L), bool), 7)


def contacts(pdb_id):
    def cb(res):
        a = res.find_atom("CB", "*") or res.find_atom("CA", "*")
        return np.array([a.pos.x, a.pos.y, a.pos.z])

    st = gemmi.read_structure(f"./data/{pdb_id}.cif")
    xyz = np.full((L, 3), np.nan)
    for res in st[0][0].get_polymer():
        xyz[res.seqid.num - 1] = cb(res)
    d = np.sqrt(((xyz[:, None] - xyz[None]) ** 2).sum(-1))
    return (d <= 10) & far


refs = conf["ref_structure"][args.name]
ids = [refs["ref0"]["pdb_id"], refs["ref1"]["pdb_id"]]
cont = [contacts(p) for p in ids]
if args.name == "rfah":
    cont[0][:97, :97] = cont[1][:97, :97]
labels = [STATE[p.lower()] for p in ids]


def precision(members):
    msa = greedy_select([("query", query)] + [(str(i), seqs[i]) for i in members], 128)
    _, _, tokens = converter([msa])
    pred = model.predict_contacts(tokens.to(next(model.parameters()).device))[0]
    pred = pred.cpu().numpy()
    pred = np.where(far, pred, -np.inf)
    top = pred >= np.sort(pred.ravel())[-L]
    return [float(c[top].mean()) for c in cont]


rng = np.random.default_rng(args.seed)
out = f"./output/{run}/{args.dir}/msat_replicates.csv"
results = []
for m in args.models:
    for k in (0, 1):
        order = ranking[m] if k == 0 else ranking[m][::-1]
        for n in args.sizes:
            cluster = order[: n - 1]
            results.append((m, k, n, -1, *precision(cluster)))
            keep = max(1, round(args.frac * len(cluster)))
            for r in range(args.n_reps):
                sub = np.sort(rng.choice(cluster, keep, replace=False))
                results.append((m, k, n, r, *precision(sub)))
        print(f"{m} cluster {k} done", flush=True)

with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "cluster", "n", "rep"] + labels)
    w.writerows(results)

res = np.array([r[4:] for r in results])
for k in (0, 1):
    for si, st in enumerate(labels):
        print(
            f"\ncluster {k}, precision against {st}: replicate mean ± sd [full cluster]"
        )
        print("n     " + "".join(f"{m:>22}" for m in args.models))
        for n in args.sizes:
            cells = []
            for m in args.models:
                sel = [
                    i
                    for i, r in enumerate(results)
                    if r[0] == m and r[1] == k and r[2] == n and r[3] >= 0
                ]
                full = next(
                    r[4 + si]
                    for r in results
                    if r[0] == m and r[1] == k and r[2] == n and r[3] < 0
                )
                cells.append(
                    f"{res[sel, si].mean():.2f} ± {res[sel, si].std():.2f} [{full:.2f}]"
                )
            print(f"{n:<5} " + "".join(f"{c:>22}" for c in cells))
print(f"\nSaved {out}")
