"""Paralog-family controls for the Δ cluster: does it do more than collect NusG?

The RfaH MSA holds RfaH, NusG and UpxY sequences (29_family_annotation.py), and the
Δ cluster at one end of a seed's ranking can be mostly NusG, whose CTD always has the
all-β fold of active RfaH. Arms, each the query plus a set of sequences (the query is
left out of every set), for seed --seed and the end --side of its Δ ranking (that of
06_rank_sequences.py, output/<run>/seed_<seed>/logprobratio.pkl):

  delta            the Δ cluster: the first n sequences of the ranking
  delta_nusg       the first n NusG sequences of the ranking (the ranking within NusG)
  delta_nonusg     the first n sequences of the ranking that are not NusG
  fam_matched      the same numbers of RfaH, NusG and UpxY sequences as the Δ cluster,
                   drawn at random from outside it, --draws draws
  nusg_random      n NusG sequences drawn at random, --draws draws
  rfah_random      n RfaH sequences drawn at random, --draws draws
  random           n sequences drawn at random from the whole MSA, --draws draws

--write_af2 writes, as in 13_write_control_msas.py (the query and n sequences, with
their A3M insertions), the ranked arms at n = 25, 50, ..., --af2_max and the drawn arms
at --af2_sizes into output/<run>/seed_<seed>/fold/family/msa/<arm>_<n>[_r<r>].a3m, with
family.tsv there (arm, n, draw, numbers of RfaH/NusG/UpxY); then
`sbatch --array=0-<N-1> script/07_colabfold.sh <run>/seed_<seed> family`.

--msat computes, as 11_msat_identity_controls.py (the query and n - 1 sequences,
reduced to 128 by greedy diversity selection), the precision of the top-L contacts
against every reference for n = 8, 16, ..., 1024, and writes
output/<run>/seed_<seed>/identity_baseline/msat_family.csv.
"""

import argparse
import csv
import os
import pickle

import numpy as np
import yaml
from run_options import MIXTURE

from pottsmix.msa import read_a3m

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True, choices=["kaib", "rfah"])
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--side", type=int, required=True, choices=[0, 1])
parser.add_argument("--draws", type=int, default=10)
parser.add_argument("--af2_max", type=int, default=400)
parser.add_argument(
    "--af2_sizes", type=int, nargs="*", default=[25, 50, 100, 150, 250, 400]
)
parser.add_argument("--msat_draws", type=int, default=30)
parser.add_argument("--write_af2", action="store_true")
parser.add_argument("--msat", action="store_true")
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)
FAMS = ("RfaH", "NusG", "UpxY")

with open("./output/msa.pkl", "rb") as f:
    md = pickle.load(f)
X = np.asarray(md["msa"])
ids = list(md["ids"])
assert ids[0] == "query"
X1, ids1 = X[1:], ids[1:]
N = len(ids1)
pos = {k: i for i, k in enumerate(ids1)}

## family of every sequence, in the order of the MSA (names.tsv follows it)
with open("./output/phylogeny/family.tsv") as f:
    rows = [ln.rstrip("\n").split("\t") for ln in list(f)[1:] if ln.strip()]
assert [r[1] for r in rows] == ids
fam = np.array([r[4] for r in rows])[1:]
fam_idx = {k: np.flatnonzero(fam == k) for k in FAMS}

with open(f"./output/{run}/seed_{args.seed}/logprobratio.pkl", "rb") as f:
    ranked = [k for k in pickle.load(f)["ids"] if k != "query"]
order = np.array([pos[k] for k in ranked])
if args.side == 1:
    order = order[::-1]
order_nusg = order[fam[order] == "NusG"]
order_nonusg = order[fam[order] != "NusG"]


def fam_matched(cluster, rng):
    outside = np.setdiff1d(np.arange(N), cluster)
    picked = [
        rng.choice(
            outside[fam[outside] == k], int((fam[cluster] == k).sum()), replace=False
        )
        for k in FAMS
    ]
    return np.concatenate(picked)


def ranked_arms(k):
    return {
        "delta": order[:k],
        "delta_nusg": order_nusg[:k],
        "delta_nonusg": order_nonusg[:k],
    }


def drawn_arms(k, rng):
    return {
        "fam_matched": fam_matched(order[:k], rng),
        "nusg_random": rng.choice(fam_idx["NusG"], k, replace=False),
        "rfah_random": rng.choice(fam_idx["RfaH"], k, replace=False),
        "random": rng.choice(N, k, replace=False),
    }


def counts(idx):
    return [int((fam[idx] == k).sum()) for k in FAMS]


if args.write_af2:
    with open("./script/conf.yaml") as f:
        raw = read_a3m(f"./data/{yaml.safe_load(f)['msa_file'][args.name]}")
    out = f"./output/{run}/seed_{args.seed}/fold/family/msa"
    os.makedirs(out, exist_ok=True)
    table = []

    def write(stem, idx, arm, n, r):
        with open(f"{out}/{stem}.a3m", "w") as f:
            f.write(">query\n" + raw["query"] + "\n")
            f.writelines(f">{ids1[i]}\n{raw[ids1[i]]}\n" for i in idx)
        table.append((stem, arm, n, r, *counts(idx)))

    for n in range(25, args.af2_max + 1, 25):
        for arm, idx in ranked_arms(n).items():
            if arm != "delta":  ## the Δ cluster itself is folded by step 06
                write(f"{arm}_{n}", idx, arm, n, 0)
    rng = np.random.default_rng(args.seed + 4000)
    for n in args.af2_sizes:
        for r in range(args.draws):
            for arm, idx in drawn_arms(n, rng).items():
                if arm != "random":  ## random sets of step 13 exist up to n = 250
                    write(f"{arm}_{n}_r{r}", idx, arm, n, r)
    with open(f"{out}/../family.tsv", "w") as f:
        f.write("file\tarm\tn\tdraw\tn_RfaH\tn_NusG\tn_UpxY\n")
        f.writelines("\t".join(map(str, t)) + "\n" for t in table)
    print(f"Wrote {len(table)} sub-MSAs to {out}")

if args.msat:
    import esm
    import gemmi
    import torch
    from scipy.spatial.distance import cdist

    from pottsmix.msa import int2aa

    torch.set_grad_enabled(False)
    with open("./script/conf.yaml") as f:
        config = yaml.safe_load(f)
    L = len(config["query_seq"][args.name])
    STATE = {"2QKE": "GS", "5JYT": "FS", "2LCL": "Active", "5OND": "Autoinhibited"}
    refs = config["ref_structure"][args.name]
    labels = [STATE[refs[k]["pdb_id"].upper()] for k in ("ref0", "ref1")]
    seqs = ["".join(int2aa(int(a)) for a in row) for row in X1]
    query_seq = "".join(int2aa(int(a)) for a in X[0])

    def cb(res):
        for a in res:
            if a.name == "CB":
                return a
        return next(a for a in res if a.name == "CA")

    def dist_matrix(path):
        residues = list(gemmi.read_structure(path)[0][0].get_polymer())
        d = np.full((L, L), np.inf)
        for r1 in residues:
            for r2 in residues:
                if r1 != r2:
                    d[r1.seqid.num - 1, r2.seqid.num - 1] = cb(r1).pos.dist(cb(r2).pos)
        return d

    mask = np.triu(np.ones((L, L), bool), k=7)
    c0 = (dist_matrix(f"./data/{refs['ref0']['pdb_id']}.cif") <= 10) & mask
    c1 = (dist_matrix(f"./data/{refs['ref1']['pdb_id']}.cif") <= 10) & mask
    if args.name == "rfah":
        c0[:97, :97] = c1[:97, :97]  ## the shared NTD; 2LCL holds only the CTD
    targets = {
        f"{labels[0]}_all": c0,
        f"{labels[1]}_all": c1,
        f"{labels[0]}_spec": c0 & ~c1,
        f"{labels[1]}_spec": c1 & ~c0,
    }
    if args.name == "rfah":
        ct = (dist_matrix("./data/intermediate_state_2.pdb") <= 10) & mask
        targets["Transient_all"] = ct
        targets["Transient_spec"] = ct & ~c0 & ~c1
        ## the CTD alone (residues 98-162), where the two folds differ
        ctd = np.zeros((L, L), bool)
        ctd[97:, 97:] = True
        for k in list(targets):
            targets[f"{k}_ctd"] = targets[k] & ctd

    model, alphabet = esm.pretrained.esm_msa1b_t12_100M_UR50S()
    model = model.eval().cuda() if torch.cuda.is_available() else model.eval()
    converter = alphabet.get_batch_converter()

    def greedy_select(msa, num_seqs):
        if len(msa) <= num_seqs:
            return msa
        arr = np.array([list(s) for _, s in msa], dtype=np.bytes_).view(np.uint8)
        all_idx = np.arange(len(msa))
        idx = [0]
        pd = np.zeros((0, len(msa)))
        for _ in range(num_seqs - 1):
            pd = np.concatenate([pd, cdist(arr[idx[-1:]], arr, "hamming")])
            sd = np.delete(pd, idx, axis=1).mean(0)
            idx.append(np.delete(all_idx, idx)[np.argmax(sd)])
        return [msa[i] for i in sorted(idx)]

    def precision(idx):
        msa_in = [("query", query_seq)] + [(ids1[i], seqs[i]) for i in idx]
        _, _, tok = converter([greedy_select(msa_in, 128)])
        cp = model.predict_contacts(tok.to(next(model.parameters()).device))[0]
        cp = np.where(mask, cp.cpu().numpy(), -np.inf)
        pred = np.zeros(L * L, bool)
        pred[np.argsort(cp.ravel())[::-1][:L]] = True
        pred = pred.reshape(L, L)
        ## the CTD targets are scored on the top predictions within the CTD
        res = {k: float(t[pred].mean()) for k, t in targets.items() if "_ctd" not in k}
        if args.name == "rfah":
            cpc = np.where(ctd, cp, -np.inf)
            k_ctd = L - 97
            pc = np.zeros(L * L, bool)
            pc[np.argsort(cpc.ravel())[::-1][:k_ctd]] = True
            pc = pc.reshape(L, L)
            res.update(
                {k: float(t[pc].mean()) for k, t in targets.items() if "_ctd" in k}
            )
        return res

    rng = np.random.default_rng(args.seed + 5000)
    out_rows = []
    for n in [8, 16, 32, 64, 128, 256, 512, 1024]:
        k = n - 1
        for arm, idx in ranked_arms(k).items():
            out_rows.append(
                {
                    "arm": arm,
                    "n": n,
                    "rep": 0,
                    **dict(zip(FAMS, counts(idx))),
                    **precision(idx),
                }
            )
        for r in range(args.msat_draws):
            for arm, idx in drawn_arms(k, rng).items():
                out_rows.append(
                    {
                        "arm": arm,
                        "n": n,
                        "rep": r,
                        **dict(zip(FAMS, counts(idx))),
                        **precision(idx),
                    }
                )
        print(f"n={n} done", flush=True)
    out = f"./output/{run}/seed_{args.seed}/identity_baseline"
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/msat_family.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"Saved {out}/msat_family.csv")
