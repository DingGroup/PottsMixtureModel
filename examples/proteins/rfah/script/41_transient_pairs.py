"""Top coupling pairs of one component that are contacts of the transient state (Results,
"Application to RfaH", the J_1 pairs of Fig. 5e).

For component --component of seed --seed (at its step of maximum validation
log-likelihood, labelled by --flips as in 35_coupling_contacts.py), the top L/3 coupling
pairs with |i - j| > 6 (scored as in 35_coupling_contacts.py) are compared with the
contacts (CB-CB, CA for glycine, <= 10 Å) of the transient-state model
data/intermediate_state_2.pdb, of the active state (2LCL; its NTD block taken from 5OND)
and of the autoinhibited state (5OND). Prints the pairs within the CTD (residues 98-162)
that are transient contacts, with the secondary-structure element of each residue in the
transient model (DSSP) and the other states in which the pair is also a contact, and
counts all top pairs by the states in which they are contacts.
"""

import argparse
import pickle

import gemmi
import numpy as np
import pandas as pd
import pydssp
from run_options import MIXTURE

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--seed", type=int, default=9)
parser.add_argument("--component", type=int, default=1)
parser.add_argument("--flips", default="./output/pottsmix/orient_nusg.tsv")
parser.add_argument("--transient", default="./data/intermediate_state_2.pdb")
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)

L, MIN_SEP, NTD_END, CUTOFF = 162, 6, 97, 10.0
kept = np.asarray(pickle.load(open("./output/msa.pkl", "rb"))["positions_kept"])


def cb(res):
    for name in ("CB", "CA"):
        for a in res:
            if a.name == name:
                return a


def dist(path):
    res = list(gemmi.read_structure(path)[0][0].get_polymer())
    d = np.full((L, L), np.inf)
    for r1 in res:
        for r2 in res:
            if r1.seqid.num != r2.seqid.num:
                d[r1.seqid.num - 1, r2.seqid.num - 1] = cb(r1).pos.dist(cb(r2).pos)
    return d


ii, jj = np.indices((L, L))
mask = (jj - ii) > MIN_SEP
d_act, d_ai = dist("./data/2LCL.cif"), dist("./data/5OND.cif")
d_act[:NTD_END, :NTD_END] = d_ai[:NTD_END, :NTD_END]
c_act, c_ai, c_tr = (d_act <= CUTOFF) & mask, (d_ai <= CUTOFF) & mask, (dist(args.transient) <= CUTOFF) & mask

## the component, labelled as in 35_coupling_contacts.py
t = pd.read_csv(args.flips, sep="\t")
flip = dict(zip(t["seed"].astype(int), t["flip"].astype(int)))
ll = pickle.load(open(f"./output/{run}/ll_logs.pkl", "rb"))["ll_val_log"]
step = int(np.argmax(ll[args.seed]))
params = pickle.load(open(f"./output/{run}/seed_{args.seed}/models/step_{step}.pkl", "rb"))["params"]
J = np.asarray(params["J"])[args.component ^ flip.get(args.seed, 0)]

## top L/3 pairs, scored as in 35_coupling_contacts.py
Lk = J.shape[-1]
F = np.zeros((Lk, Lk))
for i in range(Lk):
    for j in range(i + 1, Lk):
        B = J[1:, 1:, i, j]
        B = B - B.mean(0, keepdims=True) - B.mean(1, keepdims=True) + B.mean()
        F[i, j] = F[j, i] = np.sqrt((B * B).sum())
S = F - np.outer(F.mean(1), F.mean(0)) / F.mean()
a, b = np.indices(S.shape)
S[(b - a) <= MIN_SEP] = -np.inf
S[b <= a] = -np.inf
cut = np.sort(S.ravel())[-(Lk // 3)]
pairs = [(kept[p], kept[q]) for p, q in np.argwhere(S >= cut)]
print(f"seed {args.seed}, J_{args.component} (step {step}): {len(pairs)} top pairs")

## secondary-structure elements of the transient model
coord = pydssp.read_pdbtext(open(args.transient).read())
ss = "".join(pydssp.assign(coord, out_type="c3"))
segments, start = [], None
for k in range(NTD_END, L + 1):
    c = ss[k] if k < L else "-"
    if start is not None and (c != ss[start] or k == L):
        if ss[start] != "-":
            segments.append((ss[start], start + 1, k))
        start = None
    if start is None and c != "-" and k < L:
        start = k
print("CTD elements of the transient model (DSSP, residues):", segments)


def element(r):
    return next((f"{c}{s}-{e}" for c, s, e in segments if s <= r + 1 <= e), "loop")


counts = {}
for i, j in pairs:
    key = "".join(x if m[i, j] else "-" for x, m in (("T", c_tr), ("A", c_act), ("I", c_ai)))
    ctd = i >= NTD_END and j >= NTD_END
    counts[(key, ctd)] = counts.get((key, ctd), 0) + 1
    if ctd and c_tr[i, j]:
        also = [s for s, m in (("active", c_act), ("autoinhibited", c_ai)) if m[i, j]]
        print(f"  {i + 1}-{j + 1}  {element(i)} / {element(j)}  also a contact of: {', '.join(also) or 'neither'}")
print("top pairs by state (T transient, A active, I autoinhibited; CTD only or not):")
for (key, ctd), n in sorted(counts.items()):
    print(f"  {key}  {'CTD' if ctd else 'NTD/interdomain'}  {n}")
