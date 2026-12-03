"""AF2 predictions of the independent-site mixture's sub-MSAs (step 23), next to Potts.

Labels the top-ranked prediction of every sub-MSA of 23_independent_site_msas.py with
its closest reference, if its CA RMSD is below --cutoff, else "other", as
14_summarize_af2_controls.py does, for the solutions --opts and the sets natural and
simulated. Cluster 0 of a solution is the side positive in its Δ_ind, aligned with
cluster 0 of seed --align_to, so it is set beside that cluster of the Potts seeds
--seeds, relabelled likewise (from seed_summary/af2_<name>.csv of step 10).

Prints the state of each prediction per cluster and size, and writes
output/<run>/<--dir>/af2_summary.csv.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse
import csv
import glob

import gemmi
import numpy as np
import yaml
from run_options import MIXTURE
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True, choices=["kaib", "rfah"])
parser.add_argument("--opts", type=int, nargs="+", default=[0, 1])
parser.add_argument(
    "--dir",
    default="independent_site_train",
    help="the output directory of 22_independent_site_mixture.py, under output/<run>",
)
parser.add_argument("--seeds", type=int, nargs="*", default=[3, 9])
parser.add_argument("--align_to", type=int, default=3)
parser.add_argument("--cutoff", type=float, default=3.0, help="RMSD cutoff (A)")
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)

with open("./script/conf.yaml") as f:
    refs = yaml.safe_load(f)["ref_structure"][args.name]
STATE = {"2QKE": "GS", "5JYT": "FS", "2LCL": "Active", "5OND": "Autoinhibited"}


def ca_and_plddt(path, start=None, end=None):
    chain = gemmi.read_structure(path)[0][0]
    xyz, b = [], []
    for res in chain:
        if start is not None and res.seqid.num < start:
            continue
        if end is not None and res.seqid.num >= end:
            continue
        ca = res.find_atom("CA", "\0")
        if ca:
            xyz.append((ca.pos.x, ca.pos.y, ca.pos.z))
            b.append(ca.b_iso)
    return np.array(xyz), np.array(b)


def rmsd(c1, c2):
    c1 = c1 - c1.mean(0)
    c2 = c2 - c2.mean(0)
    rot, _ = Rotation.align_vectors(c1, c2)
    return float(np.sqrt(np.mean(np.sum((c1 - rot.apply(c2)) ** 2, axis=1))))


references = []
for key in ("ref0", "ref1"):
    r = refs[key]
    xyz, _ = ca_and_plddt(f"./data/{r['pdb_id']}.cif", r["start_seqid"], r["end_seqid"])
    references.append(
        (STATE[r["pdb_id"].upper()], xyz, r["start_seqid"], r["end_seqid"])
    )


def label(path):
    pred, plddt = ca_and_plddt(path)
    rm = {st: rmsd(pred[s - 1 : e - 1], m) for st, m, s, e in references}
    best = min(rm, key=rm.get)
    s, e = next((r[2], r[3]) for r in references if r[0] == best)
    return best if rm[best] < args.cutoff else "other", float(
        plddt[s - 1 : e - 1].mean()
    )


rows = []
for o in args.opts:
    for msa_set in ("natural", "simulated"):
        base = f"./output/{run}/{args.dir}/opt_{o}/fold/{msa_set}/structures"
        for d in sorted(glob.glob(f"{base}/size_*")):
            n, k = map(int, os.path.basename(d).split("_")[1:3])
            hits = glob.glob(f"{d}/*_unrelaxed_rank_001_*.pdb")
            if not hits:
                print(f"no prediction for {d}")
                continue
            st, pl = label(hits[0])
            rows.append(
                {
                    "model": f"ind_{o}",
                    "msa": msa_set,
                    "cluster": k,
                    "n": n,
                    "state": st,
                    "plddt": pl,
                }
            )

## the Potts seeds, with clusters relabelled to agree with seed --align_to
with open(f"./output/{run}/phylogeny/delta_by_seed.tsv") as f:
    header = f.readline().rstrip("\n").split("\t")
    vals = np.array(
        [[float(x) for x in ln.rstrip("\n").split("\t")[1:]] for ln in f if ln.strip()]
    )
seeds_all = [int(h.replace("delta_seed", "")) for h in header[1:]]
ref = vals[1:, seeds_all.index(args.align_to)]
flip = {s: int(spearmanr(vals[1:, i], ref)[0] < 0) for i, s in enumerate(seeds_all)}
sizes = sorted({r["n"] for r in rows})
with open(f"./output/{run}/seed_summary/af2_{args.name}.csv") as f:
    for r in csv.DictReader(f):
        s = int(r["seed"])
        if s in args.seeds and int(r["n"]) in sizes:
            rows.append(
                {
                    "model": f"potts_{s}",
                    "msa": r["msa"],
                    "cluster": int(r["cluster"]) ^ flip[s],
                    "n": int(r["n"]),
                    "state": r["state"],
                    "plddt": float(r["plddt"]),
                }
            )

out = f"./output/{run}/{args.dir}/af2_summary.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

models = [f"ind_{o}" for o in args.opts] + [f"potts_{s}" for s in args.seeds]
for msa_set in ("natural", "simulated"):
    for k in (0, 1):
        print(f"\n{msa_set}, cluster {k} (state/pLDDT)")
        print("n      " + "".join(f"{m:>14}" for m in models))
        for n in sizes:
            cells = []
            for m in models:
                hit = [
                    r
                    for r in rows
                    if r["model"] == m
                    and r["msa"] == msa_set
                    and r["cluster"] == k
                    and r["n"] == n
                ]
                cells.append(f"{hit[0]['state']}/{hit[0]['plddt']:.0f}" if hit else "-")
            print(f"{n:<6} " + "".join(f"{c:>14}" for c in cells))
print(f"\nSaved {out}")
