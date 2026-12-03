"""Agreement of every transient-fold prediction with the NMR shifts of state B
(Methods, "Secondary chemical shifts"; Results, the range and median over 107 predictions).

Among all ColabFold predictions of seed --seed, from the natural and the simulated MSA
and of all five ranks (output/<run>/seed_<seed>/fold/{natural,simulated}/structures/),
the candidates are those whose CTD adopts the transient fold, a CA RMSD of at most
--cutoff Å over residues 119-153 to either transient-state reference
(data/intermediate_state_{1,2}.pdb), with a mean pLDDT of at least --min_plddt over
those residues. Each candidate is cut to the measured construct (residues 101-162),
protonated with reduce, and its backbone shifts are predicted with SPARTA+, as in
09_predict_shifts.py; the candidates are ranked by the mean of the Pearson correlations
of their secondary 13C-alpha and 13C' shifts with those of state B (BMRB 52719).

Needs reduce (on PATH, or set REDUCE) and SPARTA+ (set SPARTAP_DIR). Writes the
candidates and their SPARTA+ tables to output/<run>/seed_<seed>/nmr_screen/ and the
ranking to output/<run>/seed_<seed>/nmr_screen/ranking.tsv.
"""

import argparse
import glob
import os
import re
import shutil
import subprocess

import gemmi
import numpy as np
import pandas as pd
from nmr_shifts import CONSTRUCT_FIRST, paired_shifts, read_bmrb, read_sparta
from run_options import MIXTURE

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--seed", type=int, default=9)
parser.add_argument("--cutoff", type=float, default=3.0, help="CA RMSD cutoff (A)")
parser.add_argument("--min_plddt", type=float, default=60.0)
parser.add_argument("--first", type=int, default=119, help="first residue of the window")
parser.add_argument("--last", type=int, default=153, help="last residue of the window")
MIXTURE.add_arguments(parser)
args = parser.parse_args()

reduce = os.environ.get("REDUCE", "reduce")
sparta_dir = os.environ.get("SPARTAP_DIR")
if shutil.which(reduce) is None:
    raise SystemExit(f"reduce not found: {reduce}; set REDUCE")
if sparta_dir is None or not os.path.isfile(os.path.join(sparta_dir, "sparta+")):
    raise SystemExit("set SPARTAP_DIR to the SPARTA+ installation directory")

seed_dir = f"./output/{MIXTURE.dir_name(args)}/seed_{args.seed}"
out_dir = f"{seed_dir}/nmr_screen"
os.makedirs(out_dir, exist_ok=True)


def window(path):
    """CA coordinates and pLDDT (B-factor) of residues --first to --last."""
    xyz, plddt = {}, {}
    for res in gemmi.read_structure(path)[0][0]:
        n = res.seqid.num
        if args.first <= n <= args.last:
            ca = res.find_atom("CA", "*")
            xyz[n], plddt[n] = np.array(ca.pos.tolist()), ca.b_iso
    keys = sorted(xyz)
    return keys, np.array([xyz[k] for k in keys]), np.array([plddt[k] for k in keys])


def rmsd(a, b):
    """CA RMSD after optimal superposition (Kabsch)."""
    a, b = a - a.mean(0), b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d
    return float(np.sqrt(max((a**2).sum() + (b**2).sum() - 2 * s.sum(), 0) / len(a)))


refs = [window(f"./data/intermediate_state_{k}.pdb") for k in (1, 2)]

## candidates: the transient fold, confidently predicted
candidates = []
for msa_set in ("natural", "simulated"):
    for path in sorted(glob.glob(f"{seed_dir}/fold/{msa_set}/structures/*/*_unrelaxed_rank_00?_*.pdb")):
        keys, xyz, plddt = window(path)
        r = min(rmsd(xyz, ref_xyz) for ref_keys, ref_xyz, _ in refs if ref_keys == keys)
        if r <= args.cutoff and plddt.mean() >= args.min_plddt:
            name = os.path.basename(os.path.dirname(path))
            rank = int(re.search(r"_rank_(\d+)_", path).group(1))
            candidates.append((f"{msa_set[:3]}_{name}_r{rank}", path, r, plddt.mean()))
print(f"{len(candidates)} predictions of the transient fold with mean pLDDT >= {args.min_plddt:g}")

## shifts of every candidate, as in 09_predict_shifts.py
for label, path, _, _ in candidates:
    structure = gemmi.read_structure(path)
    for chain in structure[0]:
        for i in reversed(range(len(chain))):
            if chain[i].seqid.num < CONSTRUCT_FIRST:
                del chain[i]
    construct = f"{out_dir}/{label}.pdb"
    structure.write_pdb(construct)
    with open(f"{out_dir}/{label}FH.pdb", "w") as f:
        subprocess.run([reduce, "-FLIP", construct], stdout=f, stderr=subprocess.DEVNULL)
env = dict(os.environ, SPARTAP_DIR=sparta_dir, SPARTA_DIR=sparta_dir)
env["PATH"] = f"{env['PATH']}:{sparta_dir}"
pdbs = [f"{label}FH.pdb" for label, _, _, _ in candidates]
subprocess.run(["sparta+", "-in", *pdbs], cwd=out_dir, env=env, check=True)

## rank by agreement with state B
exp = read_bmrb("./data/bmr52719_3.str")
rows = []
for label, path, r, pl in candidates:
    pred = read_sparta(f"{out_dir}/{label}FH_pred.tab")
    rs = {}
    for atom in ("CA", "C"):
        x, y = paired_shifts(pred, exp, atom, secondary=True)
        rs[atom] = float(np.corrcoef(x, y)[0, 1])
    rows.append(
        {
            "label": label,
            "rmsd_transient": round(r, 2),
            "plddt": round(pl, 1),
            "r_CA": round(rs["CA"], 3),
            "r_C": round(rs["C"], 3),
            "mean_r": round((rs["CA"] + rs["C"]) / 2, 3),
            "path": os.path.relpath(path, f"{seed_dir}/fold"),
        }
    )
ranking = pd.DataFrame(rows).sort_values("mean_r", ascending=False)
ranking.to_csv(f"{out_dir}/ranking.tsv", sep="\t", index=False)
print(ranking.head(10).drop(columns="path").to_string(index=False))
for col in ("r_C", "r_CA"):
    v = ranking[col]
    print(f"{col}: min {v.min():.2f}, median {v.median():.2f}, max {v.max():.2f}")
print(f"r_C above 0.45 (an autoinhibited-state prediction): {(ranking.r_C > 0.45).sum()} of {len(ranking)}")
print(f"best: {ranking.iloc[0]['path']}")
print(f"Wrote {out_dir}/ranking.tsv")
