"""AF2 outcome of every PottsMix seed in one table and one figure.

For every seed, MSA (natural, simulated), cluster (0, 1) and sub-MSA size n, reads the
top-ranked ColabFold prediction (step 07), computes its CA RMSD to each reference over
the windows of conf.yaml, as 08_plot_rmsd.py does, and, for RfaH, the smaller RMSD to
the two transient-state models data/intermediate_state_{1,2}.pdb over the window of
the autoinhibited reference, as 08_plot_rmsd_intermediate.py does. A prediction is
labelled with its closest reference if that RMSD is below --cutoff, and "other"
otherwise; its mean pLDDT is taken over the window of the closest reference.

Writes to output/<run>/seed_summary/:
  af2_<name>.csv          one row per prediction
  af2_<name>_counts.txt   per seed and cluster, how many sizes give each state (and how
                          many of those have pLDDT < 70), overall and at n <= --small_n,
                          with the seed's validation log-likelihood rank and alpha_0
  af2_<name>.{png,pdf}    state vs n, one strip per seed and cluster, lighter where
                          pLDDT < 70; with --align_to, the clusters of the figure are
                          relabelled so that cluster 0 of every seed is the end
                          matching that seed's cluster 0 (the CSV and counts keep
                          the clusters as fitted)
"""

import os

## the training logs hold JAX arrays; reading them needs no GPU
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse
import csv
import glob
import pickle
import sys

import gemmi
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Patch
from run_options import MIXTURE
from scipy.spatial.transform import Rotation

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True, choices=["kaib", "rfah"])
parser.add_argument("--seeds", type=int, nargs="*", default=list(range(10)))
parser.add_argument(
    "--groups",
    nargs="*",
    default=[],
    help='groups of seeds for the figure, e.g. "2 3" "4 5 7 9": rows in this order, with a'
    " gap between groups (default: --seeds in order, no gaps)",
)
parser.add_argument(
    "--align_to",
    type=int,
    help="relabel each seed's components so that its Δ ranking agrees with this"
    " seed's (cluster 0 of every seed is then the end matching this seed's cluster 0)",
)
parser.add_argument("--cutoff", type=float, default=3.0, help="RMSD cutoff (A)")
parser.add_argument("--small_n", type=int, default=250, help="'small n' is n <= this")
parser.add_argument(
    "--flips",
    help="a table of seed and flip columns (37_orient_by_family.py) giving the"
    " relabelling of every seed's components; overrides --align_to",
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()

name = args.name
run = MIXTURE.dir_name(args)
with open("./script/conf.yaml") as f:
    config = yaml.safe_load(f)
refs = config["ref_structure"][name]
STATE = {"2QKE": "GS", "5JYT": "FS", "2LCL": "Active", "5OND": "Autoinhibited"}
COLORS = {
    "GS": "tab:blue",
    "FS": "tab:orange",
    "Active": "tab:blue",
    "Autoinhibited": "tab:orange",
    "Transient": "tab:green",
    "other": "0.85",
}
SIZES = {"kaib": range(25, 2001, 25), "rfah": range(25, 1001, 25)}[name]
DISPLAY = {"kaib": "KaiB", "rfah": "RfaH"}


def alignment_flips(run, align_to):
    """Per seed, 1 if its components are to be swapped so that its Δ ranking agrees
    with that of seed align_to (positive Spearman correlation), else 0; from
    output/<run>/phylogeny/delta_by_seed.tsv of 12_tree_stats.py."""
    from scipy.stats import spearmanr

    with open(f"./output/{run}/phylogeny/delta_by_seed.tsv") as f:
        header = f.readline().rstrip("\n").split("\t")
        vals = np.array(
            [[float(x) for x in ln.split("\t")[1:]] for ln in f if ln.strip()]
        )
    seeds = [int(h.replace("delta_seed", "")) for h in header[1:]]
    ref = vals[1:, seeds.index(align_to)]
    return {s: int(spearmanr(vals[1:, i], ref)[0] < 0) for i, s in enumerate(seeds)}


def ca_and_plddt(path, start=None, end=None):
    """CA coordinates and B factors (pLDDT for predictions) of residues start <= n < end."""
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


## references: (state, list of CA coordinate sets, window start, window end)
references = []
for key in ("ref0", "ref1"):
    r = refs[key]
    xyz, _ = ca_and_plddt(f"./data/{r['pdb_id']}.cif", r["start_seqid"], r["end_seqid"])
    references.append(
        (STATE[r["pdb_id"].upper()], [xyz], r["start_seqid"], r["end_seqid"])
    )
if name == "rfah":
    s, e = refs["ref1"]["start_seqid"], refs["ref1"]["end_seqid"]
    models = [
        ca_and_plddt(f"./data/intermediate_state_{k}.pdb", s, e)[0] for k in (1, 2)
    ]
    references.append(("Transient", models, s, e))
states = [r[0] for r in references]

out_dir = f"./output/{run}/seed_summary"
os.makedirs(out_dir, exist_ok=True)

rows = []
for seed in args.seeds:
    for msa in ("natural", "simulated"):
        folder = f"./output/{run}/seed_{seed}/fold/{msa}/structures"
        if not os.path.isdir(folder):
            print(f"seed {seed} {msa}: no predictions, skipped", file=sys.stderr)
            continue
        for n in SIZES:
            for k in (0, 1):
                hits = glob.glob(
                    f"{folder}/size_{n}_{k}/size_{n}_{k}_unrelaxed_rank_001_*.pdb"
                )
                if not hits:
                    continue
                pred, plddt = ca_and_plddt(hits[0])
                rm = {}
                for st, ref_models, s, e in references:
                    rm[st] = min(rmsd(pred[s - 1 : e - 1], m) for m in ref_models)
                best = min(rm, key=rm.get)
                label = best if rm[best] < args.cutoff else "other"
                s, e = next((r[2], r[3]) for r in references if r[0] == best)
                rows.append(
                    {
                        "seed": seed,
                        "msa": msa,
                        "cluster": k,
                        "n": n,
                        **{f"rmsd_{st}": round(rm[st], 3) for st in states},
                        "plddt": round(float(plddt[s - 1 : e - 1].mean()), 2),
                        "state": label,
                    }
                )
    print(f"seed {seed}: done", flush=True)

with open(f"{out_dir}/af2_{name}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

## validation log-likelihood rank and mixture weight of each seed; the logs are
## arrays indexed by seed
with open(f"./output/{run}/ll_logs.pkl", "rb") as f:
    ll = pickle.load(f)
V = np.asarray(ll["ll_val_log"])
A = np.asarray(ll["alphas_log"])
vmax = {s: float(V[s].max()) for s in range(V.shape[0])}
rank = {s: i + 1 for i, s in enumerate(sorted(vmax, key=lambda s: -vmax[s]))}
alpha = {s: float(A[s][int(np.argmax(V[s])), 0]) for s in vmax}

lines = [
    (
        f"AF2 outcome per seed for {name}: top-ranked prediction labelled with the "
        f"closest reference if its CA RMSD < {args.cutoff} A, else 'other'. Counts "
        f"are numbers of sizes n; 'small n' is n <= {args.small_n}; 'low' counts "
        "those with pLDDT < 70."
    ),
    "",
]
for msa in ("natural", "simulated"):
    lines.append(f"== {msa} MSA")
    for seed in args.seeds:
        sel = [r for r in rows if r["seed"] == seed and r["msa"] == msa]
        if not sel:
            continue
        lines.append(
            f"seed {seed}  (val-LL rank {rank[seed]}/{len(vmax)}, max "
            f"{vmax[seed]:.2f}; alpha_0 {alpha[seed]:.2f})"
        )
        for k in (0, 1):
            ck = [r for r in sel if r["cluster"] == k]
            small = [r for r in ck if r["n"] <= args.small_n]
            cnt = {st: sum(r["state"] == st for r in ck) for st in states + ["other"]}
            low = {
                st: sum(r["state"] == st and r["plddt"] < 70 for r in ck) for st in cnt
            }
            scnt = {st: sum(r["state"] == st for r in small) for st in cnt}
            lines.append(
                f"  cluster {k}: all n: "
                + ", ".join(f"{st} {cnt[st]} (low {low[st]})" for st in cnt)
                + " | small n: "
                + ", ".join(f"{st} {scnt[st]}" for st in scnt if scnt[st])
            )
    lines.append("")
with open(f"{out_dir}/af2_{name}_counts.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))

have = {r["seed"] for r in rows}
groups = [[int(x) for x in g.split()] for g in args.groups] or [list(args.seeds)]
groups = [[s for s in g if s in have] for g in groups]
seeds_done = [s for g in groups for s in g]
## vertical position of each seed: 2.15 per seed, plus 0.45 between groups
base = {}
offset = 0.0
for g in groups:
    for s in g:
        base[s] = offset
        offset += 2.15
    offset += 0.45
offset -= 0.45
def read_flips(path):
    """Per seed, 1 if its components are to be swapped, from a seed/flip table."""
    import pandas as pd

    t = pd.read_csv(path, sep="\t")
    return dict(zip(t["seed"].astype(int), t["flip"].astype(int)))


flip = (
    read_flips(args.flips)
    if args.flips
    else alignment_flips(run, args.align_to) if args.align_to is not None else {}
)
fig, axes = plt.subplots(1, 2, figsize=(14, 0.46 * offset + 1.4), sharey=True)
for ax, msa in zip(axes, ("natural", "simulated")):
    yt, yl = [], []
    for i, seed in enumerate(seeds_done):
        for k in (0, 1):
            y = base[seed] + k
            for r in rows:
                raw = k ^ flip.get(seed, 0)  ## the cluster as fitted
                if r["seed"] != seed or r["msa"] != msa or r["cluster"] != raw:
                    continue
                ax.add_patch(
                    plt.Rectangle(
                        (r["n"] - 12.5, y - 0.45),
                        25,
                        0.9,
                        color=COLORS[r["state"]],
                        alpha=1.0 if r["plddt"] >= 70 else 0.4,
                        lw=0,
                    )
                )
            yt.append(y)
            yl.append(f"seed {seed}, cluster {k}")
    ax.set_xlim(0, max(SIZES) + 12.5)
    ax.set_ylim(offset - 0.65, -0.55)
    ax.set_yticks(yt, yl, fontsize=16)
    ax.set_xlabel("cluster size n")
    ax.set_title(f"{DISPLAY[name]}: {msa} MSA")
handles = [Patch(color=COLORS[st], label=st) for st in states + ["other"]]
handles.append(Patch(color="0.5", alpha=0.4, label="pLDDT < 70 (lighter)"))
fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
fig.tight_layout(rect=(0, 0.05, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(f"{out_dir}/af2_{name}.{ext}", dpi=200)
print(f"Saved {out_dir}/af2_{name}.{{csv,png,pdf}} and af2_{name}_counts.txt")
