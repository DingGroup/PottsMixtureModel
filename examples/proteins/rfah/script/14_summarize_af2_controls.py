"""AF2 predictions of the control sub-MSAs (step 13) next to those of the Δ cluster.

Labels the top-ranked prediction of every control sub-MSA of a seed with its closest
reference, if its CA RMSD is below --cutoff, else "other", exactly as
10_summarize_seeds_af2.py labels the predictions of the Δ clusters, and compares the
arms at each size n with the natural Δ cluster of the same side:

  delta               the Δ cluster of size n (step 06, from af2_<name>.csv of step 10)
  ident_top           the n sequences most identical to the query
  matched<side>       identity-matched to the Δ cluster, several draws per n
  clade50_<side>      matched by 50%-identity clade, several draws per n
  random              random sets of the whole MSA, several draws per n
  covmatched<side>    matched in gap pattern over the C-terminal window of step 13,
                      several draws per n

Writes output/<run>/seed_<seed>/fold/controls/af2_controls_side<side>.csv (one row
per prediction) and af2_controls_side<side>.png (fraction of predictions in each state, and mean
pLDDT, against n), and prints the table.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import argparse
import csv
import glob

import gemmi
import matplotlib.pyplot as plt
import numpy as np
import yaml
from run_options import MIXTURE
from scipy.spatial.transform import Rotation

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True, choices=["kaib", "rfah"])
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--side", type=int, required=True, choices=[0, 1])
parser.add_argument("--cutoff", type=float, default=3.0, help="RMSD cutoff (A)")
parser.add_argument(
    "--set",
    default="controls",
    choices=["controls", "family"],
    help="the sub-MSAs of 13_write_control_msas.py (fold/controls) or of"
    " 30_family_controls.py (fold/family; the random sets of fold/controls are added"
    " from af2_controls_side<side>.csv); writes af2_<set>_side<side>.*",
)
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
        (STATE[r["pdb_id"].upper()], [xyz], r["start_seqid"], r["end_seqid"])
    )
if args.name == "rfah":
    s, e = refs["ref1"]["start_seqid"], refs["ref1"]["end_seqid"]
    models = [
        ca_and_plddt(f"./data/intermediate_state_{k}.pdb", s, e)[0] for k in (1, 2)
    ]
    references.append(("Transient", models, s, e))
states = [r[0] for r in references]


def label(path):
    pred, plddt = ca_and_plddt(path)
    rm = {
        st: min(rmsd(pred[s - 1 : e - 1], m) for m in ms) for st, ms, s, e in references
    }
    best = min(rm, key=rm.get)
    s, e = next((r[2], r[3]) for r in references if r[0] == best)
    return (
        best if rm[best] < args.cutoff else "other",
        rm,
        float(plddt[s - 1 : e - 1].mean()),
    )


base = f"./output/{run}/seed_{args.seed}/fold/{args.set}"
rows = []
with open(f"{base}/{args.set}.tsv") as f:
    header = f.readline().rstrip("\n").split("\t")
    for ln in f:
        m = dict(zip(header, ln.rstrip("\n").split("\t")))
        hits = glob.glob(f"{base}/structures/{m['file']}/*_unrelaxed_rank_001_*.pdb")
        if not hits:
            print(f"no prediction for {m['file']}", flush=True)
            continue
        st, rm, pl = label(hits[0])
        rows.append(
            {
                "arm": m["arm"],
                "n": int(m["n"]),
                "draw": int(m["draw"]),
                "mean_identity": float(m.get("mean_identity", "nan")),
                **{f"rmsd_{k}": round(v, 3) for k, v in rm.items()},
                "plddt": round(pl, 2),
                "state": st,
            }
        )

## the Δ cluster of the same side, from step 10
with open(f"./output/{run}/seed_summary/af2_{args.name}.csv") as f:
    for r in csv.DictReader(f):
        if (
            int(r["seed"]) == args.seed
            and r["msa"] == "natural"
            and int(r["cluster"]) == args.side
        ):
            rows.append(
                {
                    "arm": "delta",
                    "n": int(r["n"]),
                    "draw": 0,
                    "mean_identity": float("nan"),
                    **{f"rmsd_{k}": float(r[f"rmsd_{k}"]) for k in states},
                    "plddt": float(r["plddt"]),
                    "state": r["state"],
                }
            )

if args.set == "family":
    with open(f"{base}/../controls/af2_controls_side{args.side}.csv") as f:
        for r in csv.DictReader(f):
            if r["arm"] == "random":
                rows.append(
                    {
                        k: (
                            int(v)
                            if k in ("n", "draw")
                            else v
                            if k in ("state", "arm")
                            else float(v)
                        )
                        for k, v in r.items()
                    }
                )

stem = f"{base}/af2_{args.set}_side{args.side}"
with open(f"{stem}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

side = args.side
arms_all = [
    "delta",
    "ident_top",
    f"matched{side}",
    f"clade62_{side}",
    f"clade50_{side}",
    f"covmatched{side}",
    "delta_nusg",
    "delta_nonusg",
    "fam_matched",
    "nusg_random",
    "rfah_random",
    "random",
]
arms = [a for a in arms_all if any(r["arm"] == a for r in rows)]
draw_sizes = sorted(
    {r["n"] for r in rows if r["arm"] in (f"matched{side}", "fam_matched", "random")}
)
print(
    f"{args.name} seed {args.seed}, side {side}: fraction of predictions in each state "
    f"(RMSD < {args.cutoff} A), mean pLDDT in brackets"
)
print("n      " + "".join(f"{a:>34}" for a in arms))
for n in draw_sizes:
    cells = []
    for a in arms:
        sel = [r for r in rows if r["arm"] == a and r["n"] == n]
        frac = {st: np.mean([r["state"] == st for r in sel]) for st in states}
        txt = " ".join(f"{st} {frac[st]:.1f}" for st in states)
        cells.append(f"{txt} [{np.mean([r['plddt'] for r in sel]):.0f}] (k={len(sel)})")
    print(f"{n:<6} " + "".join(f"{c:>34}" for c in cells))

## most-identical sets at every size, next to the Δ cluster
print("\nn: delta | ident_top   (state/pLDDT), every size")
for n in sorted({r["n"] for r in rows if r["arm"] == "ident_top"}):
    d = [r for r in rows if r["arm"] == "delta" and r["n"] == n]
    t = [r for r in rows if r["arm"] == "ident_top" and r["n"] == n]
    if d and t:
        print(
            f"{n:<5} {d[0]['state']}/{d[0]['plddt']:.0f} | {t[0]['state']}/{t[0]['plddt']:.0f}"
        )

colors = {"delta": "black", "ident_top": "tab:purple"}
colors[f"matched{side}"] = "tab:blue"
colors[f"clade50_{side}"] = "tab:green"
colors[f"covmatched{side}"] = "tab:cyan"
colors["random"] = "0.5"
colors[f"clade62_{side}"] = "tab:orange"
colors.update(
    delta_nusg="tab:green",
    delta_nonusg="tab:red",
    fam_matched="tab:blue",
    nusg_random="tab:cyan",
    rfah_random="tab:pink",
)
fig, axes = plt.subplots(1, len(states) + 1, figsize=(5 * (len(states) + 1), 4))
for a in arms:
    ns = sorted({r["n"] for r in rows if r["arm"] == a})
    for ax, st in zip(axes, states):
        y = [
            np.mean([r["state"] == st for r in rows if r["arm"] == a and r["n"] == n])
            for n in ns
        ]
        ax.plot(ns, y, "o-", ms=3, color=colors[a], label=a)
    y = [
        np.mean([r["plddt"] for r in rows if r["arm"] == a and r["n"] == n]) for n in ns
    ]
    axes[-1].plot(ns, y, "o-", ms=3, color=colors[a], label=a)
for ax, st in zip(axes, states):
    ax.set_title(f"fraction {st}")
    ax.set_ylim(-0.05, 1.05)
axes[-1].set_title("mean pLDDT")
for ax in axes:
    ax.set_xlabel("n")
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{stem}.png", dpi=150)
print(f"Saved {stem}.{{csv,png}}")
