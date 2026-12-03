import argparse
import csv
import glob
import os

import gemmi
import matplotlib.pyplot as plt
import numpy as np
import yaml
from run_options import MIXTURE
from scipy.spatial.transform import Rotation

## shared style file at examples/presentation.mplstyle
plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)

parser = argparse.ArgumentParser()
parser.add_argument("--name", type=str, required=True)
parser.add_argument(
    "--seed",
    type=int,
    help="random seed of the PottsMix run; default: best seed by validation log-likelihood",
)
parser.add_argument(
    "--fold_dir",
    help="directory holding fold/{natural,simulated}/structures to plot instead of"
    " those of --seed (e.g. output/<run>/independent_site_train/opt_1); the plot is"
    " written there",
)
parser.add_argument(
    "--grid",
    action="store_true",
    help="lay the four plots out 2 x 2 (rows: natural, sampled MSA; columns: cluster 0,"
    " cluster 1) and write rmsd_vs_size_grid.*",
)
parser.add_argument(
    "--cluster0",
    action="store_true",
    help="only cluster 0, natural above sampled MSA; writes rmsd_vs_size_cluster0.*",
)
parser.add_argument(
    "--compare",
    help="with --cluster0: af2_summary.csv of 24_summarize_independent_site_af2.py, whose"
    " Potts pLDDT (model --compare_model, cluster 0) is drawn next to the pLDDT of the"
    " folds plotted",
)
parser.add_argument("--compare_model", default="potts_3")
parser.add_argument(
    "--width", type=float, default=7.2, help="with --cluster0: figure width (inches)"
)
parser.add_argument(
    "--height", type=float, default=6.19, help="with --cluster0: figure height (inches)"
)
parser.add_argument(
    "--label", default="IS mixture", help="the model of the folds plotted"
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()

name = args.name
seed = args.seed
dir_name = MIXTURE.dir_name(args)

## default to the best seed by validation log-likelihood, selected by
## 04_evaluate_pottsmix.py
if seed is None:
    with open(f"./output/{dir_name}/best_seed_and_step.yaml") as f:
        seed = int(yaml.safe_load(f)["best_seed"])
base_dir = args.fold_dir or f"./output/{dir_name}/seed_{seed}"
pred_dir = f"{base_dir}/fold/natural/structures"
sim_pred_dir = f"{base_dir}/fold/simulated/structures"

with open("./script/conf.yaml") as f:
    config = yaml.safe_load(f)

state_label = {
    "2qke": "GS",
    "5jyt": "FS",
    "2lcl": "Active",
    "5ond": "Autoinhibited",
}

pdb_id_0 = config["ref_structure"][name]["ref0"]["pdb_id"]
start_0 = config["ref_structure"][name]["ref0"]["start_seqid"]
end_0 = config["ref_structure"][name]["ref0"]["end_seqid"]

pdb_id_1 = config["ref_structure"][name]["ref1"]["pdb_id"]
start_1 = config["ref_structure"][name]["ref1"]["start_seqid"]
end_1 = config["ref_structure"][name]["ref1"]["end_seqid"]


def get_ca_xyz(chain, start_seqid=None, end_seqid=None):
    coords = []
    for res in chain:
        if start_seqid is not None and res.seqid.num < start_seqid:
            continue
        if end_seqid is not None and res.seqid.num >= end_seqid:
            continue
        ca = res.find_atom("CA", "\0")
        if ca:
            coords.append((ca.pos.x, ca.pos.y, ca.pos.z))
    return np.array(coords)


def get_ca_plddt(chain, start_seqid=None, end_seqid=None):
    vals = []
    for res in chain:
        if start_seqid is not None and res.seqid.num < start_seqid:
            continue
        if end_seqid is not None and res.seqid.num >= end_seqid:
            continue
        ca = res.find_atom("CA", "\0")
        if ca:
            vals.append(ca.b_iso)
    return np.array(vals)


def rmsd(coords1, coords2):
    c1 = coords1 - coords1.mean(axis=0)
    c2 = coords2 - coords2.mean(axis=0)
    rot, _ = Rotation.align_vectors(c1, c2)
    c2r = rot.apply(c2)
    diff = c1 - c2r
    return np.sqrt(np.mean(np.sum(diff**2, axis=1)))


sizes_by_name = {
    "kaib": range(25, 2001, 25),
    "rfah": range(25, 1001, 25),
}
sizes = sizes_by_name[name]


def collect_rmsd_plddt(folder):
    r0_ref0, r0_ref1, p0 = [], [], []
    r1_ref0, r1_ref1, p1 = [], [], []
    vsizes = []
    for n in sizes:
        ## size_{n}_0 holds the most component-0-like sequences and size_{n}_1 the most
        ## component-1-like ones (see 06_generate_msa.py); use ColabFold's top-ranked model
        hits0 = glob.glob(
            f"{folder}/size_{n}_0/size_{n}_0_unrelaxed_rank_001_*.pdb",
        )
        hits1 = glob.glob(
            f"{folder}/size_{n}_1/size_{n}_1_unrelaxed_rank_001_*.pdb",
        )

        if len(hits0) == 0 and len(hits1) == 0:
            assert False, f"No predictions found for size {n} in folder {folder}"

        if not hits0 or not hits1:
            continue

        chain0 = gemmi.read_structure(hits0[0])[0][0]
        pred0_all = get_ca_xyz(chain0)
        plddt0_all = get_ca_plddt(chain0)

        chain1 = gemmi.read_structure(hits1[0])[0][0]
        pred1_all = get_ca_xyz(chain1)
        plddt1_all = get_ca_plddt(chain1)

        r0_ref0.append(rmsd(pred0_all[start_0 - 1 : end_0 - 1], ref0))
        r0_ref1.append(rmsd(pred0_all[start_1 - 1 : end_1 - 1], ref1))
        p0.append(plddt0_all[start_0 - 1 : end_0 - 1].mean())

        r1_ref0.append(rmsd(pred1_all[start_0 - 1 : end_0 - 1], ref0))
        r1_ref1.append(rmsd(pred1_all[start_1 - 1 : end_1 - 1], ref1))
        p1.append(plddt1_all[start_1 - 1 : end_1 - 1].mean())

        vsizes.append(n)

    return (
        np.array(vsizes),
        np.array(r0_ref0),
        np.array(r0_ref1),
        np.array(p0),
        np.array(r1_ref0),
        np.array(r1_ref1),
        np.array(p1),
    )


# Load reference Cα coordinates
ref0 = get_ca_xyz(gemmi.read_structure(f"./data/{pdb_id_0}.cif")[0][0], start_0, end_0)
ref1 = get_ca_xyz(gemmi.read_structure(f"./data/{pdb_id_1}.cif")[0][0], start_1, end_1)

valid_sizes, rmsd0_ref0, rmsd0_ref1, plddt0, rmsd1_ref0, rmsd1_ref1, plddt1 = (
    collect_rmsd_plddt(pred_dir)
)
(
    sim_sizes,
    sim_rmsd0_ref0,
    sim_rmsd0_ref1,
    sim_plddt0,
    sim_rmsd1_ref0,
    sim_rmsd1_ref1,
    sim_plddt1,
) = collect_rmsd_plddt(sim_pred_dir)


all_rmsds = np.concatenate(
    [
        rmsd0_ref0,
        rmsd0_ref1,
        rmsd1_ref0,
        rmsd1_ref1,
        sim_rmsd0_ref0,
        sim_rmsd0_ref1,
        sim_rmsd1_ref0,
        sim_rmsd1_ref1,
    ]
)
rmsd_min = all_rmsds.min()
rmsd_max = all_rmsds.max()
if name == "kaib":
    ## a fixed range with room above the RMSD lines (about 8-9 A at most sizes) for
    ## the legends
    rmsd_ylim = (0, 12)
    if rmsd_max > rmsd_ylim[1]:
        print(
            f"RMSDs up to {rmsd_max:.1f} A lie above the plotted range "
            f"0-{rmsd_ylim[1]} A",
            flush=True,
        )
elif name == "rfah":
    rmsd_pad = (rmsd_max - rmsd_min) * 0.2
    rmsd_ylim = (0, rmsd_max + rmsd_pad)
rmsd_ticks = np.arange(0, rmsd_ylim[1] + 2, 2)

if args.cluster0:
    ## at the size of the other panels of the controls figure (16_plot_controls.py
    ## --scale 0.72)
    fig, pair = plt.subplots(
        2, 1, figsize=(args.width, args.height), gridspec_kw={"hspace": 0.45}
    )
    ## cluster 1 is drawn on axes that are not saved
    _, spare = plt.subplots(1, 2)
    axes = [pair[0], spare[0], pair[1], spare[1]]
    plt.figure(fig.number)
elif args.grid:
    fig, grid = plt.subplots(
        2, 2, figsize=(13, 8), gridspec_kw={"hspace": 0.55, "wspace": 0.55}
    )
    ## in the order of the four plot_panel calls below
    axes = [grid[0, 0], grid[0, 1], grid[1, 0], grid[1, 1]]
else:
    fig, axes = plt.subplots(4, 1, figsize=(8, 16), gridspec_kw={"hspace": 0.55})


## with --compare, the pLDDT of the cluster 0 folds of another model, per MSA
compare = {}
if args.compare:
    with open(args.compare) as f:
        for r in csv.DictReader(f):
            if r["model"] == args.compare_model and r["cluster"] == "0":
                compare.setdefault(r["msa"], []).append(
                    (int(r["n"]), float(r["plddt"]))
                )
    compare = {k: np.array(sorted(v)) for k, v in compare.items()}


twins = {}


def plot_panel(ax, sizes, rmsd_r0, rmsd_r1, plddt, msa=None):
    if args.cluster0:
        ## RMSD to each state, and the pLDDT of these folds and, with --compare, of
        ## those of the other model on the right axis
        ax.plot(sizes, rmsd_r0, "-", color="tab:blue", label="GS", alpha=0.7)
        ax.plot(sizes, rmsd_r1, "-", color="tab:orange", label="FS", alpha=0.7)
        ax.axhline(2.0, color="gray", linestyle="--", linewidth=2)
        ax.set_ylabel("RMSD (Å)")
        ax.set_ylim(rmsd_ylim)
        ax.set_yticks(rmsd_ticks)
        ax.set_xlim(-100, sizes.max() + 100)
        ax2 = ax.twinx()
        ax2.plot(
            sizes,
            plddt,
            "-",
            color="black",
            lw=2,
            alpha=0.8,
            label=f"pLDDT ({args.label.split()[0]})",
        )
        if msa in compare:
            n, pl = compare[msa].T
            ax2.plot(
                n,
                pl,
                "--",
                color="0.5",
                lw=2,
                alpha=0.9,
                label="pLDDT (Potts)",
            )
        ax2.axhline(70, color="gray", linestyle=":", linewidth=2)
        ax2.set_ylabel("pLDDT")
        ax2.set_ylim(45, 108)
        ax2.set_yticks(np.arange(50, 106, 10))
        ## the legends as in Figure 3g,h: the RMSD upper left, the pLDDT upper right
        ## in the upper (natural MSA) plot only; the lower one has the same lines
        if msa == "natural":
            ax.legend(fontsize=12, loc="upper left", ncol=2)
            ax2.legend(fontsize=12, loc="upper right", ncol=2)
        twins[id(ax)] = ax2
        return
    ax2 = ax.twinx()

    (l1,) = ax.plot(
        sizes,
        rmsd_r0,
        "-",
        color="tab:blue",
        label=state_label[pdb_id_0.lower()],
        alpha=0.7,
    )
    (l2,) = ax.plot(
        sizes,
        rmsd_r1,
        "-",
        color="tab:orange",
        label=state_label[pdb_id_1.lower()],
        alpha=0.7,
    )
    (l3,) = ax2.plot(sizes, plddt, "-", color="black", label="pLDDT", alpha=0.7)

    ax.axhline(2.0, color="gray", linestyle="--", linewidth=2)
    ax2.axhline(70, color="gray", linestyle=":", linewidth=2)

    ax.set_ylabel("RMSD (Å)")
    ax.set_ylim(rmsd_ylim)
    ax.set_yticks(rmsd_ticks)
    ax2.set_ylabel("pLDDT", color="black")
    ax2.tick_params(axis="y", labelcolor="black")
    if name == "kaib":
        ax2.set_ylim(45, 108)
        ax2.set_yticks(np.arange(50, 106, 10))
    elif name == "rfah":
        ax2.set_ylim(35, 108)
        ax2.set_yticks(np.arange(40, 106, 10))

    ax.set_xlim(-100, sizes.max() + 100)

    ax.set_xlabel("MSA size")
    ax.legend(
        [l1, l2],
        [l1.get_label(), l2.get_label()],
        fontsize=14,
        loc="upper left",
        ncol=3,
    )
    ax2.legend([l3], [l3.get_label()], fontsize=14, loc="upper right", ncol=3)


## top to bottom: predictions from the real sub-MSAs enriched in component 0 and
## in component 1, then from the simulated sub-MSAs enriched in component 0 and in
## component 1
plot_panel(axes[0], valid_sizes, rmsd0_ref0, rmsd0_ref1, plddt0, "natural")
plot_panel(axes[1], valid_sizes, rmsd1_ref0, rmsd1_ref1, plddt1)
plot_panel(axes[2], sim_sizes, sim_rmsd0_ref0, sim_rmsd0_ref1, sim_plddt0, "simulated")
plot_panel(axes[3], sim_sizes, sim_rmsd1_ref0, sim_rmsd1_ref1, sim_plddt1)

out_prefix = f"{base_dir}/rmsd_vs_size"
if args.cluster0:
    ## natural above sampled, the x label on the lower plot only
    for ax, title in zip(pair, ("Natural MSA", "Sampled MSA")):
        ax.set_title(title, fontsize=17)
        ax.set_xlabel("Cluster size $n$" if ax is pair[1] else "")
    out_prefix += "_cluster0"
elif args.grid:
    for ax, title in zip(
        axes,
        (
            "Natural MSA, cluster 0",
            "Natural MSA, cluster 1",
            "Sampled MSA, cluster 0",
            "Sampled MSA, cluster 1",
        ),
    ):
        ax.set_title(title, fontsize=17)
        ax.set_xlabel("Cluster size $n$")
    out_prefix += "_grid"
fig.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{out_prefix}.pdf", bbox_inches="tight")
fig.savefig(f"{out_prefix}.eps", bbox_inches="tight")
print(f"Saved to {out_prefix}.png/.pdf")
