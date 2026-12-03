"""RMSD and pLDDT of the RfaH ColabFold predictions vs sub-MSA size, including the
intermediate state.

Same as ``08_plot_rmsd.py`` with a third reference: the RfaH intermediate state, given
as two models of two different folds of the CTD (``data/intermediate_state_1.pdb`` and
``intermediate_state_2.pdb``). The intermediate RMSD of a prediction is the smaller of
its RMSDs to the two models.
"""

import argparse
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
parser.add_argument(
    "--seed",
    type=int,
    help="random seed of the PottsMix run; default: best seed by validation log-likelihood",
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()

name = "rfah"
seed = args.seed
dir_name = MIXTURE.dir_name(args)

## default to the best seed by validation log-likelihood, selected by
## 04_evaluate_pottsmix.py
if seed is None:
    with open(f"./output/{dir_name}/best_seed_and_step.yaml") as f:
        seed = int(yaml.safe_load(f)["best_seed"])
pred_dir = f"./output/{dir_name}/seed_{seed}/fold/natural/structures"
sim_pred_dir = f"./output/{dir_name}/seed_{seed}/fold/simulated/structures"

with open("./script/conf.yaml") as f:
    config = yaml.safe_load(f)

state_label = {"2lcl": "Active", "5ond": "Autoinhibited"}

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


sizes = range(25, 1001, 25)


def collect_rmsd_plddt(folder):
    r0_ref0, r0_ref1, r0_ref2, p0 = [], [], [], []
    r1_ref0, r1_ref1, r1_ref2, p1 = [], [], [], []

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
        r0_ref2.append(min(rmsd(pred0_all[start_1 - 1 : end_1 - 1], r) for r in ref2))
        p0.append(plddt0_all[start_0 - 1 : end_0 - 1].mean())

        r1_ref0.append(rmsd(pred1_all[start_0 - 1 : end_0 - 1], ref0))
        r1_ref1.append(rmsd(pred1_all[start_1 - 1 : end_1 - 1], ref1))
        r1_ref2.append(min(rmsd(pred1_all[start_1 - 1 : end_1 - 1], r) for r in ref2))
        p1.append(plddt1_all[start_1 - 1 : end_1 - 1].mean())

        vsizes.append(n)

    return (
        np.array(vsizes),
        np.array(r0_ref0),
        np.array(r0_ref1),
        np.array(r0_ref2),
        np.array(p0),
        np.array(r1_ref0),
        np.array(r1_ref1),
        np.array(r1_ref2),
        np.array(p1),
    )


# Load reference Cα coordinates
ref0 = get_ca_xyz(gemmi.read_structure(f"./data/{pdb_id_0}.cif")[0][0], start_0, end_0)
ref1 = get_ca_xyz(gemmi.read_structure(f"./data/{pdb_id_1}.cif")[0][0], start_1, end_1)
ref2 = [
    get_ca_xyz(
        gemmi.read_structure(f"./data/intermediate_state_{k}.pdb")[0][0], start_1, end_1
    )
    for k in (1, 2)
]


(
    valid_sizes,
    rmsd0_ref0,
    rmsd0_ref1,
    rmsd0_ref2,
    plddt0,
    rmsd1_ref0,
    rmsd1_ref1,
    rmsd1_ref2,
    plddt1,
) = collect_rmsd_plddt(pred_dir)
(
    sim_sizes,
    sim_rmsd0_ref0,
    sim_rmsd0_ref1,
    sim_rmsd0_ref2,
    sim_plddt0,
    sim_rmsd1_ref0,
    sim_rmsd1_ref1,
    sim_rmsd1_ref2,
    sim_plddt1,
) = collect_rmsd_plddt(sim_pred_dir)


all_rmsds = np.concatenate(
    [
        rmsd0_ref0,
        rmsd0_ref1,
        rmsd0_ref2,
        rmsd1_ref0,
        rmsd1_ref1,
        rmsd1_ref2,
        sim_rmsd0_ref0,
        sim_rmsd0_ref1,
        sim_rmsd0_ref2,
        sim_rmsd1_ref0,
        sim_rmsd1_ref1,
        sim_rmsd1_ref2,
    ]
)
rmsd_min = all_rmsds.min()
rmsd_max = all_rmsds.max()
rmsd_pad = (rmsd_max - rmsd_min) * 0.2
rmsd_ylim = (0, rmsd_max + rmsd_pad)
rmsd_ticks = np.arange(0, rmsd_ylim[1] + 2, 2)

fig, axes = plt.subplots(4, 1, figsize=(8, 16), gridspec_kw={"hspace": 0.55})


def plot_panel(ax, sizes, rmsd_r0, rmsd_r1, rmsd_r2, plddt):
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
    (l3,) = ax.plot(
        sizes,
        rmsd_r2,
        "-",
        color="tab:green",
        label="Intermediate",
        alpha=0.7,
    )
    (l4,) = ax2.plot(sizes, plddt, "-", color="black", label="pLDDT", alpha=0.7)

    ax.axhline(2.0, color="gray", linestyle="--", linewidth=2)
    ax2.axhline(70, color="gray", linestyle=":", linewidth=2)

    ax.set_ylabel("RMSD (Å)")
    ax.set_ylim(rmsd_ylim)
    ax.set_yticks(rmsd_ticks)
    ax2.set_ylabel("pLDDT", color="black")
    ax2.tick_params(axis="y", labelcolor="black")
    ax2.set_ylim(35, 108)
    ax2.set_yticks(np.arange(40, 106, 10))

    ax.set_xlim(-100, sizes.max() + 100)

    ax.set_xlabel("MSA size")
    ax.legend(
        [l1, l2, l3],
        [l1.get_label(), l2.get_label(), l3.get_label()],
        fontsize=11,
        loc="upper left",
        ncol=3,
    )
    ax2.legend([l4], [l4.get_label()], fontsize=11, loc="upper right", ncol=3)


## top to bottom: predictions from the real sub-MSAs enriched in component 0 and
## in component 1, then from the simulated sub-MSAs enriched in component 0 and in
## component 1
plot_panel(axes[0], valid_sizes, rmsd0_ref0, rmsd0_ref1, rmsd0_ref2, plddt0)
plot_panel(axes[1], valid_sizes, rmsd1_ref0, rmsd1_ref1, rmsd1_ref2, plddt1)
plot_panel(
    axes[2], sim_sizes, sim_rmsd0_ref0, sim_rmsd0_ref1, sim_rmsd0_ref2, sim_plddt0
)
plot_panel(
    axes[3], sim_sizes, sim_rmsd1_ref0, sim_rmsd1_ref1, sim_rmsd1_ref2, sim_plddt1
)

out_prefix = f"./output/{dir_name}/seed_{seed}/rmsd_vs_size_with_intermediate_state"
plt.savefig(f"{out_prefix}.png", dpi=300, bbox_inches="tight")
plt.savefig(f"{out_prefix}.pdf", bbox_inches="tight")
plt.savefig(f"{out_prefix}.eps", bbox_inches="tight")
print(f"Saved to {out_prefix}.png/.pdf/.eps")
