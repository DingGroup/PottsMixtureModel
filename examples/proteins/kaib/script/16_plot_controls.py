"""Panels of the main-text figure on the identity, lineage and coverage controls.

  controls_msat.{pdf,png,eps}   MSA Transformer precision of the top-L contacts against
                                all the contacts of each reference state (GS left, FS
                                right), against n, for the Δ cluster of --seed and its
                                control sets (step 11): identity-matched, clade-matched
                                at 50% identity, coverage-matched (mean ± sd over
                                draws) and random. With --msat_contacts spec, against
                                the state-specific contacts instead
                                (controls_msat_spec.*); --with_clade62 adds the
                                62%-clade arm
  controls_af2.{pdf,png,eps}    fraction of AF2 predictions in the first reference
                                state against n, for the Δ cluster and its control sets
                                (steps 13-14): identity-matched, clade-matched at 62%
                                and 50% identity and random sets, for --seed, and the
                                identity-matched sets of the near-query seed
                                --contrast_seed at the sizes where matching holds
                                (--contrast_sizes); the Δ cluster (one prediction per
                                size) as a black bar, zeros as thin stubs

into output/<run>/figure_controls/. Needs 11_msat_identity_controls.py,
11_msat_clade_controls.py and 14_summarize_af2_controls.py to have run for --seed, and
14_summarize_af2_controls.py for --contrast_seed.
"""

import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from run_options import MIXTURE

plt.style.use(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../../../presentation.mplstyle"
    )
)

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--seed", type=int, default=3)
parser.add_argument("--side", type=int, default=0)
parser.add_argument(
    "--contrast_seed",
    type=int,
    default=9,
    help="the near-query seed of the second AF2 panel; -1 for no second panel",
)
parser.add_argument("--contrast_side", type=int, default=1)
parser.add_argument("--contrast_sizes", type=int, nargs="*", default=[50, 100])
parser.add_argument("--state", default="GS")
parser.add_argument("--other_state", default="FS")
parser.add_argument("--msat_contacts", choices=["all", "spec"], default="all")
parser.add_argument("--suffix", default="", help="appended to the output file names")
parser.add_argument(
    "--scale",
    type=float,
    default=1.0,
    help="figure size factor; below 1 the text is larger relative to the plots",
)
parser.add_argument(
    "--msat_valid_max",
    type=int,
    help="shade the MSA Transformer sizes above this n, where matching fails",
)
parser.add_argument("--msat_only", action="store_true", help="skip the AF2 panel")
parser.add_argument(
    "--msat_legend_loc",
    default="lower left",
    help="legend position in the GS plot of the compact MSA Transformer panel",
)
parser.add_argument(
    "--af2_sizes",
    type=int,
    nargs="*",
    default=[],
    help="the cluster sizes of the AF2 panel of --seed (default: all)",
)
parser.add_argument(
    "--msat_width",
    type=float,
    default=13,
    help="width of the side-by-side MSA Transformer panel before --scale",
)
parser.add_argument(
    "--af2_only", action="store_true", help="skip the MSA Transformer panel"
)
parser.add_argument(
    "--compact",
    action="store_true",
    help="the layout of the assembled figure (shared legend, short labels) at any"
    " --scale; implied by --scale below 0.9",
)
parser.add_argument(
    "--af2_height",
    type=float,
    default=8.6,
    help="with --stack, height of the AF2 panel before --scale",
)
parser.add_argument(
    "--stack",
    action="store_true",
    help="MSA Transformer panel: GS above FS, not side by side",
)
parser.add_argument(
    "--with_coverage", action="store_true", help="also show the coverage-matched arm"
)
parser.add_argument(
    "--with_clade62", action="store_true", help="also show the 62%%-clade arm"
)
parser.add_argument(
    "--no_clade",
    action="store_true",
    help="leave out the clade-matched arms (both levels) in both panels",
)
parser.add_argument(
    "--with_independent",
    action="store_true",
    help="also show the independent-site mixture (solution --ind_solution of"
    " 22_independent_site_mixture.py in output/<run>/--ind_dir) in both panels",
)
parser.add_argument(
    "--cluster_bands",
    action="store_true",
    help="also show the spread over the subsampled replicates of the Δ cluster and"
    " the independent-site cluster",
)
parser.add_argument(
    "--no_ind_af2",
    action="store_true",
    help="with --with_independent, show the IS mixture in the MSA Transformer panel only",
)
parser.add_argument("--ind_dir", default="independent_site_train")
parser.add_argument(
    "--ind_label",
    default="independent-site mixture",
    help="legend label of the independent-site arm",
)
parser.add_argument("--ind_solution", type=int, default=1)
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)
out = f"./output/{run}/figure_controls"
os.makedirs(out, exist_ok=True)


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


## ---- MSA Transformer: one sub-panel per reference state, over all its contacts
## (as Figure 3) or, with --msat_contacts spec, over the contacts specific to it
base = f"./output/{run}/seed_{args.seed}/identity_baseline"
rows = read(f"{base}/msat_identity_baseline.csv") + [
    r for r in read(f"{base}/msat_clade_baseline.csv") if r["arm"].startswith("clade")
]
s = args.side
arms = [
    (f"delta_{s}", "Δ cluster", "black", "-", "o"),
    (f"matched_{s}", "identity-matched", "C0", "-", "s"),
]
if not args.no_clade:
    if args.with_clade62:
        arms.append((f"clade62_{s}", "clade-matched (62%)", "C1", "--", "^"))
    arms.append((f"clade50_{s}", "clade-matched (50%)", "C2", "-", "v"))
if args.with_coverage:
    arms.append((f"covmatched_{s}", "coverage-matched", "tab:purple", "-", "D"))
arms.append(("random", "random", "0.5", "--", "x"))
what = "contacts" if args.msat_contacts == "all" else "specific contacts"
IND = (args.ind_label, "C4", "-", "D")
if args.with_independent:
    assert args.msat_contacts == "all"
    ## the replicates, against all the contacts of each state; cluster 0 is the end
    ## of cluster 0 of the seed the rankings were aligned to (--seed, side 0)
    reps = read(f"./output/{run}/{args.ind_dir}/msat_replicates.csv")

    def rep_curve(model, state):
        sel = [r for r in reps if r["model"] == model and int(r["cluster"]) == s]
        ns = sorted({int(r["n"]) for r in sel})
        full = np.array(
            [
                next(
                    float(r[state])
                    for r in sel
                    if int(r["n"]) == n and int(r["rep"]) < 0
                )
                for n in ns
            ]
        )
        sd = np.array(
            [
                np.std(
                    [
                        float(r[state])
                        for r in sel
                        if int(r["n"]) == n and int(r["rep"]) >= 0
                    ]
                )
                for n in ns
            ]
        )
        return ns, full, sd


if args.stack:
    ## GS above FS, each as wide as half of the side-by-side version
    fig, axes = plt.subplots(
        2, 1, figsize=(6.5 * args.scale, 9.6 * args.scale), sharex=True
    )
else:
    fig, axes = plt.subplots(
        1, 2, figsize=(args.msat_width * args.scale, 5.5 * args.scale)
    )
for ax, state in zip(axes, (args.state, args.other_state)):
    key = f"{state}_{args.msat_contacts}"
    for arm, label, color, ls, marker in arms:
        sel = [r for r in rows if r["arm"] == arm]
        ns = sorted({int(r["n"]) for r in sel})
        m = np.array(
            [np.mean([float(r[key]) for r in sel if int(r["n"]) == n]) for n in ns]
        )
        sd = np.array(
            [np.std([float(r[key]) for r in sel if int(r["n"]) == n]) for n in ns]
        )
        if arm.startswith("delta"):
            ax.plot(
                ns, m, ls, color=color, marker=marker, lw=3, ms=9, label=label, zorder=5
            )
            if args.with_independent and args.cluster_bands:
                ## the spread over subsampled replicates, about the full cluster
                _, _, rsd = rep_curve(f"potts_{args.seed}", state)
                ax.fill_between(ns, m - rsd, m + rsd, color=color, alpha=0.2, lw=0)
        else:
            ## the random baseline a little heavier, to stay visible under the bands
            heavy = arm == "random"
            ax.plot(
                ns,
                m,
                ls,
                color=color,
                marker=marker,
                lw=2.8 if heavy else 2,
                ms=8 if heavy else 6,
                label=label,
            )
            ax.fill_between(ns, m - sd, m + sd, color=color, alpha=0.25, lw=0)
    if args.with_independent:
        label, color, ls, marker = IND
        ns_i, full, rsd = rep_curve(f"ind_{args.ind_solution}", state)
        ax.plot(ns_i, full, ls, color=color, marker=marker, lw=2, ms=6, label=label)
        if args.cluster_bands:
            ax.fill_between(ns_i, full - rsd, full + rsd, color=color, alpha=0.25, lw=0)
    if args.msat_valid_max is not None:
        ax.axvspan(
            args.msat_valid_max * np.sqrt(2),
            max(ns) * 1.3,
            color="0.9",
            zorder=0,
            lw=0,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns, [f"$2^{{{int(np.log2(n))}}}$" for n in ns])
    if not args.stack or ax is axes[-1]:
        ax.set_xlabel("Cluster size $n$")
    if args.stack:
        ## the state as the title, as panel e has its MSA
        ax.set_ylabel("Precision")
        ax.set_title(f"{state} {what}", fontsize=17)
    else:
        ax.set_ylabel(f"Precision ({state} {what})")
    ax.set_ylim(0, 1)
## the independent-site mixture listed right after the Δ cluster
h, lab = axes[0].get_legend_handles_labels()
if IND[0] in lab:
    i = lab.index(IND[0])
    h.insert(1, h.pop(i))
    lab.insert(1, lab.pop(i))
COMPACT = (
    args.compact or args.scale < 0.9
)  ## for the assembled figure: one legend, shared with panel b
if COMPACT:
    ## in the empty lower part of the GS panel, with the clade arms shortened to fit
    lab = [x.replace("clade-matched", "clade") for x in lab]
    axes[0].legend(
        h,
        lab,
        loc=args.msat_legend_loc,
        ncol=2,
        fontsize=12 if args.stack else 13,
        frameon=False,
        handlelength=1.4,
        columnspacing=0.6,
        handletextpad=0.4,
        borderaxespad=0.3,
        labelspacing=0.3,
    )
    fig.tight_layout()
else:
    axes[0].legend(h, lab, fontsize=12, frameon=False, loc="best")
    fig.tight_layout()
stem = (
    "controls_msat" if args.msat_contacts == "all" else "controls_msat_spec"
) + args.suffix
if not args.af2_only:
    for ext in ("pdf", "png", "eps"):
        fig.savefig(f"{out}/{stem}.{ext}", dpi=300)
    print(f"Saved {out}/{stem}.{{pdf,png,eps}}")

if args.msat_only:
    raise SystemExit

## ---- AF2
panels = [(args.seed, args.side, None, f"seed {args.seed}")]
if args.contrast_seed >= 0:
    panels.append(
        (
            args.contrast_seed,
            args.contrast_side,
            set(args.contrast_sizes),
            f"seed {args.contrast_seed}",
        )
    )
## (arm prefix, the side appended or not, label, colour)
af2_arms = [("matched", True, "identity-matched", "C0")]
if not args.no_clade:
    af2_arms += [
        ("clade62_", True, "clade-matched (62%)", "C1"),
        ("clade50_", True, "clade-matched (50%)", "C2"),
    ]
if args.with_coverage:
    af2_arms.append(("covmatched", True, "coverage-matched", "tab:purple"))
af2_arms.append(("random", False, "random", "0.5"))
tables = {
    seed: read(f"./output/{run}/seed_{seed}/fold/controls/af2_controls_side{side}.csv")
    for seed, side, _, _ in panels
}
if args.with_independent and not args.no_ind_af2:
    ## the independent-site clusters as one more arm of the first panel (one
    ## prediction per size, from 24_summarize_independent_site_af2.py)
    af2_arms.insert(0, ("independent", False, IND[0], IND[1]))
    tables[args.seed] = tables[args.seed] + [
        {"arm": "independent", "n": r["n"], "state": r["state"]}
        for r in read(f"./output/{run}/{args.ind_dir}/af2_summary.csv")
        if r["model"] == f"ind_{args.ind_solution}"
        and r["msa"] == "natural"
        and int(r["cluster"]) == args.side
    ]


def sizes_of(seed, side, valid):
    rows = tables[seed]
    ns = {int(r["n"]) for r in rows if r["arm"].startswith(("matched", "clade"))}
    if valid is None and args.af2_sizes:
        valid = set(args.af2_sizes)
    return sorted(ns if valid is None else ns & valid)


fig, axes = plt.subplots(
    1,
    len(panels),
    ## with --stack, as tall as the stacked panels of the controls figure
    figsize=(6.5 * args.scale, args.af2_height * args.scale)
    if args.stack
    else (13 * args.scale, 5.0 * args.scale),
    sharey=True,
    width_ratios=[len(sizes_of(*p[:3])) + 0.6 for p in panels],
    squeeze=False,
)
axes = axes[0]
legend_arms = []
for ax, (seed, side, valid, title) in zip(axes, panels):
    rows = tables[seed]
    sizes = sizes_of(seed, side, valid)
    x = np.arange(len(sizes))

    def arm_name(a, side=side):
        return f"{a[0]}{side}" if a[1] else a[0]

    shown = [a for a in af2_arms if any(r["arm"] == arm_name(a) for r in rows)]
    if valid is not None:
        shown = [a for a in shown if a[0] == "matched"]
    ## the Δ cluster first, as a bar of its own (one prediction: 1 or 0)
    bars = [("delta", False, "Δ cluster", "black")] + shown
    legend_arms += [a for a in bars if a not in legend_arms]
    ## the same bar width in both panels
    width = 0.8 / (len(af2_arms) + 1)
    for j, a in enumerate(bars):
        frac = []
        for n in sizes:
            sel = [r for r in rows if r["arm"] == arm_name(a) and int(r["n"]) == n]
            frac.append(
                np.mean([r["state"] == args.state for r in sel]) if sel else np.nan
            )
        ## a zero shown as a thin stub, so that a tested arm is not an empty slot
        frac = [0.035 if f == 0 else f for f in frac]
        off = (j - (len(bars) - 1) / 2) * width
        ax.bar(x + off, frac, width, color=a[3], label=a[2], edgecolor="white", lw=1.5)
    ax.set_xticks(x, [str(n) for n in sizes])
    ax.set_xlim(-0.6, len(sizes) - 0.4)
    ax.set_xlabel("Cluster size $n$")
    if len(panels) > 1:
        ax.set_title(title, fontsize=18)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
axes[0].set_ylabel(
    f"Fraction in {args.state}"
    if COMPACT
    else f"Fraction of predictions in {args.state}"
)

handles = [Patch(color=a[3], label=a[2]) for a in legend_arms]
if COMPACT:
    ## the arms share panel a's legend
    fig.tight_layout()
else:
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4 if len(handles) > 5 else 5,
        fontsize=12,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.84 if len(handles) > 5 else 0.9))
for ext in ("pdf", "png", "eps"):
    fig.savefig(f"{out}/controls_af2{args.suffix}.{ext}", dpi=300)
print(f"Saved {out}/controls_af2{args.suffix}.{{pdf,png,eps}}")
