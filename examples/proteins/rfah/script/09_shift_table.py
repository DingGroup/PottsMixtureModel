"""LaTeX table: SPARTA+ secondary shifts of the ColabFold predictions vs both
measured states of the RfaH CTD.

Each cell is the Pearson R between computed and measured secondary shifts
(Ddelta = delta - delta_rc, see nmr_shifts.py), with the RMSE (ppm) in parentheses.
Rows are every model of ``nmr_shifts.MODELS[seed]`` against state B (BMRB 52719),
then again against state A (BMRB 52718). The per-atom residue counts in the caption
are computed, not typed in.

Writes ``output/<run>/seed_<seed>/nmr/chemical_shifts_table.tex`` and prints it.
"""

import argparse

import numpy as np
from nmr_shifts import STATES, models, paired_shifts, pred_tab, read_bmrb, read_sparta
from run_options import MIXTURE
from scipy import stats

## (BMRB and SPARTA+ atom name, LaTeX column header), in column order
ATOMS = [
    ("CA", r"\(^{13}\mathrm{C}\alpha\)"),
    ("C", r"\(^{13}\mathrm{C}'\)"),
    ("CB", r"\(^{13}\mathrm{C}\beta\)"),
    ("N", r"\(^{15}\mathrm{N}\)"),
]

parser = argparse.ArgumentParser(
    description="Tabulate SPARTA+ vs measured secondary shifts of the RfaH CTD"
)
parser.add_argument(
    "--seed", type=int, required=True, help="random seed of the PottsMix run"
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()

nmr_dir = f"./output/{MIXTURE.dir_name(args)}/seed_{args.seed}/nmr"
rows = models(args.seed)
preds = {label: read_sparta(pred_tab(nmr_dir, label)) for label, _, _ in rows}
exps = {st: read_bmrb(f"./data/bmr{entry}_3.str") for st, entry in STATES}


def fmt_r(r):
    """R to 2 decimals; negatives in math mode so the minus sign typesets."""
    s = f"{r:.2f}"
    return rf"\({s}\)" if s.startswith("-") else s


## counts[state][atom] = number of residues compared; every model is full-length
## RfaH, so it must agree across models, and the caption states it once
counts = {st: {} for st, _ in STATES}
body = []
for st, _ in STATES:
    body.append(r"    \hline")
    for label, _, desc in rows:
        cells = []
        for atom, _ in ATOMS:
            x, y = paired_shifts(preds[label], exps[st], atom, secondary=True)
            if counts[st].setdefault(atom, len(x)) != len(x):
                raise SystemExit(
                    f"{label} state {st} {atom}: n={len(x)}, other models "
                    f"n={counts[st][atom]}"
                )
            r = stats.pearsonr(x, y)[0]
            rmse = np.sqrt(np.mean((y - x) ** 2))
            cells.append(f"{fmt_r(r)} ({rmse:.2f})")
        body.append(f"    {desc} & {st} & " + " & ".join(cells) + r" \\")
body.append(r"    \hline")


def count_list(st):
    """'55, 47, 54, and 52' in ATOMS order."""
    ns = [str(counts[st][a]) for a, _ in ATOMS]
    return ", ".join(ns[:-1]) + ", and " + ns[-1]


atom_names = ", ".join(h for _, h in ATOMS[:-1]) + ", and " + ATOMS[-1][1]
header = " & ".join(["Prediction", "State"] + [h for _, h in ATOMS]) + r" \\"
body_text = "\n".join(body)

table = rf"""\begin{{table}}[H]
  \centering
  \caption{{Agreement between SPARTA+ secondary chemical shifts computed from AF2 predictions of RfaH and those measured for the isolated CTD.
  Each entry gives the Pearson correlation coefficient between computed and experimental secondary shifts \(\Delta\delta = \delta - \delta_{{\mathrm{{rc}}}}\), with the root-mean-square error (ppm) in parentheses.
  State~B (BMRB 52719) is the sparsely populated transient state and state~A (BMRB 52718) the major, all-\(\beta\) active state\supercite{{caiUnravelingStructuralTransitions2025}}.
  The numbers of residues compared are {count_list("B")} for {atom_names} against state~B, and {count_list("A")} against state~A.
  The prediction analyzed in the main text is listed first.}}
  \label{{tab:rfah-chemical-shifts}}
  \small
  \begin{{tabular}}{{ll{"c" * len(ATOMS)}}}
    \hline
    {header}
{body_text}
  \end{{tabular}}
\end{{table}}
"""

out_path = f"{nmr_dir}/chemical_shifts_table.tex"
with open(out_path, "w") as f:
    f.write(table)
print(table)
print(f"Saved {out_path}")
