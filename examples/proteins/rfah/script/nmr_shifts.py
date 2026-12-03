"""Shared pieces of the NMR chemical-shift comparison (09_*.py): the ColabFold
predictions compared, the BMRB entries, and parsers for both.

The experimental data are the backbone chemical shifts of the isolated RfaH CTD in
its two states (Cai et al. 2025, PNAS), from the BMRB:

  * 52718 -- state A, the major, all-beta active state
  * 52719 -- state B, the sparsely populated transient state

Both entries number the residues of the CTD construct 1-62 in ``Seq_ID`` and carry
the full-length RfaH numbering (52718: 103-162, 52719: 105-162) in ``Auth_seq_ID``;
the construct is RfaH residues 101-162. The predictions are of full-length RfaH,
residues 1-162, so 09_predict_shifts.py cuts them to the construct before predicting
shifts, and residues are matched on ``Auth_seq_ID``.

Secondary shifts subtract the same random-coil value from the experimental and the
predicted shift, Ddelta = delta - delta_rc. That removes the amino-acid-type
baseline, which makes raw correlations look excellent (R ~ 0.99 for CA and CB)
whatever the structure; the residual, and so the RMSE, is unchanged.
"""

import os

import numpy as np
import pydssp

## BMRB entries in table order: (state, entry)
STATES = [("B", "52719"), ("A", "52718")]

## the first RfaH residue of the CTD construct the shifts were measured on; the
## construct runs to the C-terminus, residue 162
CONSTRUCT_FIRST = 101

## the predictions compared, per PottsMix seed: (label, path under
## output/<run>/seed_<seed>/fold, description). The first is the one shown alone in
## its own figure (09_plot_shifts.py) and listed first in the table
## (09_shift_table.py). For seed 9 the two simulated 475-sequence models are
## data/intermediate_state_2.pdb (rank 1) and data/intermediate_state_1.pdb (rank 2),
## two folds of the CTD and the transient-state references; rank 1 is the model of
## Fig. 5e. 09_select_transient_model.py compares all 107 predictions of seed 9 with the
## transient fold with state B. The two simulated 300-sequence models are the same two
## folds.
MODELS = {
    9: [
        (
            "sim 475_1 r1",
            (
                "simulated/structures/size_475_1/"
                "size_475_1_unrelaxed_rank_001_alphafold2_ptm_model_2_seed_000.pdb"
            ),
            r"Transient (simulated, cluster~1, \(n = 475\), rank~1)",
        ),
        (
            "sim 475_1 r2",
            (
                "simulated/structures/size_475_1/"
                "size_475_1_unrelaxed_rank_002_alphafold2_ptm_model_1_seed_000.pdb"
            ),
            r"Transient (simulated, cluster~1, \(n = 475\), rank~2)",
        ),
        (
            "sim 300_1 r4",
            (
                "simulated/structures/size_300_1/"
                "size_300_1_unrelaxed_rank_004_alphafold2_ptm_model_5_seed_000.pdb"
            ),
            r"Transient (simulated, cluster~1, \(n = 300\), rank~4)",
        ),
        (
            "sim 300_1 r1",
            (
                "simulated/structures/size_300_1/"
                "size_300_1_unrelaxed_rank_001_alphafold2_ptm_model_2_seed_000.pdb"
            ),
            r"Transient (simulated, cluster~1, \(n = 300\), rank~1)",
        ),
        (
            "nat 175_1 r1",
            (
                "natural/structures/size_175_1/"
                "size_175_1_unrelaxed_rank_001_alphafold2_ptm_model_4_seed_000.pdb"
            ),
            r"Transient (natural, cluster~1, \(n = 175\))",
        ),
        (
            "nat 50_0 r1",
            (
                "natural/structures/size_50_0/"
                "size_50_0_unrelaxed_rank_001_alphafold2_ptm_model_4_seed_000.pdb"
            ),
            r"Active (natural, cluster~0, \(n = 50\))",
        ),
        (
            "nat 1000_0 r1",
            (
                "natural/structures/size_1000_0/"
                "size_1000_0_unrelaxed_rank_001_alphafold2_ptm_model_2_seed_000.pdb"
            ),
            r"Autoinhibited (natural, cluster~0, \(n = 1{,}000\))",
        ),
        (
            "nat 1000_1 r1",
            (
                "natural/structures/size_1000_1/"
                "size_1000_1_unrelaxed_rank_001_alphafold2_ptm_model_3_seed_000.pdb"
            ),
            r"Autoinhibited (natural, cluster~1, \(n = 1{,}000\))",
        ),
    ],
}

## random-coil shifts (ppm, DSS referenced), Wishart et al. (1995) J. Biomol. NMR
## 5:67-81; not neighbour-corrected. Gly CB and Pro H are absent on purpose
RC_SHIFTS = {
    "ALA": {"CA": 52.5, "CB": 19.1, "C": 177.8, "N": 123.8, "H": 8.24, "HA": 4.32},
    "CYS": {"CA": 58.2, "CB": 28.0, "C": 174.6, "N": 118.8, "H": 8.32, "HA": 4.55},
    "ASP": {"CA": 54.2, "CB": 41.1, "C": 176.3, "N": 120.4, "H": 8.34, "HA": 4.64},
    "GLU": {"CA": 56.6, "CB": 29.9, "C": 176.6, "N": 120.2, "H": 8.42, "HA": 4.35},
    "PHE": {"CA": 57.7, "CB": 39.6, "C": 175.8, "N": 120.3, "H": 8.30, "HA": 4.62},
    "GLY": {"CA": 45.1, "C": 174.9, "N": 108.8, "H": 8.33, "HA": 3.96},
    "HIS": {"CA": 55.0, "CB": 29.0, "C": 174.1, "N": 118.2, "H": 8.42, "HA": 4.73},
    "ILE": {"CA": 61.1, "CB": 38.8, "C": 176.4, "N": 121.7, "H": 8.00, "HA": 4.17},
    "LYS": {"CA": 56.2, "CB": 33.1, "C": 176.6, "N": 121.6, "H": 8.29, "HA": 4.32},
    "LEU": {"CA": 55.1, "CB": 42.4, "C": 177.6, "N": 122.4, "H": 8.16, "HA": 4.34},
    "MET": {"CA": 55.4, "CB": 32.9, "C": 176.3, "N": 120.5, "H": 8.28, "HA": 4.48},
    "ASN": {"CA": 53.1, "CB": 38.9, "C": 175.2, "N": 119.0, "H": 8.40, "HA": 4.74},
    "PRO": {"CA": 63.3, "CB": 32.1, "C": 177.3, "N": 128.1, "HA": 4.42},
    "GLN": {"CA": 55.7, "CB": 29.4, "C": 176.0, "N": 120.5, "H": 8.32, "HA": 4.34},
    "ARG": {"CA": 56.0, "CB": 30.9, "C": 176.3, "N": 120.5, "H": 8.23, "HA": 4.34},
    "SER": {"CA": 58.3, "CB": 63.8, "C": 174.6, "N": 115.7, "H": 8.31, "HA": 4.47},
    "THR": {"CA": 61.8, "CB": 69.8, "C": 174.7, "N": 113.6, "H": 8.15, "HA": 4.35},
    "VAL": {"CA": 62.2, "CB": 32.9, "C": 176.3, "N": 119.2, "H": 8.03, "HA": 4.12},
    "TRP": {"CA": 57.5, "CB": 29.6, "C": 176.1, "N": 121.3, "H": 8.25, "HA": 4.66},
    "TYR": {"CA": 57.9, "CB": 38.8, "C": 175.9, "N": 120.3, "H": 8.28, "HA": 4.55},
}


def models(seed):
    """The predictions compared for a seed; there is a list only for seeds whose
    predictions have been looked through to pick them."""
    if seed not in MODELS:
        raise SystemExit(
            f"no NMR models chosen for seed {seed}; add them to MODELS in "
            "script/nmr_shifts.py"
        )
    return MODELS[seed]


def stem(label):
    """File stem of a model in the nmr directory: 'sim 300_1 r4' -> 'sim_300_1_r4'."""
    return label.replace(" ", "_")


def pred_tab(nmr_dir, label):
    """SPARTA+ prediction table of a model, written by 09_predict_shifts.py."""
    return os.path.join(nmr_dir, f"{stem(label)}FH_pred.tab")


## colours of the DSSP secondary structure (secondary_structure); neither helix nor
## strand is "-"
SS_COLORS = {"H": "tab:red", "E": "tab:blue", "-": "tab:gray"}
SS_NAMES = {"H": "Helix", "E": "Strand", "-": "Other"}


def secondary_structure(nmr_dir, label):
    """DSSP secondary structure of a model's construct, as cut by 09_predict_shifts.py,
    {residue: 'H' | 'E' | '-'}, and the residue names of the construct."""
    with open(os.path.join(nmr_dir, f"{stem(label)}.pdb")) as f:
        coord, seq = pydssp.read_pdbtext(f.read(), return_sequence=True)
    ss = pydssp.assign(coord, out_type="c3")
    return {CONSTRUCT_FIRST + i: str(s) for i, s in enumerate(ss)}, seq


def read_bmrb(path):
    """Chemical shifts of an NMR-STAR file: {Auth_seq_ID: (Comp_ID, {atom: shift})},
    averaging an atom listed more than once for a residue."""
    with open(path) as f:
        lines = f.read().split("\n")
    in_loop, header, data_rows = False, [], []
    for line in lines:
        s = line.strip()
        if "_Atom_chem_shift.ID" in s:
            in_loop = True
        if in_loop and s.startswith("_Atom_chem_shift."):
            header.append(s.split(".")[-1])
        if (
            in_loop
            and s
            and not s.startswith("_")
            and s not in ("loop_", "stop_")
            and not s.startswith("save")
            and not s.startswith("#")
        ):
            data_rows.append(s)
        if in_loop and s == "stop_":
            break
    col = {name: i for i, name in enumerate(header)}
    values = {}
    for row in data_rows:
        parts = row.split()
        res = int(parts[col["Auth_seq_ID"]])
        _, shifts = values.setdefault(res, (parts[col["Comp_ID"]], {}))
        shifts.setdefault(parts[col["Atom_ID"]], []).append(float(parts[col["Val"]]))
    return {
        res: (comp, {atom: sum(v) / len(v) for atom, v in shifts.items()})
        for res, (comp, shifts) in values.items()
    }


def read_sparta(path):
    """SPARTA+ prediction table: {(RESID, ATOMNAME): SHIFT}."""
    shifts = {}
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith(("REMARK", "DATA", "VARS", "FORMAT")):
                continue
            ## RESID RESNAME ATOMNAME SS_SHIFT SHIFT RC_SHIFT HM_SHIFT EF_SHIFT SIGMA
            parts = s.split()
            shifts[(int(parts[0]), parts[2])] = float(parts[4])
    return shifts


def paired_shifts(pred, exp, atom, secondary, residues=False):
    """Experimental and predicted shifts of ``atom`` for the residues that have
    both, matched on Auth_seq_ID; as secondary shifts if ``secondary``, which drops
    the residues with no random-coil value (Gly CB, Pro H). With ``residues``, also
    the residue number of each pair."""
    x, y, res_ids = [], [], []
    for res, (comp, shifts) in sorted(exp.items()):
        if atom not in shifts or (res, atom) not in pred:
            continue
        rc = RC_SHIFTS.get(comp, {}).get(atom) if secondary else 0.0
        if rc is None:
            continue
        x.append(shifts[atom] - rc)
        y.append(pred[(res, atom)] - rc)
        res_ids.append(res)
    if residues:
        return np.array(x), np.array(y), np.array(res_ids)
    return np.array(x), np.array(y)
