"""Predict the backbone chemical shifts of selected ColabFold predictions with SPARTA+.

For each prediction in ``nmr_shifts.MODELS[seed]``, cut the full-length model to the
CTD construct the shifts were measured on, residues 101-162, so that no contact with
the NTD, which the construct lacks, enters the predicted shifts, into
``output/<run>/seed_<seed>/nmr/<stem>.pdb``. Add hydrogens with reduce, since SPARTA+
wants them explicit, into ``<stem>FH.pdb``; then run SPARTA+ on all of them at once,
which writes ``<stem>FH_pred.tab`` and ``<stem>FH_struct.tab`` next to them.
09_plot_shifts.py and 09_shift_table.py compare the predictions with the measured
shifts.

Needs reduce (found on PATH, or set REDUCE) and SPARTA+ (set SPARTAP_DIR):
  export REDUCE=/path/to/reduce
  export SPARTAP_DIR=/path/to/SPARTA+
"""

import argparse
import glob
import os
import shutil
import subprocess

import gemmi
from nmr_shifts import CONSTRUCT_FIRST, models, stem
from run_options import MIXTURE

parser = argparse.ArgumentParser(
    description="Predict chemical shifts of selected ColabFold predictions with SPARTA+"
)
parser.add_argument(
    "--seed", type=int, required=True, help="random seed of the PottsMix run"
)
MIXTURE.add_arguments(parser)
args = parser.parse_args()

reduce = os.environ.get("REDUCE", "reduce")
sparta_dir = os.environ.get("SPARTAP_DIR")
if sparta_dir is None:
    raise SystemExit("set SPARTAP_DIR to the SPARTA+ installation directory")
if shutil.which(reduce) is None:
    raise SystemExit(f"reduce not found: {reduce}; set REDUCE")
if not os.path.isfile(os.path.join(sparta_dir, "sparta+")):
    raise SystemExit(f"SPARTA+ not found in {sparta_dir}; set SPARTAP_DIR")

seed_dir = f"./output/{MIXTURE.dir_name(args)}/seed_{args.seed}"
nmr_dir = f"{seed_dir}/nmr"
os.makedirs(nmr_dir, exist_ok=True)

for label, path, _ in models(args.seed):
    src = f"{seed_dir}/fold/{path}"
    if not os.path.isfile(src):
        raise SystemExit(f"{label}: no prediction {src}")
    construct = f"{nmr_dir}/{stem(label)}.pdb"
    structure = gemmi.read_structure(src)
    for chain in structure[0]:
        for i in reversed(range(len(chain))):
            if chain[i].seqid.num < CONSTRUCT_FIRST:
                del chain[i]
    structure.write_pdb(construct)

    out = f"{nmr_dir}/{stem(label)}FH.pdb"
    print(f"reduce {label}: {src}", flush=True)
    ## -FLIP also flips Asn, Gln and His side chains where that fits better. reduce
    ## exits nonzero for some inputs it has still protonated, so the output is
    ## checked instead of the exit code
    with open(out, "w") as f:
        subprocess.run(
            [reduce, "-FLIP", construct],
            stdout=f,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    with open(out) as f:
        if not any(line.startswith("ATOM") for line in f):
            raise SystemExit(f"reduce wrote no atoms for {label}")

## given several files, SPARTA+ names its tables after each input; given one, it
## writes pred.tab and struct.tab, so run it on all the protonated models at once
env = dict(os.environ, SPARTAP_DIR=sparta_dir, SPARTA_DIR=sparta_dir)
env["PATH"] = f"{env['PATH']}:{sparta_dir}"
pdbs = sorted(os.path.basename(p) for p in glob.glob(f"{nmr_dir}/*FH.pdb"))
subprocess.run(["sparta+", "-in", *pdbs], cwd=nmr_dir, env=env, check=True)
for label, _, _ in models(args.seed):
    tab = f"{nmr_dir}/{stem(label)}FH_pred.tab"
    if not os.path.isfile(tab):
        raise SystemExit(f"SPARTA+ wrote no {tab}")
print(f"SPARTA+ predictions in {nmr_dir}", flush=True)
