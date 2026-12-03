"""Approximate maximum-likelihood tree of the filtered MSA, with FastTree.

Writes the filtered MSA of 01_prep_msa.py (output/msa.pkl, query first) as FASTA with
short names s0, s1, ... (s0 is the query; names.tsv maps them back to the MSA ids)
and builds a tree with FastTree under the LG model with a gamma rate correction:

  output/phylogeny/msa.fasta, names.tsv, tree.nwk

The tree depends only on the MSA, not on any PottsMix run. FastTree
(http://www.microbesonline.org/fasttree/) is a single binary; the script runs
$FASTTREE, or FastTree on the PATH.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import pickle
import shutil
import subprocess

import numpy as np

from pottsmix.msa import int2aa

fasttree = os.environ.get("FASTTREE") or shutil.which("FastTree")
if fasttree is None:
    raise SystemExit("FastTree not found; put it on the PATH or set FASTTREE")

out = "./output/phylogeny"
os.makedirs(out, exist_ok=True)
with open("./output/msa.pkl", "rb") as f:
    md = pickle.load(f)
X = np.asarray(md["msa"])
ids = list(md["ids"])
assert ids[0] == "query"

with open(f"{out}/msa.fasta", "w") as f, open(f"{out}/names.tsv", "w") as g:
    g.write("tree_name\tmsa_id\n")
    for i, (k, row) in enumerate(zip(ids, X)):
        f.write(f">s{i}\n" + "".join(int2aa(int(a)) for a in row) + "\n")
        g.write(f"s{i}\t{k}\n")
print(f"{len(ids)} sequences written to {out}/msa.fasta", flush=True)

with open(f"{out}/tree.nwk", "w") as f:
    subprocess.run(
        [fasttree, "-lg", "-gamma", "-quiet", f"{out}/msa.fasta"], stdout=f, check=True
    )
print(f"Saved {out}/tree.nwk")
