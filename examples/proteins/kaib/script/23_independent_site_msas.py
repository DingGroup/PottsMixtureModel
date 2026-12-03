"""Sub-MSAs from an independent-site mixture (step 22), to fold with AF2 as in step 06.

For solution --opt of 22_independent_site_mixture.py (output/<run>/<--dir>/
opt_<opt>/), writes, in the format of step 06 (the query, then n sequences):

  fold/natural/msa/size_<n>_<k>.a3m    the n natural sequences at end k of the ranking
                                        by Δ_ind (k = 0: the most component-0-like, the
                                        side positive in Δ_ind), with their A3M
                                        insertions from the MSA in ./data
  fold/simulated/msa/size_<n>_<k>.a3m  the same for --n_samples sequences sampled from
                                        each component, pooled and ranked by Δ_ind

for n in --sizes, so that
`sbatch --array=0-<N-1> script/07_colabfold.sh <run>/<--dir>/opt_<opt> <set>`
folds them.
"""

import argparse
import os
import pickle

import numpy as np
import yaml
from run_options import MIXTURE

from pottsmix.msa import int2aa, read_a3m

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--name", required=True, choices=["kaib", "rfah"])
parser.add_argument("--opt", type=int, required=True)
parser.add_argument(
    "--dir",
    default="independent_site_train",
    help="the output directory of 22_independent_site_mixture.py, under output/<run>",
)
parser.add_argument(
    "--sizes", type=int, nargs="+", default=[25, 50, 100, 250, 500, 1000]
)
parser.add_argument("--n_samples", type=int, default=1000)
parser.add_argument("--seed", type=int, default=0)
MIXTURE.add_arguments(parser)
args = parser.parse_args()
run = MIXTURE.dir_name(args)
base = f"./output/{run}/{args.dir}/opt_{args.opt}"

with open("./script/conf.yaml") as f:
    conf = yaml.safe_load(f)
raw = read_a3m(f"./data/{conf['msa_file'][args.name]}")
with open(f"{base}/params.pkl", "rb") as f:
    P = pickle.load(f)
logf, logpi = P["logf"], P["logpi"]  ## (2, L, 21), (2,)

## natural sequences, ranked by Δ_ind (rows of delta.tsv in the order of names.tsv)
with open("./output/phylogeny/names.tsv") as f:
    msa_id = dict(ln.rstrip("\n").split("\t") for ln in list(f)[1:])
with open(f"{base}/delta.tsv") as f:
    next(f)
    rows = [ln.rstrip("\n").split("\t") for ln in f if ln.strip()]
nat = [(msa_id[t], float(d)) for t, d in rows if msa_id[t] != "query"]
nat_ids = [k for k, _ in sorted(nat, key=lambda x: -x[1])]

## sampled sequences: --n_samples from each component, ranked by Δ_ind
rng = np.random.default_rng(args.seed)
f = np.exp(logf)
f /= f.sum(2, keepdims=True)
L = f.shape[1]
samples = np.concatenate(
    [
        np.stack(
            [rng.choice(21, size=args.n_samples, p=f[k, i]) for i in range(L)], axis=1
        )
        for k in (0, 1)
    ]
)
lc = np.stack(
    [logf[k][np.arange(L), samples].sum(1) + logpi[k] for k in (0, 1)], axis=1
)
order = np.argsort(-(lc[:, 0] - lc[:, 1]))
sim = {str(i): "".join(int2aa(int(a)) for a in samples[i]) for i in range(len(samples))}
sim_ids = [str(i) for i in order]


def write(ids, seqs, query, out):
    os.makedirs(out, exist_ok=True)
    for n in args.sizes:
        for k, ranked in ((0, ids[:n]), (1, ids[::-1][:n])):
            with open(f"{out}/size_{n}_{k}.a3m", "w") as fh:
                fh.write(">query\n" + query + "\n")
                fh.writelines(f">{i}\n{seqs[i]}\n" for i in ranked)
    print(f"Wrote {2 * len(args.sizes)} sub-MSAs to {out}")


write(nat_ids, raw, raw["query"], f"{base}/fold/natural/msa")
## the query as in 06_generate_simulated_msa.py
write(sim_ids, sim, conf["query_seq"][args.name], f"{base}/fold/simulated/msa")
## the component each sample came from, for checking
with open(f"{base}/fold/simulated/samples.tsv", "w") as fh:
    fh.write("sample\tcomponent\tdelta_ind\n")
    fh.writelines(
        f"{i}\t{int(i >= args.n_samples)}\t{lc[i, 0] - lc[i, 1]:.4f}\n"
        for i in range(len(samples))
    )
