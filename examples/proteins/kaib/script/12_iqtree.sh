#!/bin/bash
#SBATCH --job-name=iqtree
#SBATCH --partition=dinglab
#SBATCH --qos=normal-contrib
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=./slurm_output/iqtree_%j.log
#
# Maximum-likelihood tree of the filtered MSA with IQ-TREE 2, with branch support from
# 1000 ultrafast bootstrap replicates; the more accurate counterpart of the FastTree
# tree of 12_build_tree.py, which must have run first (it writes the FASTA).
#
# Usage, from the example directory:
#   sbatch script/12_iqtree.sh
#
# ModelFinder picks the substitution model among LG, WAG, JTT and Q.pfam with their
# rate-heterogeneity variants. The bootstrap trees are written too (--wbtl), so that
# 12_tree_stats.py can count changes over them. Writes output/phylogeny/iqtree/tree.*
# (tree.treefile is the ML tree with UFBoot support, tree.ufboot the bootstrap trees).
# IQ-TREE checkpoints to tree.ckp.gz; resubmitting resumes an interrupted run.
#
# Needs iqtree2 on the PATH, or $IQTREE (https://iqtree.github.io/).

set -euo pipefail

IQTREE=${IQTREE:-$(command -v iqtree2 || true)}
[[ -x "$IQTREE" ]] || { echo "iqtree2 not found; put it on the PATH or set IQTREE" >&2; exit 1; }
[[ -f output/phylogeny/msa.fasta ]] || { echo "run script/12_build_tree.py first" >&2; exit 1; }

out=output/phylogeny/iqtree
mkdir -p "$out"
## a copy, so that rerunning 12_build_tree.py cannot change the input mid-run
[[ -f "$out/msa.fasta" ]] || cp output/phylogeny/msa.fasta "$out/msa.fasta"

"$IQTREE" -s "$out/msa.fasta" --prefix "$out/tree" \
  -m MFP -mset LG,WAG,JTT,Q.pfam \
  -B 1000 --wbtl \
  -T "${SLURM_CPUS_PER_TASK:-16}" --seed 1
