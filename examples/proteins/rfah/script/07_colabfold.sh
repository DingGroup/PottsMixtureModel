#!/bin/bash
#SBATCH --job-name=fold
#SBATCH --time=00:30:00
## Tufts HPC settings; adjust --partition and --qos for your cluster.
## run on whichever GPU partition starts the task first. Each partition takes its own
## QOS, and Slurm uses the first QOS in the list that the partition allows:
## normal-contrib on dinglab (no GPU cap), preempt (20 GPUs) or else normal (12) on
## gpu and preempt. Only tasks in the preempt partition can be preempted, and
## --requeue makes them rerun instead of being cancelled
#SBATCH --partition=dinglab,gpu,preempt
#SBATCH --qos=normal-contrib,preempt,normal
#SBATCH --requeue
## the CUDA 12.2 build of the ColabFold 1.5.5 image cannot run on Blackwell GPUs
## (e.g. RTX PRO 6000); on a cluster that has them, exclude those nodes:
##SBATCH --exclude=<nodes>
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --output=./slurm_output/colabfold_%A_%a.log
#SBATCH --open-mode=truncate
#
# Predict one structure per sub-MSA with ColabFold, one sub-MSA per array task.
#
# Usage, from the example directory:
#   sbatch --array=0-<N-1> script/07_colabfold.sh <run_dir> <natural|simulated|controls>
#
#   <run_dir>  the PottsMix run and seed under ./output, e.g.
#              pottsmix_lr_0.002_Tinit_5.0_anneal_50/seed_1
#   natural    folds the sub-MSAs of natural sequences,
#              ./output/<run_dir>/fold/natural/msa/*.a3m,
#              into ./output/<run_dir>/fold/natural/structures/<name>/
#   simulated  folds the sub-MSAs of sequences sampled from the model,
#              ./output/<run_dir>/fold/simulated/msa/*.a3m,
#              into ./output/<run_dir>/fold/simulated/structures/<name>/
#   controls   folds the control sub-MSAs of 13_write_control_msas.py (family: those
#              of 30_family_controls.py, in fold/family/),
#              ./output/<run_dir>/fold/controls/msa/*.a3m,
#              into ./output/<run_dir>/fold/controls/structures/<name>/
#   N          the number of .a3m files in that directory
#
# Needs a ColabFold singularity image and a weights cache directory; export both
# before submitting:
#   export COLABFOLD_IMAGE=/path/to/colabfold_1.5.5-cuda12.2.2.sif
#   export COLABFOLD_CACHE=/path/to/colabfold/cache

set -euo pipefail

run_dir=${1:?usage: sbatch --array=0-<N-1> script/07_colabfold.sh <run_dir> <natural|simulated|controls>}
msa_set=${2:?usage: sbatch --array=0-<N-1> script/07_colabfold.sh <run_dir> <natural|simulated|controls>}
COLABFOLD_IMAGE=${COLABFOLD_IMAGE:?set COLABFOLD_IMAGE to the ColabFold 1.5.5 singularity image}
COLABFOLD_CACHE=${COLABFOLD_CACHE:?set COLABFOLD_CACHE to the ColabFold weights cache directory}
[[ -f "$COLABFOLD_IMAGE" ]] || { echo "ColabFold image not found: $COLABFOLD_IMAGE; set COLABFOLD_IMAGE" >&2; exit 1; }
[[ -d "$COLABFOLD_CACHE" ]] || { echo "ColabFold cache not found: $COLABFOLD_CACHE; set COLABFOLD_CACHE" >&2; exit 1; }

case "$msa_set" in
  natural | simulated | controls | family) ;;
  *) echo "second argument must be natural, simulated, controls or family, got: $msa_set" >&2; exit 1 ;;
esac

base_dir="$(pwd)/output/$run_dir/fold/$msa_set"
mapfile -t msa_files < <(ls "$base_dir/msa"/*.a3m | sort)
msa_file="${msa_files[$SLURM_ARRAY_TASK_ID]}"
stem=$(basename "$msa_file" .a3m)
echo "Processing: $msa_file"

output_dir="$base_dir/structures/$stem"
mkdir -p "$output_dir"

## colabfold_batch folds every MSA in its input directory, so give it just this one
tmp_msa_dir=$(mktemp -d)
trap 'rm -rf "$tmp_msa_dir"' EXIT
cp "$msa_file" "$tmp_msa_dir/"

if command -v module >/dev/null 2>&1; then
  module load singularity
fi

singularity run --nv \
  -B "$COLABFOLD_CACHE":/cache \
  -B "$tmp_msa_dir":/work/input \
  -B "$output_dir":/work/output \
  "$COLABFOLD_IMAGE" \
  colabfold_batch /work/input /work/output
