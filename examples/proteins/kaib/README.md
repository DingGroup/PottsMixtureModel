# KaiB

KaiB switches between a ground-state fold (GS, PDB 2QKE) and a fold-switched
state (FS, PDB 5JYT). This example fits a two-component Potts mixture to the
KaiB family MSA and tests, with AlphaFold2 (through ColabFold) and the MSA
Transformer, whether the sequences most like each component favor one of the
two folds.

## Figures and scripts

Scripts are in `script/` and run from this directory.

Core pipeline: `01_prep_msa` → `02_train_pottsmix` (seeds 0–9) → `04_evaluate_pottsmix`
→ `06_rank_sequences` / `06_generate_msa` / `06_generate_simulated_msa` →
`07_colabfold.sh` (ColabFold 1.5.5); single Potts model with `03_train_potts.py
--l2_h 1e-4 --l2_J 1e-3`; tree with `12_build_tree` → `12_iqtree.sh` → `12_tree_stats`.

| Item | Script |
|---|---|
| Fig. 2b,c | `08_plot_energy_scatter.py` |
| Fig. 2d, Supplementary Fig. 6 | `05_plot_pottsmix.py` |
| Coupling contact counts (Fig. 2, Supplementary Table 3) | `08_plot_potts.py --l2_h 1e-4 --l2_J 1e-3` (selects the step of the single Potts model) → `35_coupling_contacts.py` |
| Fig. 3a,c,d,f | `08_plot_msa_transformer.py` |
| Fig. 3b,e | `08_plot_contact_precision.py` |
| Fig. 3g,h | `08_plot_rmsd.py` |
| Fig. 4a | `13_write_control_msas.py` → `07_colabfold.sh` → `14_summarize_af2_controls.py` → `33_plot_af2_grid.py` |
| Fig. 4b | `11_msat_identity_controls.py`, `11_msat_clade_controls.py`, `25_msat_cluster_replicates.py` → `16_plot_controls.py --with_independent` |
| Fig. 4c | `22_independent_site_mixture.py --n_starts 50` → `28_plot_delta_is_vs_potts.py` |
| Fig. 4d | `23_independent_site_msas.py` → `07_colabfold.sh` → `24_summarize_independent_site_af2.py`, `08_plot_rmsd.py --cluster0 --compare` |
| Fig. 4e, Supplementary Fig. 13b | `12_plot_tree.py` |
| Supplementary Fig. 7 | `08_plot_potts.py` (penalized single Potts run) |
| Supplementary Fig. 8 | `13_write_control_msas.py --set random_subsets` → `07_colabfold.sh` → `14_summarize_af2_controls.py --set random_subsets` → `32_plot_random_subsets.py` (commands in its docstring) |
| Supplementary Fig. 9 | `34_msat_clade_sweep.py` → `34_plot_clade_sweep.py` |
| Supplementary Fig. 10 | `08_plot_contact_precision.py` (all seeds) → `19_plot_precision_all_seeds.py` |
| Supplementary Fig. 11 | `10_summarize_seeds_af2.py` |
| Supplementary Fig. 12 | `18_plot_delta_vs_identity.py` |
| Supplementary Fig. 13a | `20_plot_delta_seed_pair.py --seeds 3 9` |
| Supplementary Fig. 14 | `16_plot_controls.py --seed 9` |
| Supplementary Table 1 | `22_independent_site_mixture.py`, `24_summarize_independent_site_af2.py`, `25_msat_cluster_replicates.py` |
| Supplementary Table 2, grouping of the ten fits | `36_group_fits.py --seeds 2 3 4 5 7 9 6 8 0 1 --align_to 3` |
| Tree numbers (large clade, overlaps of the two models' rankings, near-query sequences) | `37_tree_numbers.py` |

Structure images (Figs. 2a, 3g,h) were rendered with ChimeraX.

## Inputs

`data/` holds everything the workflow starts from:

- `AF-Q79V61-F1-msa_v6.a3m`: the MSA of KaiB (UniProt Q79V61) from the
  AlphaFold Protein Structure Database
- `2QKE.cif`, `5JYT.cif`: the two reference structures, from the PDB

`script/conf.yaml` names these files, gives the query sequence and the residue
range of each reference used for RMSD.

## Setup

Run everything from this directory (`examples/proteins/kaib`). Scripts read
`./data` and `./script/conf.yaml` and write to `./output` and
`./slurm_output`, relative to the current directory, so submit jobs from here
too.

Install the dependency groups and the `triton` extra (the fast Gibbs sampler)
once before submitting jobs:

```bash
uv sync --group examples --group gpu --extra triton
```

Four scripts are submitted with `sbatch` and carry SBATCH headers for the Tufts
HPC cluster. They are `02_train_pottsmix.py` and `03_train_potts.py` (training),
`07_colabfold.sh` (folding, as an array job) and `12_iqtree.sh` (tree). Adjust
the headers for other clusters.
The training scripts run through `uv run` via their shebang, so `uv` must be on
`PATH` in the job environment.

Run the other steps on a GPU node, e.g. in an interactive session (`salloc`).
On a node without a GPU, JAX prints a harmless "Jax plugin configuration error"
about CUDA and falls back to the CPU; set `JAX_PLATFORMS=cpu` to silence it.

Folding needs a [ColabFold](https://github.com/sokrypton/ColabFold) singularity
image and its weights cache. `07_colabfold.sh` uses the ones on the Tufts HPC
cluster by default; on other clusters, point it to your own:

```bash
export COLABFOLD_IMAGE=/path/to/colabfold_1.5.5-cuda12.2.2.sif
export COLABFOLD_CACHE=/path/to/colabfold/cache
```

The MSA Transformer figure downloads the ESM MSA Transformer weights through
`torch.hub` the first time it runs.

## Workflow

Below, `RUN=pottsmix` is the output directory of the mixture with default
settings. The options that set a run (learning rate, temperature annealing,
number of steps, Gibbs chains, replica exchange, L2 penalties) and their
defaults are listed once, in `script/run_options.py`, and every script takes
them. A run with other values goes to its own directory, named after the
options that differ, for example `pottsmix_l2J_0.01` for `--l2_J 0.01`, and
`config.yaml` in the directory records all its options; pass the same
options to every later step to work on that run.

The scripts are numbered by step. The two training scripts of step 02/03 are
independent and can run at the same time; every other step needs the outputs of
the steps before it.

**01 Prepare the MSA.** Filter gappy sequences and split the MSA 80/20 into
training and validation sets.

```bash
uv run --group examples --group gpu python script/01_prep_msa.py --name kaib
```

Writes `output/msa.pkl`, `output/msa_train.a3m`, `output/msa_val.a3m`.

**02/03 Train.** The Potts mixture with EM from ten random initializations
(`02_train_pottsmix.py`, seeds 0–9, 300 steps each), and a single Potts model
by maximum likelihood as the baseline (`03_train_potts.py`, 300 steps, seed 0).
All eleven jobs can run at the same time.

```bash
for seed in $(seq 0 9); do sbatch script/02_train_pottsmix.py --name kaib --seed $seed; done
sbatch script/03_train_potts.py --name kaib
```

Models are saved at every step under `output/$RUN/seed_<seed>/models/` and
`output/potts/seed_0/models/`.

By default, each component is sampled by 8 Gibbs chains, each a ladder of 8
replicas whose couplings are scaled from 1 down to 0.7 for replica exchange,
and the fields and couplings carry an L2 penalty (`--l2_h 1e-4 --l2_J 1e-3`).
Which fold each component captures depends on the seed, and the seed with the
best validation log-likelihood need not be one that separates the folds, so
steps 05–08 are run for every seed.

Gibbs sampling uses the Triton kernel when the `triton` extra is installed
and the job runs on a GPU, and plain JAX otherwise; `--sampler jax` or
`--sampler triton` chooses. A training script refuses to start in a seed
directory that already holds models, since every step reads back the models
of the steps before it; pass `--overwrite` to replace them.

**04 Pick the best step of each seed and compare the seeds** by validation
log-likelihood.

```bash
uv run --group examples --group gpu python script/04_evaluate_pottsmix.py --name kaib
```

Writes `output/$RUN/best_seed_and_step.yaml`, `seed_<seed>/best_step.yaml`,
`ll_logs.pkl`, and `ll_plot.png` (log-likelihood of every seed, with the weight
α of component 0 as dashed lines).

Steps 05–08 are run for every seed. Each script takes `--seed` and writes to
`output/$RUN/seed_<seed>/`; without `--seed`, it uses the best seed.

Seeds are compared on a common scale. Each seed's free energies, and so its
log-likelihoods, are relative to its own initial model; `04_evaluate_pottsmix.py`
runs one MBAR over the initial models of all seeds to put them on the same
scale. `best_seed_and_step.yaml` records each seed's best validation
log-likelihood with its standard error from MBAR, and the seeds within two
standard errors of the best (`seeds_within_2_std`); seeds in that list fit the
validation set equally well within the precision of the estimate.

**05 Compare each component's couplings with both reference structures.** EM
orders the two components arbitrarily, and they are not matched to the two
states here: for some proteins the predicted contacts of the couplings do not
tell them apart. Which component captures which fold is judged from the
AlphaFold2 and MSA Transformer predictions of steps 07 and 08. These figures
show the couplings for reference:

```bash
for seed in $(seq 0 9); do
  uv run --group examples --group gpu python script/05_plot_pottsmix.py --name kaib --seed $seed
done
```

`05_plot_pottsmix.py` writes
`output/$RUN/seed_<seed>/model_highlight.{pdf,eps,png}`: the training curves
and the weight α_0 of component 0 in the left column, then contact maps with
one row per reference structure (GS on top, FS below) and one column
per component: J_0 vs GS, J_1 vs GS, J_0 vs FS, and J_1 vs FS. Each
map shows the top predicted contacts of the component's couplings; contacts
shared by both structures are gray and contacts specific to the row's state are
colored. The script also prints, for each component, the precision of its top
predicted contacts on the GS-specific and on the FS-specific contacts.


**06 Rank sequences and build sub-MSAs.** Rank the natural sequences by
log p(component 1) − log p(component 0), and write sub-MSAs of increasing
size from both ends of the ranking; do the same with sequences sampled from
the model.

```bash
for seed in $(seq 0 9); do
  uv run --group examples --group gpu python script/06_rank_sequences.py --name kaib --seed $seed
  uv run --group examples --group gpu python script/06_generate_msa.py --name kaib --seed $seed
  uv run --group examples --group gpu python script/06_generate_simulated_msa.py --name kaib --seed $seed
done
```

Writes 160 sub-MSAs each to `output/$RUN/seed_<seed>/fold/natural/msa/`
(natural sequences) and `fold/simulated/msa/` (sequences sampled from the
model): `size_<n>_0.a3m` holds the query followed by the n sequences most
like component 0 and `size_<n>_1.a3m` the query followed by the n most like
component 1, for n = 25, 50, …, 2000. The query heads every sub-MSA, so
its own entry in the ranking is skipped.

**07 Fold every sub-MSA with ColabFold**, one array task per sub-MSA, 320 per
seed:

```bash
for seed in $(seq 0 9); do
  sbatch --array=0-159 script/07_colabfold.sh $RUN/seed_$seed natural
  sbatch --array=0-159 script/07_colabfold.sh $RUN/seed_$seed simulated
done
```

Writes one directory per sub-MSA under `fold/natural/structures/` and
`fold/simulated/structures/`.

**08 Make figures**, for every seed in `output/$RUN/seed_<seed>/`, and once
for the single-Potts baseline:

```bash
for seed in $(seq 0 9); do
  uv run --group examples --group gpu python script/08_plot_rmsd.py --name kaib --seed $seed                # rmsd_vs_size: RMSD to GS and FS vs sub-MSA size
  uv run --group examples --group gpu python script/08_plot_energy_scatter.py --name kaib --seed $seed      # energy_scatter: per-sequence energies under each component
  uv run --group examples --group gpu python script/08_plot_msa_transformer.py --name kaib --seed $seed     # msa_transformer: MSA Transformer contacts of MSA slices
  uv run --group examples --group gpu python script/08_plot_contact_precision.py --name kaib --seed $seed   # contact_precision_vs_size: MSA Transformer contacts of slices of 8-1024 sequences
done
uv run --group examples --group gpu python script/08_plot_potts.py --name kaib   # single-Potts baseline, under output/potts/seed_0/
```

`08_plot_msa_transformer.py` does not use the sub-MSAs of step 06. It sorts
the MSA by the log-odds of component 0, log p(0 | x) − log p(1 | x), and feeds the MSA
Transformer the query plus the 31 or the 1023 sequences at each end of
that order, and random slices of the same sizes as a baseline, each reduced
to at most 128 diverse sequences.

**10 Summarize the AF2 predictions of every seed**, once steps 06 and 07 have run
for all seeds:

```bash
uv run --group examples python script/10_summarize_seeds_af2.py --name kaib
```

Labels the top-ranked prediction of every sub-MSA with its closest reference if
the CA RMSD is below 3 Å (`--cutoff`), and "other" otherwise, and writes
`output/$RUN/seed_summary/af2_kaib.csv` (one row per prediction),
`af2_kaib_counts.txt` (per seed and cluster, how many sizes give each state, with
the seed's validation log-likelihood rank and α₀) and `af2_kaib.{png,pdf}` (state
vs n, one strip per seed and cluster).

**11 Test the Δ clusters against sequence-identity and lineage controls**, for a
seed:

```bash
uv run --group examples --group gpu python script/11_msat_identity_controls.py --name kaib --seed 3
uv run --group examples --group gpu python script/11_msat_clade_controls.py --name kaib --seed 3
```

Both compare MSA Transformer contacts of the n sequences at each end of the Δ
ranking with control sets of n sequences, for n = 8 to 1024, scoring the top-L
contacts against all and against the state-specific contacts of each reference.
Every set has the query prepended (n + 1 sequences, where step 08 uses the query
plus n − 1) and is reduced to 128 sequences as in step 08. The identity controls
are the n sequences most and least identical to the query, sets drawn from
outside the Δ cluster with the same distribution of identity to the query, and
random sets; the clade controls replace every sequence of the Δ cluster by a
random sequence of its own clade from outside the cluster, with clades cut from
an average-linkage tree of the MSA at 62% and 50% identity. Random draws are
repeated 30 times (`--n_repeats`). Writes
`output/$RUN/seed_<seed>/identity_baseline/msat_{identity,clade}_baseline.{csv,png}`.

**12 Place the Δ split of every seed on a tree of the MSA:**

```bash
uv run python script/12_build_tree.py   # output/phylogeny/{msa.fasta,names.tsv,tree.nwk}
uv run python script/12_tree_stats.py
```

`12_build_tree.py` builds an approximate maximum-likelihood tree of the filtered
MSA with FastTree (LG + Γ), which must be on the `PATH` or given as `$FASTTREE`; it
takes under a minute. `12_tree_stats.py` writes Δ of every sequence for every
seed to `output/$RUN/phylogeny/delta_by_seed.tsv` and prints, per seed, the
minimum number of times (Fitch parsimony) the side of the split, Δ < 0 or not,
changes over the tree, overall and counting only sequences whose larger
posterior exceeds 0.9, 0.99 and 0.9999, next to the count for shuffled labels;
and, for the clusters of 32 and 128 sequences at either end of the ranking, how
many separate clades of the tree they are made of.

For a more accurate tree, `sbatch script/12_iqtree.sh` builds a maximum-likelihood
tree with IQ-TREE 2 (ModelFinder, 1000 ultrafast bootstrap replicates) in
`output/phylogeny/iqtree/`; it took about 37 h on 16 cores for KaiB. Then

```bash
uv run python script/12_tree_stats.py --tree output/phylogeny/iqtree/tree.treefile \
  --bootstrap output/phylogeny/iqtree/tree.ufboot --n_boot 100
```

counts the same changes on the IQ-TREE tree and, per seed, over 100 of its
bootstrap trees.

Plot styling comes from `examples/presentation.mplstyle`.
