# RfaH

The C-terminal domain (CTD) of RfaH switches between an all-β fold (Active,
PDB 2LCL) and an α-helical hairpin packed against the N-terminal domain
(Autoinhibited, PDB 5OND). This example fits a two-component Potts mixture to
the RfaH family MSA and tests, with AlphaFold2 (through ColabFold) and the MSA
Transformer, whether the sequences most like each component favor one of the
two folds. It also compares the predictions with an intermediate CTD
structure.

## Figures and scripts

Scripts are in `script/` and run from this directory.

Core pipeline as for [KaiB](../kaib/README.md), plus `12_build_tree` → `12_tree_stats` (component
preferences of all seeds), `29_family_annotation` (paralog families, via the UniProt
ID-mapping service, cached) and `37_orient_by_family` (component labels).

| Item | Script |
|---|---|
| Fig. 5b, Supplementary Fig. 15a,b | `05_plot_pottsmix.py --seed 9` |
| Fig. 5c,d | `08_plot_rmsd_intermediate.py --seed 9` |
| Fig. 5e (contacts) | `08_plot_intermediate_contacts.py --seed 9` |
| Fig. 5f | `13_write_control_msas.py` → `07_colabfold.sh` → `14_summarize_af2_controls.py` → `32_plot_random_grid.py` |
| Supplementary Fig. 15c,d | `08_plot_energy_scatter.py --seed 9` |
| Supplementary Fig. 16 | `08_plot_contact_precision.py` (all seeds) → `19_plot_precision_all_seeds.py` |
| Supplementary Fig. 17 | `10_summarize_seeds_af2.py` |
| Supplementary Fig. 18 | `30_family_controls.py` → `07_colabfold.sh` → `14_summarize_af2_controls.py` → `36_plot_family_controls.py` |
| Supplementary Fig. 19, Supplementary Table 6 | `09_predict_shifts.py` (Reduce, SPARTA+) → `09_plot_shifts.py --seed 9 --no_title --no_dssp`, `09_shift_table.py` (the table in the Supplementary Information keeps 5 of its 8 rows per state) |
| Supplementary Fig. 20 | `09_predict_shifts.py` → `09_plot_shift_errors.py --seed 9` |
| Screen of the transient-fold predictions for the chemical-shift comparison | `09_select_transient_model.py` |
| J₁ top pairs that are transient contacts (Fig. 5e, Results) | `41_transient_pairs.py` |
| Coupling contact counts, NusG fractions (Supplementary Table 5) | `37_orient_by_family.py`; `08_plot_potts.py --l2_h 1e-4 --l2_J 1e-3` → `35_coupling_contacts.py --flips output/pottsmix/orient_nusg.tsv` |
| AUC of NusG against RfaH (Supplementary Table 5) | `40_family_auc.py` |
| Supplementary Table 4, grouping of the ten fits | `39_group_fits.py --seeds 9 1 6 0 5 7 8 2 3 4 --flips output/pottsmix/orient_nusg.tsv` |

Structure images (Figs. 5a,e) were rendered with ChimeraX.

## Inputs

`data/` holds everything the workflow starts from:

- `AF-P0AFW0-F1-msa_v6.a3m`: the MSA of RfaH (UniProt P0AFW0) from the
  AlphaFold Protein Structure Database
- `2LCL.cif`, `5OND.cif`: the two reference structures, from the PDB
- `intermediate_state_1.pdb`, `intermediate_state_2.pdb`: the intermediate CTD
  structure used by `08_plot_rmsd_intermediate.py`, as two models of two
  different folds of the CTD (7.1 Å apart over residues 119-153). Both are
  ColabFold models of the 475-sequence sub-MSA of sequences sampled from the
  intermediate component (component 1) of seed 9 of the PottsMix run
  (`output/pottsmix/seed_9/fold/simulated/structures/size_475_1/`): its
  rank_002 model (`_1`) and its rank_001 model (`_2`), the main-text model of
  the chemical-shift comparison of step 09. These are the transient-state
  references of the manuscript.
- `bmr52718_3.str`, `bmr52719_3.str`: the backbone chemical shifts of the
  isolated CTD in its two states, from the BMRB (Cai et al. 2025, PNAS):
  52718 is state A, the major, all-β active state, and 52719 state B, the
  sparsely populated transient state. Step 09 compares them with shifts
  predicted from the ColabFold models.

The structures are kept as reference data so that the figures do not depend on
rerunning ColabFold.

`script/conf.yaml` names the MSA and reference files, gives the query sequence
and the residue range of each reference used for RMSD.

## Setup

Run everything from this directory (`examples/proteins/rfah`). Scripts read
`./data` and `./script/conf.yaml` and write to `./output` and
`./slurm_output`, relative to the current directory, so submit jobs from here
too.

Install the dependency groups and the `triton` extra (the fast Gibbs sampler)
once before submitting jobs:

```bash
uv sync --group examples --group gpu --extra triton
```

Three scripts are submitted with `sbatch` and carry SBATCH headers for the Tufts
HPC cluster. They are `02_train_pottsmix.py` and `03_train_potts.py` (training)
and `07_colabfold.sh` (folding, as an array job). Adjust the headers for other
clusters.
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

The MSA Transformer figures download the ESM MSA Transformer weights through
`torch.hub` the first time they run.

The chemical-shift comparison of step 09 needs
[reduce](https://github.com/rlabduke/reduce) and
[SPARTA+](https://spin.niddk.nih.gov/bax/software/SPARTA+/).
`09_predict_shifts.py` uses the ones on the Tufts HPC cluster by default; on
other clusters, point it to your own:

```bash
export REDUCE=/path/to/reduce
export SPARTAP_DIR=/path/to/SPARTA+
```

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
training and validation sets. Every sequence counts equally in training and
evaluation; there is no sequence reweighting.

```bash
uv run --group examples --group gpu python script/01_prep_msa.py --name rfah
```

Writes `output/msa.pkl`, `output/msa_train.a3m`, `output/msa_val.a3m`.

**02/03 Train.** The Potts mixture with EM from ten random initializations
(`02_train_pottsmix.py`, seeds 0–9, 300 steps each), and a single Potts model
by maximum likelihood as the baseline (`03_train_potts.py`, 300 steps, seed 0).
All eleven jobs can run at the same time.

```bash
for seed in $(seq 0 9); do sbatch script/02_train_pottsmix.py --name rfah --seed $seed; done
sbatch script/03_train_potts.py --name rfah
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
uv run --group examples --group gpu python script/04_evaluate_pottsmix.py --name rfah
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
  uv run --group examples --group gpu python script/05_plot_pottsmix.py --name rfah --seed $seed
done
```

`05_plot_pottsmix.py` writes
`output/$RUN/seed_<seed>/model_highlight.{pdf,eps,png}`: the training curves and
the weight α_0 of component 0 in the left column, then contact maps with one row
per reference structure (Active on top, Autoinhibited below) and one column per
component: J_0 vs Active, J_1 vs Active, J_0 vs Autoinhibited, and J_1 vs
Autoinhibited. Each map shows the top predicted contacts of the component's
couplings; contacts shared by both structures are gray and contacts specific to
the row's state are colored. The script also prints, for each component, the
precision of its top predicted contacts on the Active-specific and on the
Autoinhibited-specific contacts.

**06 Rank sequences and build sub-MSAs.** Rank the natural sequences by
log p(component 1) − log p(component 0), and write sub-MSAs of increasing
size from both ends of the ranking; do the same with sequences sampled from
the model.

```bash
for seed in $(seq 0 9); do
  uv run --group examples --group gpu python script/06_rank_sequences.py --name rfah --seed $seed
  uv run --group examples --group gpu python script/06_generate_msa.py --name rfah --seed $seed
  uv run --group examples --group gpu python script/06_generate_simulated_msa.py --name rfah --seed $seed
done
```

Writes 80 sub-MSAs each to `output/$RUN/seed_<seed>/fold/natural/msa/`
(natural sequences) and `fold/simulated/msa/` (sequences sampled from the
model): `size_<n>_0.a3m` holds the query followed by the n sequences most
like component 0 and `size_<n>_1.a3m` the query followed by the n most like
component 1, for n = 25, 50, …, 1000. The query heads every sub-MSA, so
its own entry in the ranking is skipped.

**07 Fold every sub-MSA with ColabFold**, one array task per sub-MSA, 160 per
seed:

```bash
for seed in $(seq 0 9); do
  sbatch --array=0-79 script/07_colabfold.sh $RUN/seed_$seed natural
  sbatch --array=0-79 script/07_colabfold.sh $RUN/seed_$seed simulated
done
```

Writes one directory per sub-MSA under `fold/natural/structures/` and
`fold/simulated/structures/`.

**08 Make figures**, for every seed in `output/$RUN/seed_<seed>/`, and once
for the single-Potts baseline:

```bash
for seed in $(seq 0 9); do
  uv run --group examples --group gpu python script/08_plot_rmsd_intermediate.py --seed $seed               # rmsd_vs_size_with_intermediate_state
  uv run --group examples --group gpu python script/08_plot_energy_scatter.py --name rfah --seed $seed      # energy_scatter: per-sequence energies under each component
  uv run --group examples --group gpu python script/08_plot_intermediate_contacts.py --seed $seed           # intermediate_state, intermediate_state_big
  uv run --group examples --group gpu python script/08_plot_contact_precision.py --name rfah --seed $seed   # contact_precision_vs_size: MSA Transformer contacts of slices of 8-1024 sequences
done
uv run --group examples --group gpu python script/08_plot_potts.py --name rfah   # single-Potts baseline, under output/potts/seed_0/
```

The two intermediate-state figures use the two models of the intermediate
structure differently: `08_plot_rmsd_intermediate.py` takes, for each
prediction, the smaller of its RMSDs to `intermediate_state_1.pdb` and
`intermediate_state_2.pdb`, while `08_plot_intermediate_contacts.py` compares
contacts with each of them separately, in its own pair of columns. Its MSA
Transformer panels are predicted from the query plus the 15 sequences at each
end of the log-odds order.

**09 Compare chemical shifts with NMR**, for a seed whose predictions show the
intermediate state; the predictions compared are chosen by hand and listed in
`script/nmr_shifts.py`, at present for seed 9 only:

```bash
uv run --group examples python script/09_predict_shifts.py --seed 9   # reduce + SPARTA+, into output/$RUN/seed_9/nmr/
uv run --group examples python script/09_plot_shifts.py --seed 9      # sparta_vs_52719-*: predicted vs state B shifts, raw and secondary, coloured by DSSP secondary structure
uv run --group examples python script/09_shift_table.py --seed 9      # chemical_shifts_table.tex: secondary-shift R and RMSE vs states A and B
```

For seed 9 these are the Active prediction of component 0 (natural, 50
sequences), the two Autoinhibited predictions of the largest sub-MSAs (natural,
1,000 sequences), and five intermediate predictions of component 1: the two
folds of the simulated 475-sequence sub-MSA, `intermediate_state_2.pdb` (the
main-text model, its top-ranked model) and `intermediate_state_1.pdb`; the two
folds of the simulated 300-sequence sub-MSA; and natural, 175 sequences. Among the
models of seed 9 with that fold and a mean pLDDT of at least 60 over residues
119-153, its secondary shifts agree best with state B. That choice was made
against the data it is compared with, so its R overstates how well the fold
agrees with state B in general. The shifts were measured on the isolated CTD,
a construct of RfaH residues 101-162, so each model is cut to those residues
before its shifts are predicted, and residues are matched on the full-length
numbering the BMRB entries carry (`Auth_seq_ID`). The secondary shifts
subtract the same
random-coil value (Wishart et al. 1995) from both the measured and the
predicted shift, which removes the residue-type baseline that makes raw
correlations look good for any structure.

**10, 12 Seed summary and the component preferences of all seeds.** The same
scripts as steps 10 and 12 of the KaiB example (see `../kaib/README.md`), with
`--name rfah`. For RfaH, step 12 is used only for `delta_by_seed.tsv`, the
component preference of every sequence under every seed, which later steps read;
its FastTree tree needs `FastTree` on `PATH` (or `FASTTREE`):

```bash
uv run --group examples python script/10_summarize_seeds_af2.py --name rfah
uv run python script/12_build_tree.py
uv run python script/12_tree_stats.py
```

For RfaH, `10_summarize_seeds_af2.py` also compares every prediction with the two
transient-state models, `data/intermediate_state_{1,2}.pdb`, over residues
119–153, and labels it Transient when that is the closest reference.

**13–37 Paralog families, family controls, and coupling contacts** (seed 9 is the
fit of the main text; cluster 0 is side 0):

```bash
uv run python script/29_family_annotation.py        # family of every sequence (RfaH, NusG, UpxY); reads the cached output/phylogeny/uniprot_names.tsv
uv run python script/37_orient_by_family.py         # orient_nusg.tsv: component labels of every seed (Methods, fit labelling)
uv run --group examples python script/10_summarize_seeds_af2.py --name rfah --flips ./output/pottsmix/orient_nusg.tsv   # Supplementary Fig. 17
uv run --group examples python script/19_plot_precision_all_seeds.py --flips ./output/pottsmix/orient_nusg.tsv   # Supplementary Fig. 16

# random subsets of the whole MSA (Fig. 5f)
uv run python script/13_write_control_msas.py --name rfah --seed 9 --side 0 --sizes --random_sizes 25 50 100 150 250 --skip_coverage
sbatch --array=0-<N-1> script/07_colabfold.sh pottsmix/seed_9 controls
uv run python script/14_summarize_af2_controls.py --name rfah --seed 9 --side 0 --set controls
uv run --group examples python script/32_plot_random_grid.py --seed 9 --side 0   # Fig. 5f

# family controls (Supplementary Fig. 18)
uv run python script/30_family_controls.py --name rfah --seed 9 --side 0 --write_af2
sbatch --array=0-<N-1> script/07_colabfold.sh pottsmix/seed_9 family
uv run python script/14_summarize_af2_controls.py --name rfah --seed 9 --side 0 --set family
uv run --group examples python script/36_plot_family_controls.py --seed 9 --side 0 --af2_only

# coupling contacts of every fit and of the penalized single Potts model (Supplementary Table 5)
uv run --group examples python script/08_plot_potts.py --name rfah --l2_h 1e-4 --l2_J 1e-3   # selects its best step
uv run --group examples python script/35_coupling_contacts.py --name rfah --flips ./output/pottsmix/orient_nusg.tsv
```

`<N>` is the number of `.a3m` files written to `fold/controls/msa/` or
`fold/family/msa/`.

Plot styling comes from `examples/presentation.mplstyle`.
