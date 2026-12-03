# Potts mixture models: code for the manuscript

Code and inputs to reproduce the results of

> J. Drohan, C. Wong, X. Ding. *Disentangling coevolutionary signals of alternative
> protein folds with Potts mixture models.*

This repository is a snapshot of the code used for the paper. The `pottsmix`
package itself (Potts energies, Gibbs sampling, the EM gradient step, MBAR free
energies, MSA processing) is in `src/pottsmix/`; the maintained version is at
[PottsMixtureModel](https://github.com/DingGroup/PottsMixtureModel) and on PyPI as
`pottsmix`.

The input data are included in this repository. Fitted models, Gibbs samples, sub-MSAs
and AlphaFold2 predictions (hundreds of GB) are not distributed; the scripts regenerate
them from the inputs.

## Installation

Requires Python 3.12, [uv](https://docs.astral.sh/uv/) and, for training and
folding, NVIDIA GPUs with CUDA 12.

```bash
uv sync --group examples --group gpu --extra triton
```

## Layout

Each example is a numbered sequence of scripts, run from the example directory
(e.g. `cd examples/proteins/kaib && uv run script/01_prep_msa.py`); every script
reads and writes paths relative to it (`./data`, `./output`). Training scripts
carry SBATCH headers for the Tufts HPC cluster; adjust them for your cluster.

| Directory | Manuscript content |
|---|---|
| `examples/simulated/` | Fig. 1, Supplementary Figs. 1–5 |
| `examples/proteins/kaib/` | Figs. 2–4, Supplementary Figs. 6–14 and Tables 1–3 |
| `examples/proteins/rfah/` | Fig. 5, Supplementary Figs. 15–19 and Tables 4–6 |

Shared files: `examples/runs.py` (run options and output directories, imported by
every `run_options.py`) and `examples/presentation.mplstyle`.

Inputs included: the AlphaFold Protein Structure Database MSAs (UniProt Q79V61 for
KaiB, P0AFW0 for RfaH), the reference structures (PDB 2QKE, 5JYT, 2LCL, 5OND), the
BMRB chemical shifts of the RfaH CTD (52718, 52719), the two transient-state
reference models of RfaH, and a cached UniProt
name lookup for the RfaH paralog annotation
(`examples/proteins/rfah/output/phylogeny/uniprot_names.tsv`).

## Figures and scripts

### Simulated alignments (`examples/simulated/`)

The simulated alignments are not included; `01_generate_data.py` of each example
writes them to its `data/` directory.

Pipelines in `two_state/`, `single_state/` and `two_state_coupling/`:
`01_generate_data` → `02_train_pottsmix` (seeds 0–4) → `03_train_potts` →
`04_evaluate_*` → `05_plot_*`.

| Item | Script |
|---|---|
| Fig. 1b–h, Supplementary Fig. 1 | `plot_figure1.py` (panel a is a drawing) |
| Ranking ρ and clustering accuracies | `ranking_accuracy.py` (`ranking_accuracy.tsv`) |
| Supplementary Fig. 2 | `two_state/script/05_plot_comparison.py --si_row abc`, `single_state/script/05_plot_comparison.py --si_row def` |
| Supplementary Fig. 3 | `single_state/script/05_plot_pottsmix.py` |
| Supplementary Fig. 4, validation log-likelihoods | `plot_components_si.py` |
| Supplementary Fig. 5 | `two_state_coupling/script/05_plot_pottsmix.py` |

The independent-site mixture of the simulated alignments is fitted by
`mixture_comparison.py`, which the plotting scripts import.

### KaiB (`examples/proteins/kaib/`)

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

### RfaH (`examples/proteins/rfah/`)

Core pipeline as for KaiB, plus `12_build_tree` → `12_tree_stats` (component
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
| Supplementary Fig. 19, Supplementary Table 6 | `09_predict_shifts.py` (Reduce, SPARTA+) → `09_plot_shifts.py`, `09_shift_table.py` (the table in the Supplementary Information keeps 5 of its 8 rows per state) |
| Screen of the transient-fold predictions for the chemical-shift comparison | `09_select_transient_model.py` |
| J₁ top pairs that are transient contacts (Fig. 5e, Results) | `41_transient_pairs.py` |
| Coupling contact counts, NusG fractions (Supplementary Table 5) | `37_orient_by_family.py`; `08_plot_potts.py --l2_h 1e-4 --l2_J 1e-3` → `35_coupling_contacts.py --flips output/pottsmix/orient_nusg.tsv` |
| AUC of NusG against RfaH (Supplementary Table 5) | `40_family_auc.py` |
| Supplementary Table 4, grouping of the ten fits | `39_group_fits.py --seeds 9 1 6 0 5 7 8 2 3 4 --flips output/pottsmix/orient_nusg.tsv` |

Structure images (Figs. 2a, 3g,h, 5a,e) were rendered with ChimeraX.

## External tools

ColabFold 1.5.5 (Singularity image; set `COLABFOLD_IMAGE` and `COLABFOLD_CACHE`),
the ESM MSA Transformer (`esm_msa1b_t12_100M_UR50S`, downloaded on first use),
IQ-TREE 2 and FastTree (`IQTREE`, `FASTTREE`), Reduce and SPARTA+ (`REDUCE`,
`SPARTAP_DIR`), and DSSP through `pydssp`.

## License

MIT; see [LICENSE](LICENSE).
