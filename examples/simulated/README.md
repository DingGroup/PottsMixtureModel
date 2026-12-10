# Simulated MSAs

Benchmarks on sequences sampled from Potts models with known parameters, so
the fitted models can be compared directly with the truth. Each case fits the
same data two ways: with a two-component Potts mixture trained by EM, and with
a single Potts model trained by maximum likelihood.

| Example | Data generated from | What it tests |
|---|---|---|
| [`two_state`](two_state/) | a mixture of two Potts models (weights `alpha0`, `1 - alpha0`) | whether the mixture recovers both sets of true parameters and the state of each sequence |
| [`single_state`](single_state/) | a single Potts model | whether the two mixture components collapse onto similar parameters when the data have only one state |

Both examples follow the same workflow: generate data, train the mixture and the
single Potts model, compute train/validation log-likelihoods to pick the best
seed and step, then make figures. See each example's README for the commands.

We use five random seeds for the mixture and one for the single Potts model.
This is because it is much easier to get stuck in a poor local maximum when
training a mixture than when training a single Potts model.
Because the model is small, the local maximum issue is moderate and the EM algorithm
converges to good solutions for all seeds.

## Figures and scripts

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
