# Coupling-only two-state example

As [`two_state`](../two_state/), but the two components of the true mixture have the
same site marginals and differ only in their couplings, so that no independent-site
model can tell them apart. `script/01_generate_data.py` draws random fields and
couplings for both components (scale 1), then adjusts the fields of component 1, with
its couplings fixed, until its site marginals match those of component 0 (mean
total-variation distance 0.006 against a sampling-noise floor of 0.004, from 0.58).

The steps are those of the two-state example (run from this directory), without
the single Potts model:

```bash
uv run --group examples --group gpu python script/01_generate_data.py --L 10 --num_train_seqs 30000
for seed in 0 1 2 3 4; do sbatch script/02_train_pottsmix.py --L 10 --num_train_seqs 30000 --seed $seed; done
uv run --group examples --group gpu python script/04_evaluate_pottsmix.py --L 10 --num_train_seqs 30000
uv run --group examples --group gpu python script/05_plot_pottsmix.py --L 10 --num_train_seqs 30000   # Supplementary Fig. 5
```

The training script, `02_train_pottsmix.py`, is submitted with `sbatch` and carries
SBATCH headers for the Tufts HPC cluster. It runs through
`uv run --group examples --group gpu --extra triton` via its shebang, so `uv` must
be on `PATH` in the job environment. Adjust the headers for your own cluster.

The independent-site mixture of this alignment (Fig. 1h, Supplementary Fig. 4e–h)
is fitted by `../mixture_comparison.py`, which `../plot_figure1.py` and
`../plot_components_si.py` call.
