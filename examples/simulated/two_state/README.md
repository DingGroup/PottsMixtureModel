# Two-state example

Here we fit a two-component Potts mixture model to sequences sampled from a
known two-state Potts mixture model and evaluate whether the fitted model
recovers the true parameters. We also fit a single Potts model to the same data
and compare its performance with the mixture model.

## Setup

Run everything from this directory (`examples/simulated/two_state`). Scripts
read inputs from `./data` and write results to `./output` and `./slurm_output`,
all relative to the current directory, so submit jobs from here too.

The scripts need two dependency groups beyond the package itself: `examples`
(`pyyaml`, `matplotlib`) and `gpu` (JAX with CUDA 12), and the `triton` extra
for the fast Gibbs sampler. Install them once before
submitting any jobs, so parallel jobs don't all set up the environment at the
same time:

```bash
uv sync --group examples --group gpu --extra triton
```

The two training scripts carry SBATCH headers specific for the Tufts HPC cluster
and run through `uv run --group examples --group gpu --extra triton` via their
shebang, so `uv` must be on `PATH` in the job environment. Adjust the partition,
QOS, GPU, and time lines for your own environment.

| Script | Partition / QOS | GPUs | Time |
|---|---|---|---|
| `02_train_pottsmix.py` | `gpu` / `normal` | 1 L40S | 12 h |
| `03_train_potts.py` | `dinglab` / `normal-contrib` | 1 | 6 h |

Run the other steps on a compute node rather than a login node, e.g. inside
an interactive session (`salloc`).

On a node without a GPU, JAX prints a long "Jax plugin configuration error"
about CUDA when it starts, then falls back to the CPU. The error is harmless;
set `JAX_PLATFORMS=cpu` to run on the CPU without it.

## Workflow

The scripts find each other's files by names built from the run settings, so
every step must use the same values of:

- `--L` (sites), `--K` (states per site, default 21), `--alpha0` (weight of
  the first component, default 0.7), and `--num_train_seqs` (total number of
  sequences, split 80/20 into train and validation; default 30000)
- the options that set a training run, listed with their defaults in
  `script/run_options.py`: `--lr` (learning rate) and `--num_train_steps`
  (training), and for the mixture model `--T_init` (initial temperature),
  `--anneal_steps` (number of annealing steps) and the Gibbs sampling options
  (`--chains_per_component`, 32 chains per component by default). A run with
  options other than the defaults goes to its own directory, named after the
  options that differ, and `config.yaml` in the directory records them all

The commands below use the defaults with `L=10`. The mixture is trained with
seeds 0–4 and the single Potts model with seed 0; the evaluation scripts
expect exactly these seeds.

Scripts are numbered by step. Steps 2 and 3 are independent and can run at
the same time, as can the scripts within step 4 and within step 5; each step
needs the outputs of the steps before it.

1. **Generate data.** Sample true parameters for two Potts models and draw
   sequences from their mixture.

   ```bash
   uv run --group examples --group gpu python script/01_generate_data.py --L 10 --num_train_seqs 30000
   ```

   Writes `data/seqs_L_10_K_21_alpha0_0.700_n_30000.pkl` with the true
   parameters, mixture weights, and train/validation sequences with their
   labels.

2. **Train the Potts mixture** with EM (annealed from `--T_init` over
   `--anneal_steps`), once per seed.

   ```bash
   for seed in 0 1 2 3 4; do sbatch script/02_train_pottsmix.py --L 10 --num_train_seqs 30000 --seed $seed; done
   ```

   Saves the model at every step to
   `output/pottsmix_L_10_K_21_n_30000/seed_<seed>/models/step_<i>.pkl`.
   Gibbs sampling uses the Triton kernel when the `triton` extra is
   installed and the job runs on a GPU (`--sampler jax` or `--sampler triton`
   chooses), and the script refuses to start in a seed directory that
   already holds models unless given `--overwrite`.

3. **Train a single Potts model** by maximum likelihood as the baseline.

   ```bash
   sbatch script/03_train_potts.py --L 10 --num_train_seqs 30000 --seed 0
   ```

   Saves models to `output/potts_L_10_K_21_n_30000/seed_0/models/`.

4. **Compute log-likelihoods** of the saved models on train and validation
   sequences and pick the best seed and step for each model.

   ```bash
   uv run --group examples --group gpu python script/04_evaluate_pottsmix.py --L 10 --num_train_seqs 30000
   uv run --group examples --group gpu python script/04_evaluate_potts.py --L 10 --num_train_seqs 30000
   ```

   Each writes, in its run directory under `output/`: `ll_logs.pkl` (needed
   by step 5), `best_seed_and_step.yaml`, `seed_<seed>/best_step.yaml`, and
   `ll_plot.png`.

   Seeds are compared on a common scale. Each seed's free energies, and so its
   log-likelihoods, are relative to its own initial model;
   `04_evaluate_pottsmix.py` runs one MBAR over the initial models of all seeds
   to put them on the same scale. `best_seed_and_step.yaml` records each seed's
   best validation log-likelihood with its standard error from MBAR, and the
   seeds within two standard errors of the best (`seeds_within_2_std`); seeds in
   that list fit the validation set equally well within the precision of the
   estimate.

5. **Make figures.**

   ```bash
   uv run --group examples --group gpu python script/05_plot_comparison.py --L 10 --num_train_seqs 30000 --si_row abc
   ```

   - `05_plot_comparison.py --si_row abc` compares the mixture with the single
     Potts model → `output/comparison/comparison_L10_n30000_si_row.{png,pdf,eps}`
     (Supplementary Fig. 2a–c)
   - Fig. 1b–h and Supplementary Figs. 1 and 4 are drawn by
     `../plot_figure1.py` and `../plot_components_si.py`, run from
     `examples/simulated/` after this example and `../two_state_coupling/`.

Plot styling comes from `examples/presentation.mplstyle`.
