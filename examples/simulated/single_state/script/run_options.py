"""The training runs of this example: their options, defaults and output directories
(see examples/runs.py). Every script takes the options of the runs it reads."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
from runs import RunOptions


def _dataset(args):
    ## the simulated dataset the run is trained on
    return f"L_{args.L}_K_{args.K}_n_{args.num_train_seqs}"


## the Potts mixture: 32 Gibbs chains per component and 500 EM steps
MIXTURE = RunOptions(
    lambda args: f"pottsmix_{_dataset(args)}",
    {
        "lr": 0.01,
        "T_init": 5.0,
        "anneal_steps": 50,
        "num_train_steps": 500,
        "chains_per_component": 32,
        "rungs": 1,
        "lambda_min": 0.7,
        "l2_h": 0.0,
        "l2_J": 0.0,
    },
)

## the single Potts model, the baseline
POTTS = RunOptions(
    lambda args: f"potts_{_dataset(args)}", {"lr": 0.01, "num_train_steps": 500}
)
