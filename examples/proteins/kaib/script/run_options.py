"""The training runs of this example: their options, defaults and output directories
(see examples/runs.py). Every script takes the options of the runs it reads."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
from runs import RunOptions

## the Potts mixture: 8 Gibbs chains per component, each a ladder of 8 replicas with
## couplings scaled from 1 to 0.7 for replica exchange, an L2 penalty on h and J, and
## 300 EM steps
MIXTURE = RunOptions(
    "pottsmix",
    {
        "lr": 0.002,
        "T_init": 5.0,
        "anneal_steps": 50,
        "num_train_steps": 300,
        "chains_per_component": 8,
        "rungs": 8,
        "lambda_min": 0.7,
        "l2_h": 1e-4,
        "l2_J": 1e-3,
        "J_symmetry": "states",
    },
)

## the single Potts model, the baseline
POTTS = RunOptions(
    "potts", {"lr": 0.002, "num_train_steps": 300, "l2_h": 0.0, "l2_J": 0.0}
)
