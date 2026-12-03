"""Options that set a training run of the examples, and the directory of its outputs.

Each example defines its runs once, as ``RunOptions`` with its defaults, in its
``script/run_options.py``. Every script of the example adds the same command-line
options with ``add_arguments`` and finds the run's directory with ``dir_name``: the
run with default options is ``<prefix>``, and every option set to another value
adds ``_<tag>_<value>``, so runs with different options never share a directory.
``write_config`` records all options of a run in ``config.yaml`` in its directory.
"""

import os

import yaml

## every option a run can set: (tag in directory names, type, help)
OPTIONS = {
    "lr": ("lr", float, "learning rate of the Adam optimizer"),
    "T_init": ("Tinit", float, "initial temperature of the EM posterior"),
    "anneal_steps": ("anneal", int, "EM steps over which the temperature falls to 1"),
    "num_train_steps": ("steps", int, "number of training steps"),
    "chains_per_component": (
        "chains",
        int,
        (
            "Gibbs chains run in parallel for each component; each keeps every "
            "chains_per_component-th of its sequences, so a component has as many "
            "samples as with one chain"
        ),
    ),
    "rungs": (
        "rungs",
        int,
        (
            "replicas per Gibbs chain for replica exchange over the coupling scale, "
            "from 1 down to lambda_min; 1: no replica exchange"
        ),
    ),
    "lambda_min": ("lambdamin", float, "smallest coupling scale of a replica ladder"),
    "l2_h": ("l2h", float, "strength of the L2 penalty l2_h * sum h**2 on the fields"),
    "l2_J": (
        "l2J",
        float,
        "strength of the L2 penalty l2_J * sum_{i<j} ||J_ij||**2 on the couplings",
    ),
    "J_symmetry": (
        "Jsym",
        str,
        (
            "symmetry of the couplings: states, J_ij(a, b) = J_ji(b, a) = "
            "J_ij(b, a); pair, only J_ij(a, b) = J_ji(b, a)"
        ),
    ),
}


class RunOptions:
    """The options of one kind of run of an example and their defaults.

    Args:
        prefix: directory name of the run with default options; a callable takes
            the parsed arguments, for names that depend on other options of the
            example, such as the dataset of a simulated example.
        defaults: default value of each option the run takes, keys of ``OPTIONS``.
    """

    def __init__(self, prefix, defaults):
        unknown = set(defaults) - set(OPTIONS)
        if unknown:
            raise ValueError(f"unknown run options: {sorted(unknown)}")
        self.prefix = prefix
        self.defaults = dict(defaults)

    def add_arguments(self, parser):
        """Add an option with its default to ``parser`` for every run option.

        An option ``parser`` already has, from the options of another kind of run
        of the script, is shared if it has the same default.
        """
        for key, default in self.defaults.items():
            _, kind, help_text = OPTIONS[key]
            existing = parser._option_string_actions.get(f"--{key}")
            if existing is not None:
                if existing.default != default:
                    raise ValueError(
                        f"--{key} has default {existing.default} and {default}"
                    )
                continue
            parser.add_argument(
                f"--{key}",
                type=kind,
                default=default,
                help=f"{help_text} (default {default})",
            )

    def values(self, args):
        """The value of every run option in the parsed arguments."""
        return {key: getattr(args, key) for key in self.defaults}

    def dir_name(self, args):
        """Directory name of the run that ``args`` set: the prefix, then
        ``_<tag>_<value>`` for each option that differs from its default."""
        name = self.prefix(args) if callable(self.prefix) else self.prefix
        for key, value in self.values(args).items():
            if value != self.defaults[key]:
                value = value if isinstance(value, str) else f"{value:g}"
                name += f"_{OPTIONS[key][0]}_{value}"
        return name

    def write_config(self, args, run_dir):
        """Record the run options in ``run_dir/config.yaml``; stop if the file
        already records different ones."""
        values = self.values(args)
        path = os.path.join(run_dir, "config.yaml")
        if os.path.exists(path):
            with open(path) as f:
                saved = yaml.safe_load(f)
            if saved != values:
                raise SystemExit(
                    f"{path} records other run options: {saved}, not {values}"
                )
            return
        os.makedirs(run_dir, exist_ok=True)
        ## the seeds of a run are often submitted together: write to a file of this
        ## process and rename it into place, so that another seed reading the config
        ## never sees it half written
        tmp = f"{path}.{os.getpid()}"
        with open(tmp, "w") as f:
            yaml.safe_dump(values, f)
        os.replace(tmp, path)
