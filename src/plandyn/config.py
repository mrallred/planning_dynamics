"""Command-line configuration.

The environment/model/training arguments and their defaults are ported unchanged from
pysta's argparser.py (MIT License, see NOTICE.md). plandyn adds:

  --condition {planning_only, continual, continual_jitter}
        shortcut that sets --working_memory and --iters_per_action (see CONDITIONS)
  --run_name        folder name for the run (defaults to the condition, else "custom")
  --outdir          models root (defaults to $PLANDYN_DATA/models)
  --resume          continue from ckpt_latest.pt if it exists
  --snapshot_freq   save a weights snapshot every N batches (0 = never)
  --device          auto | cpu | cuda
"""
import argparse

# The two conditions of the project, plus the paper's exact continual-reward setting.
# Everything else (maze, task, network, training) is shared and left at pysta's defaults.
CONDITIONS = {
    # reward input during planning only; execution-phase reward channels are zero (+ input noise)
    "planning_only": {"working_memory": 1, "iters_per_action": [10]},
    # reward input (relative in time) during planning and execution; same timing as planning_only
    "continual": {"working_memory": 0, "iters_per_action": [10]},
    # as in Jensen et al.: continual reward input with 9-11 network iterations per action
    "continual_jitter": {"working_memory": 0, "iters_per_action": [9, 10, 11]},
}

BOOL_PARAMETERS = ["changing_trial_maze", "dynamic_rew", "rew_landscape", "relative_rew", "working_memory",
                   "nonlin_output", "force_optimal", "save_results", "overwrite", "resume"]


def build_parser():
    parser = argparse.ArgumentParser(description="Train a VanillaRNN on the maze planning task")

    # environment args (pysta defaults)
    parser.add_argument('--side_length', type=int, default=4, help="of arena")
    parser.add_argument('--max_steps', type=int, default=6, help="in a trial")
    parser.add_argument('--changing_trial_maze', default=0, type=int, help="does the maze change between trials")
    parser.add_argument('--dynamic_rew', default=1, type=int, help="does reward function vary in time")
    parser.add_argument('--sample_wall_num', default=10, type=int, help="how many different mazes in each batch")
    parser.add_argument('--rew_landscape', default=1, type=int, help="if true, the reward function is iid in space and time. Otherwise an absorbing goal is used.")
    parser.add_argument('--relative_rew', default=1, type=int, help="is the reward input relative in time?")
    parser.add_argument('--output_format', default="allocentric", type=str, help="egocentric or allocentric")
    parser.add_argument('--planning_steps', nargs="+", type=int, default=[5, 6, 7], help="how many 'planning steps' of the environment before the 'execution period'?")
    parser.add_argument('--working_memory', default=1, type=int, help="if true, no reward input during execution")
    parser.add_argument('--inp_noise', type=float, default=1e-3, help="noise fraction during the execution period")
    parser.add_argument('--inp_noise_planning', type=float, default=1e-3, help="noise fraction during the planning period")

    # model args (pysta defaults)
    parser.add_argument('--Nrec', type=int, default=800, help="number of hidden units")
    parser.add_argument('--nonlin_output', default=0, type=int, help="if true, include a hidden layer in the output function from the RNN")
    parser.add_argument('--r_reg', type=float, default=1e-5, help="rate regularization strength")
    parser.add_argument('--W_reg', type=float, default=2e-7, help="weight regularization strength")
    parser.add_argument('--ent_reg', type=float, default=1e-4, help="entropy regularization strength")
    parser.add_argument('--rec_noise', type=float, default=1e-3, help="recurrent noise magnitude")
    parser.add_argument('--force_optimal', default=1, type=int, help="if true, force the agent to follow an optimal trajectory during training")
    parser.add_argument('--iters_per_action', nargs="+", type=int, default=[10], help="number of RNN iterations per environment step")
    parser.add_argument('--tau', default=5.0, type=float, help="RNN update timescale. 1 imposes no external autocorrelation.")

    # training args (pysta defaults)
    parser.add_argument('--batch_size', type=int, default=200, help="batch size for the environment")
    parser.add_argument('--seed', type=int, default=0, help="random seed")
    parser.add_argument('--overwrite', default=0, type=int, help="delete and retrain an existing run of the same name")
    parser.add_argument('--eval_freq', type=int, default=200, help="number of batches between each instance of evaluation and checkpointing")
    parser.add_argument('--num_eval', type=int, default=10, help="number of batches to use for evaluation")
    parser.add_argument('--num_epochs', type=int, default=200000, help="number of batches to train for")
    parser.add_argument('--lrate', type=float, default=3e-4, help="ADAM learning rate")
    parser.add_argument('--save_results', type=int, default=1, help="whether to save the model")

    # plandyn additions
    parser.add_argument('--condition', type=str, default=None, choices=sorted(CONDITIONS), help="named condition; sets working_memory and iters_per_action")
    parser.add_argument('--run_name', type=str, default=None, help="folder name for this run (default: the condition, else 'custom')")
    parser.add_argument('--outdir', type=str, default=None, help="models root (default: $PLANDYN_DATA/models or <repo>/results/models)")
    parser.add_argument('--resume', type=int, default=1, help="continue from ckpt_latest.pt if it exists")
    parser.add_argument('--snapshot_freq', type=int, default=10000, help="save a weights snapshot every N batches (0 = never)")
    parser.add_argument('--device', type=str, default="auto", choices=["auto", "cpu", "cuda"], help="where the network runs (the environment always runs on CPU)")
    return parser


def parse_args(argv=None, **overrides):
    """
    Parse command-line style arguments into a kwargs dict, mirroring pysta's parse_args.

    argv : list of str or None
        e.g. ["--condition", "continual", "--seed", "31"]. None reads sys.argv.
    overrides : any keyword overrides, applied after parsing and after --condition.
    """
    parameters = vars(build_parser().parse_args(argv))

    # named condition sets these two arguments (explicitly passed values are overridden, so
    # don't combine --condition with --working_memory / --iters_per_action)
    if parameters["condition"] is not None:
        parameters.update({k: (list(v) if isinstance(v, list) else v) for k, v in CONDITIONS[parameters["condition"]].items()})

    for key, value in overrides.items():
        parameters[key] = value

    if parameters["run_name"] is None:
        parameters["run_name"] = parameters["condition"] or "custom"

    for parameter in BOOL_PARAMETERS:
        parameters[parameter] = bool(parameters[parameter])

    # pysta behaviour: a single value becomes an int (fixed timing); a list means "sample each step"
    if (type(parameters["iters_per_action"]) != int) and (len(parameters["iters_per_action"]) == 1):
        parameters["iters_per_action"] = parameters["iters_per_action"][0]

    return parameters
