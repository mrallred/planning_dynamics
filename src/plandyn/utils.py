"""Small helpers. `optimal_initial_action_freq` is ported from pysta's utils.py (MIT License, see NOTICE.md)."""
import subprocess
import torch

from .paths import REPO_ROOT


def optimal_initial_action_freq(agent, reset_after=True, ignore_futile=True, emp_acts=None):
    """
    Fraction of first actions that are optimal (ported from pysta).

    reset_after : bool
        This function performs a 'step' through the environment. If true, we reset the environment again at the end.
    ignore_futile : bool
        If true, only average over trials where there is an optimal action
    """
    computed_here = emp_acts is None
    if computed_here:
        agent.reset()
        emp_acts = agent.step(agent.env.observation())  # which actions does the agent take?
    opt_acts = agent.env.optimal_actions()  # what are the optimal actions?
    acts_are_opt = opt_acts[torch.arange(len(emp_acts)), emp_acts]  # which actions were optimal?

    if ignore_futile:  # only average where there is an optimal policy
        not_futile = torch.where(opt_acts.mean(-1) < 1.0)[0]
        frac_opt = acts_are_opt[not_futile].mean()
    else:
        frac_opt = acts_are_opt.mean()

    if reset_after and computed_here:  # (pysta's condition here could never be true)
        agent.reset()
    return frac_opt


def git_commit():
    """Current git commit of the repo (with '-dirty' if there are uncommitted changes), or None."""
    try:
        commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return (commit + ("-dirty" if dirty else "")) if commit else None
    except Exception:
        return None
