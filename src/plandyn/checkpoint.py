"""Saving and loading trained networks.

Two kinds of files:

* Weights files (final.pt, best.pt, snapshots/epXXXXXX.pt): the network's state_dict, the
  kwargs needed to rebuild it, and the maze (walls) it was trained in. They contain only
  tensors, dicts, lists and plain values, so they load with torch.load(weights_only=True)
  on any PyTorch version, independent of the module layout.
* The resume checkpoint (ckpt_latest.pt): additionally the optimizer state, all random
  number generator states, the epoch and the training log. Only train.py needs it.

Unlike pysta, nothing is pickled as a whole object.
"""
import random
import numpy as np
import torch

from . import envs, agents

FORMAT_VERSION = 1


def _maze_state(env):
    return {"walls": env.walls.clone(), "adjacency": env.adjacency.clone(), "neighbors": env.neighbors.clone()}


def weights_payload(rnn, kwargs, epoch, extra=None):
    payload = {
        "format_version": FORMAT_VERSION,
        "epoch": int(epoch),
        "kwargs": dict(kwargs),
        "model_state": {k: v.detach().cpu().clone() for k, v in rnn.state_dict().items()},
        "maze": _maze_state(rnn.env),
    }
    if extra:
        payload.update(extra)
    return payload


def save_weights(path, rnn, kwargs, epoch, extra=None):
    """Write a weights-only file (atomically: write to .tmp, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(weights_payload(rnn, kwargs, epoch, extra), tmp)
    tmp.replace(path)


def rng_state():
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_resume_checkpoint(path, rnn, optim, kwargs, epoch, log, best_loss, evaluated):
    """Everything needed to continue training exactly where it stopped.
    evaluated: whether the evaluation for `epoch` has already been run (so resume skips it)."""
    extra = {"optim_state": optim.state_dict(), "rng_state": rng_state(), "log": list(log),
             "best_loss": float(best_loss), "evaluated": bool(evaluated)}
    save_weights(path, rnn, kwargs, epoch, extra)


def load_checkpoint(path, weights_only=True):
    """Raw dict from a checkpoint file. ckpt_latest.pt needs weights_only=False (it holds RNG states)."""
    return torch.load(path, map_location="cpu", weights_only=weights_only)


def build_env_and_rnn(kwargs, maze=None, device="cpu"):
    """Instantiate MazeEnv + VanillaRNN from kwargs, optionally forcing the saved maze."""
    env = envs.MazeEnv(**kwargs)
    if maze is not None:
        env.sample_maze(walls=maze["walls"].clone())
        env.sample_reward()  # value functions depend on the maze
        env.reset()
    rnn = agents.VanillaRNN(env, **kwargs).to(device)
    return env, rnn


def load_model(path, device="cpu", **kwarg_overrides):
    """
    Rebuild a trained network from a weights file (final.pt, best.pt or a snapshot).

    Returns (rnn, env, ckpt). kwarg_overrides lets you change e.g. batch_size for analysis
    (the maze is always the saved one). Note: building the env samples random numbers,
    so seed numpy/torch yourself afterwards if your analysis needs reproducibility.
    """
    ckpt = load_checkpoint(path, weights_only=True)
    kwargs = dict(ckpt["kwargs"])
    kwargs.update(kwarg_overrides)
    maze = ckpt["maze"]
    if kwargs.get("batch_size") != ckpt["kwargs"].get("batch_size") and not kwargs.get("changing_trial_maze", False):
        # fixed-maze networks: broadcast the single training maze to the new batch size
        maze = {"walls": maze["walls"][:1].expand(kwargs["batch_size"], -1, -1).clone()}
    env, rnn = build_env_and_rnn(kwargs, maze=maze, device=device)
    rnn.load_state_dict(ckpt["model_state"])
    return rnn, env, ckpt
