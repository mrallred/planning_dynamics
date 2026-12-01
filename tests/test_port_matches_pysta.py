"""Regression test: plandyn reproduces pysta exactly (same maze, same weights, same losses).

Needs the pysta source tree. It looks in $PYSTA_DIR, then ../pysta next to this repo (the layout
on the laptop). Skipped if neither exists (e.g. on the cluster). Only pysta's model files are
loaded (maze_utils, envs, agents, argparser), with plotting stubbed out, so pysta's own
hard-coded paths and SVG dependencies are not needed.
"""
import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from plandyn import config, train, checkpoint
from plandyn.paths import REPO_ROOT

PYSTA_DIR = Path(os.environ.get("PYSTA_DIR", REPO_ROOT.parent / "pysta"))
pytestmark = pytest.mark.skipif(not (PYSTA_DIR / "pysta" / "agents.py").exists(),
                                reason=f"pysta source not found at {PYSTA_DIR} (set PYSTA_DIR)")

CONDITION_ARGS = {
    "planning_only": dict(working_memory=1, iters_per_action=[10]),
    "continual": dict(working_memory=0, iters_per_action=[10]),
    "continual_jitter": dict(working_memory=0, iters_per_action=[9, 10, 11]),
}


@pytest.fixture(scope="module")
def pysta_ref():
    """Load pysta's model modules as package 'pysta_ref' (plot_utils stubbed)."""
    pkg = types.ModuleType("pysta_ref")
    pkg.__path__ = [str(PYSTA_DIR / "pysta")]
    sys.modules["pysta_ref"] = pkg
    stub = types.ModuleType("pysta_ref.plot_utils")
    stub.plot_flat_frame = lambda *a, **k: None
    sys.modules["pysta_ref.plot_utils"] = stub
    for name in ["maze_utils", "envs", "agents", "argparser"]:
        spec = importlib.util.spec_from_file_location(f"pysta_ref.{name}", PYSTA_DIR / "pysta" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        setattr(pkg, name, mod)
    yield pkg
    for key in [k for k in sys.modules if k == "pysta_ref" or k.startswith("pysta_ref.")]:
        del sys.modules[key]


def pysta_kwargs(pysta_ref, monkeypatch, **overrides):
    monkeypatch.setattr(sys, "argv", ["pysta"])  # pysta's parse_args reads sys.argv
    return pysta_ref.argparser.parse_args(**overrides)


def run_pysta_training(P, kw):
    """pysta.train_rnn.main_train without the file saving (same RNG usage, same order)."""
    np.random.seed(kw["seed"])
    torch.manual_seed(kw["seed"])
    env = P.envs.MazeEnv(**kw)
    rnn = P.agents.VanillaRNN(env, **kw)
    walls0 = env.walls.clone()
    optim = torch.optim.Adam(rnn.parameters(), lr=kw["lrate"])
    evals = []
    for epoch in range(kw["num_epochs"]):
        if epoch % kw["eval_freq"] == 0:
            with torch.no_grad():
                loss, acc = rnn.eval(num_eval=kw["num_eval"])
            evals.append((epoch, float(loss), float(acc)))
        optim.zero_grad()
        loss = rnn.forward()
        loss.backward()
        optim.step()
    return rnn, walls0, evals


@pytest.mark.parametrize("condition", sorted(CONDITION_ARGS))
def test_single_batch_loss_matches_full_size(pysta_ref, monkeypatch, condition):
    """Full-size network (N=800, batch 200): same maze, same init, same first-batch loss and gradients."""
    seed = 31
    kw_p = pysta_kwargs(pysta_ref, monkeypatch, seed=seed, **CONDITION_ARGS[condition])
    kw_d = config.parse_args(["--condition", condition, "--seed", str(seed)])

    out = []
    for envs, agents, kw in [(pysta_ref.envs, pysta_ref.agents, kw_p), (None, None, kw_d)]:
        np.random.seed(seed)
        torch.manual_seed(seed)
        if envs is None:
            env, rnn = checkpoint.build_env_and_rnn(kw)
        else:
            env = envs.MazeEnv(**kw)
            rnn = agents.VanillaRNN(env, **kw)
        loss = rnn.forward()
        loss.backward()
        out.append((env.walls.clone(), {k: v.detach().clone() for k, v in rnn.state_dict().items()},
                    loss.item(), rnn.Wrec.grad.clone(), env.name, rnn.name))

    (w_p, s_p, l_p, g_p, en_p, rn_p), (w_d, s_d, l_d, g_d, en_d, rn_d) = out
    assert torch.equal(w_p, w_d), "different maze"
    assert s_p.keys() == s_d.keys() and all(torch.equal(s_p[k], s_d[k]) for k in s_p), "different initial weights"
    assert l_p == l_d, f"loss differs: pysta {l_p} vs plandyn {l_d}"
    assert torch.equal(g_p, g_d), "gradients differ"
    assert (en_p, rn_p) == (en_d, rn_d), "pysta run names differ"


@pytest.mark.parametrize("condition", sorted(CONDITION_ARGS))
def test_training_loop_matches(pysta_ref, monkeypatch, tmp_path, condition):
    """Small network, 9 batches with evaluation every 3: identical evaluation losses and final weights."""
    small = dict(Nrec=40, batch_size=16, num_epochs=9, eval_freq=3, num_eval=1, seed=32)
    kw_p = pysta_kwargs(pysta_ref, monkeypatch, **small, **CONDITION_ARGS[condition])
    rnn_p, walls_p, evals_p = run_pysta_training(pysta_ref, kw_p)

    argv = ["--condition", condition, "--outdir", str(tmp_path), "--snapshot_freq", "0"]
    for k, v in small.items():
        argv += [f"--{k}", str(v)]
    train.main(argv)

    final = checkpoint.load_checkpoint(tmp_path / condition / "seed32" / "final.pt")
    assert torch.equal(final["maze"]["walls"], walls_p)
    for k, v in rnn_p.state_dict().items():
        assert torch.equal(final["model_state"][k], v), f"final {k} differs"

    import csv
    with open(tmp_path / condition / "seed32" / "train_log.csv") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in rows] == [e for e, _, _ in evals_p]
    for r, (_, loss, acc) in zip(rows, evals_p):
        assert np.isclose(float(r["loss"]), loss, rtol=0, atol=1e-6)
        assert np.isclose(float(r["acc"]), acc, rtol=0, atol=1e-6)
