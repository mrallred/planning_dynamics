"""Training writes the expected files, models reload, and resuming is exact."""
import csv
import json

import pytest
import torch

from plandyn import checkpoint, config, train

SMALL = ["--Nrec", "40", "--batch_size", "16", "--num_eval", "1", "--eval_freq", "3", "--seed", "33"]


def run(tmp_path, *extra, condition="planning_only"):
    return train.main(["--condition", condition, "--outdir", str(tmp_path), *SMALL, *extra])


def read_log(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_conditions_set_expected_flags():
    po = config.parse_args(["--condition", "planning_only"])
    co = config.parse_args(["--condition", "continual"])
    cj = config.parse_args(["--condition", "continual_jitter"])
    assert (po["working_memory"], po["iters_per_action"]) == (True, 10)
    assert (co["working_memory"], co["iters_per_action"]) == (False, 10)
    assert (cj["working_memory"], cj["iters_per_action"]) == (False, [9, 10, 11])
    assert po["run_name"] == "planning_only" and config.parse_args([])["run_name"] == "custom"
    # everything else shared
    skip = {"working_memory", "iters_per_action", "condition", "run_name"}
    assert {k: v for k, v in po.items() if k not in skip} == {k: v for k, v in co.items() if k not in skip}


def test_outputs_and_reload(tmp_path):
    rnn = run(tmp_path, "--num_epochs", "7", "--snapshot_freq", "3")
    d = tmp_path / "planning_only" / "seed33"
    for f in ["config.json", "train_log.csv", "best.pt", "final.pt", "ckpt_latest.pt", "snapshots/ep000003.pt", "snapshots/ep000006.pt"]:
        assert (d / f).exists(), f
    cfg = json.loads((d / "config.json").read_text())
    assert cfg["kwargs"]["working_memory"] is True and "planrew" in cfg["pysta_name"]
    assert [int(r["epoch"]) for r in read_log(d / "train_log.csv")] == [0, 3, 6]

    # weights files load with weights_only=True and rebuild the same network in the same maze
    rnn2, env2, ck = checkpoint.load_model(d / "final.pt")
    assert ck["epoch"] == 7
    for k, v in rnn.state_dict().items():
        assert torch.equal(rnn2.state_dict()[k], v.cpu())
    assert torch.equal(env2.walls, rnn.env.walls)
    # different batch size for analysis keeps the training maze
    rnn3, env3, _ = checkpoint.load_model(d / "final.pt", batch_size=5)
    assert env3.walls.shape[0] == 5 and torch.equal(env3.walls[0], rnn.env.walls[0])
    with torch.no_grad():
        rnn3.forward()  # runs


class Killed(Exception):
    pass


def test_resume_after_kill_is_exact(tmp_path, monkeypatch):
    """A job killed mid-run (after the epoch-6 checkpoint) and resubmitted == an uninterrupted run."""
    straight = run(tmp_path / "a", "--num_epochs", "9", "--snapshot_freq", "0")

    from plandyn import agents
    original, calls = agents.VanillaRNN.forward, {"n": 0}

    def dying_forward(self, *args, **kwargs):
        calls["n"] += 1
        # forward calls: eval0, t0, t1, t2, eval3, t3, t4, t5, eval6, t6, t7 <- killed here
        if calls["n"] == 11:
            raise Killed()
        return original(self, *args, **kwargs)

    monkeypatch.setattr(agents.VanillaRNN, "forward", dying_forward)
    with pytest.raises(Killed):
        run(tmp_path / "b", "--num_epochs", "9", "--snapshot_freq", "0")
    monkeypatch.setattr(agents.VanillaRNN, "forward", original)

    d = tmp_path / "b" / "planning_only" / "seed33"
    ck = checkpoint.load_checkpoint(d / "ckpt_latest.pt", weights_only=False)
    assert (ck["epoch"], ck["evaluated"]) == (6, True) and not (d / "final.pt").exists()

    resumed = run(tmp_path / "b", "--num_epochs", "9", "--snapshot_freq", "0")
    for k, v in straight.state_dict().items():
        assert torch.equal(resumed.state_dict()[k], v), k
    log_a = read_log(tmp_path / "a" / "planning_only" / "seed33" / "train_log.csv")
    log_b = read_log(d / "train_log.csv")
    assert [(r["epoch"], r["loss"]) for r in log_a] == [(r["epoch"], r["loss"]) for r in log_b]


def test_extending_a_finished_run_is_exact(tmp_path):
    """Train 6, then rerun with --num_epochs 9 == training 9 straight (e.g. if a seed hasn't plateaued)."""
    straight = run(tmp_path / "a", "--num_epochs", "9", "--snapshot_freq", "0")
    run(tmp_path / "b", "--num_epochs", "6", "--snapshot_freq", "0")
    extended = run(tmp_path / "b", "--num_epochs", "9", "--snapshot_freq", "0")
    for k, v in straight.state_dict().items():
        assert torch.equal(extended.state_dict()[k], v), k
    log_a = read_log(tmp_path / "a" / "planning_only" / "seed33" / "train_log.csv")
    log_b = read_log(tmp_path / "b" / "planning_only" / "seed33" / "train_log.csv")
    assert [(r["epoch"], r["loss"]) for r in log_a] == [(r["epoch"], r["loss"]) for r in log_b]


def test_refuses_to_clobber_without_resume(tmp_path):
    run(tmp_path, "--num_epochs", "2", "--snapshot_freq", "0")
    with pytest.raises(FileExistsError):
        run(tmp_path, "--num_epochs", "2", "--snapshot_freq", "0", "--resume", "0")
    run(tmp_path, "--num_epochs", "2", "--snapshot_freq", "0", "--resume", "0", "--overwrite", "1")  # allowed


def test_finished_run_is_a_no_op(tmp_path):
    run(tmp_path, "--num_epochs", "3", "--snapshot_freq", "0")
    d = tmp_path / "planning_only" / "seed33"
    before = (d / "final.pt").stat().st_mtime_ns
    run(tmp_path, "--num_epochs", "3", "--snapshot_freq", "0")  # e.g. a resubmitted array task
    assert (d / "final.pt").stat().st_mtime_ns == before
