"""Train one VanillaRNN.  Usage:  python -m plandyn.train --condition planning_only --seed 31

The training loop is pysta's train_rnn.main_train (MIT License, see NOTICE.md), unchanged in
what it computes and in the order it uses random numbers, so on CPU it reproduces pysta exactly
(tests/test_port_matches_pysta.py). Additions:

* outputs under paths.run_dir(run_name, seed): config.json, train_log.csv, best.pt, final.pt,
  snapshots/epXXXXXX.pt, ckpt_latest.pt (see checkpoint.py for the formats)
* --resume 1 (default): if ckpt_latest.pt exists, continue from it. Model, optimizer and all
  random number generator states are restored, so an interrupted run ends bit-identical to an
  uninterrupted one (on CPU).
* threads from $OMP_NUM_THREADS; device from --device (environment always on CPU)
"""
import csv
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import checkpoint, config, paths
from .utils import git_commit

LOG_FIELDS = ["epoch", "loss", "acc", "acc_loss", "ent_loss", "weight_loss", "rate_loss", "best_loss", "minutes", "sec_per_batch"]


def pick_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but no GPU is visible")
    return torch.device(name)


def _append_csv(path, row):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def _write_config(path, kwargs, env, rnn, device, resumed_from):
    info = {
        "kwargs": kwargs,
        "pysta_name": f"{env.name}/{rnn.name}",  # the folder name pysta would have used
        "git_commit": git_commit(),
        "host": platform.node(),
        "torch": torch.__version__,
        "python": sys.version.split()[0],
        "device": str(device),
        "threads": torch.get_num_threads(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "resumed_from_epoch": resumed_from,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    # keep a history of starts/resumes
    history = []
    if path.exists():
        try:
            history = json.loads(path.read_text()).get("history", [])
        except json.JSONDecodeError:
            pass
    info["history"] = history + [{k: info[k] for k in ["started", "host", "git_commit", "slurm_job", "slurm_array_task", "resumed_from_epoch"]}]
    path.write_text(json.dumps(info, indent=2, default=str))


def main_train(kwargs):
    print("\n\nSetting up model for training:")
    print(kwargs)

    if os.environ.get("OMP_NUM_THREADS"):
        torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))

    # set seeds before building anything (as pysta does): the fixed maze comes from the seed
    np.random.seed(kwargs["seed"])
    torch.manual_seed(kwargs["seed"])
    device = pick_device(kwargs["device"])

    outdir = paths.run_dir(kwargs["run_name"], kwargs["seed"], kwargs["outdir"])
    ckpt_path, final_path = outdir / "ckpt_latest.pt", outdir / "final.pt"
    save = kwargs["save_results"]

    if save and outdir.exists() and kwargs["overwrite"]:
        print(f"{outdir} exists, overwriting!")
        shutil.rmtree(outdir)
    elif save and outdir.exists() and (final_path.exists() or ckpt_path.exists()) and not kwargs["resume"]:
        raise FileExistsError(f"{outdir} already has a model; pass --resume 1 to continue or --overwrite 1 to restart")

    # instantiate model exactly as pysta does
    env, rnn = checkpoint.build_env_and_rnn(kwargs, device=device)
    optim = torch.optim.Adam(rnn.parameters(), lr=kwargs["lrate"])
    log, best_loss, start_epoch, resumed_from, skip_first_eval = [], np.inf, 0, None, False

    if save and kwargs["resume"] and ckpt_path.exists():
        ck = checkpoint.load_checkpoint(ckpt_path, weights_only=False)
        saved, now = ck["kwargs"], kwargs
        for key in ["working_memory", "iters_per_action", "seed", "Nrec", "changing_trial_maze", "rew_landscape", "batch_size", "lrate"]:
            if saved.get(key) != now.get(key):
                raise ValueError(f"resume mismatch for {key}: checkpoint has {saved.get(key)}, command has {now.get(key)}")
        env.sample_maze(walls=ck["maze"]["walls"].clone())
        rnn.load_state_dict(ck["model_state"])
        optim.load_state_dict(ck["optim_state"])
        log, best_loss, start_epoch = ck["log"], ck["best_loss"], ck["epoch"]
        checkpoint.set_rng_state(ck["rng_state"])
        resumed_from, skip_first_eval = start_epoch, ck.get("evaluated", True)
        print(f"Resuming from epoch {start_epoch} (best loss {best_loss:.4f})")
        if start_epoch >= kwargs["num_epochs"] and final_path.exists():
            print("Training already finished; nothing to do.")
            return rnn

    if save:
        _write_config(outdir / "config.json", kwargs, env, rnn, device, resumed_from)
        print("Saving to:", outdir)

    print(f"Training {kwargs['num_epochs']} batches of size {rnn.env.batch} on {device} with {torch.get_num_threads()} threads")
    sys.stdout.flush()

    def evaluate_and_save(epoch, t_last, epochs_since):
        nonlocal best_loss
        with torch.no_grad():
            loss, acc = rnn.eval(num_eval=kwargs["num_eval"])
        losses = [l.item() for l in [rnn.acc_loss, rnn.ent_loss, rnn.weight_loss, rnn.rate_loss]]
        if loss <= best_loss:
            best_loss = loss
            if save:
                checkpoint.save_weights(outdir / "best.pt", rnn, kwargs, epoch)
        now = time.time()
        row = dict(zip(LOG_FIELDS, [epoch, float(loss), float(acc), *losses, float(best_loss),
                                    round((now - t0) / 60, 3), round((now - t_last) / max(epochs_since, 1), 4)]))
        log.append(row)
        parts = " ".join("%.4f" % l for l in losses)
        print(f"epoch {epoch}  loss {loss:.4f}  acc {acc:.4f}  best {best_loss:.4f}  [acc/ent/weight/rate {parts}]  {row['minutes']} min  {row['sec_per_batch']} s/batch")
        sys.stdout.flush()
        if save:
            _append_csv(outdir / "train_log.csv", row)
            checkpoint.save_resume_checkpoint(ckpt_path, rnn, optim, kwargs, epoch, log, best_loss, evaluated=True)
        return now

    t0 = t_last = time.time()
    last_eval_epoch = start_epoch
    for epoch in range(start_epoch, kwargs["num_epochs"]):

        # evaluation + checkpoint (skipped on the first epoch after a resume if it was done before saving)
        if epoch % kwargs["eval_freq"] == 0 and not (skip_first_eval and epoch == start_epoch):
            t_last = evaluate_and_save(epoch, t_last, epoch - last_eval_epoch)
            last_eval_epoch = epoch

        if save and kwargs["snapshot_freq"] and epoch > 0 and epoch % kwargs["snapshot_freq"] == 0:
            checkpoint.save_weights(outdir / "snapshots" / f"ep{epoch:06d}.pt", rnn, kwargs, epoch)

        optim.zero_grad()  # reset gradient accumulator
        loss = rnn.forward()  # compute loss
        loss.backward()  # compute gradients
        optim.step()  # update parameters

    if save:
        n = kwargs["num_epochs"]
        checkpoint.save_weights(final_path, rnn, kwargs, n)
        # a resume checkpoint at the end, so rerunning with a larger --num_epochs continues training
        checkpoint.save_resume_checkpoint(ckpt_path, rnn, optim, kwargs, n, log, best_loss, evaluated=False)
        print(f"Finished {n} batches in {(time.time() - t0) / 3600:.2f} h. Saved {final_path}")

    return rnn


def main(argv=None):
    kwargs = config.parse_args(argv)
    return main_train(kwargs)


if __name__ == "__main__":
    main()
