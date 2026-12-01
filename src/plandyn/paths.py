"""Where results go. No hard-coded machine paths.

Training outputs live under $PLANDYN_DATA (set it to your scratch folder on the cluster).
If it is not set, they go to <repo>/results, which is git-ignored.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def data_root() -> Path:
    """Root folder for all outputs: $PLANDYN_DATA, or <repo>/results."""
    env = os.environ.get("PLANDYN_DATA")
    return Path(env).expanduser() if env else REPO_ROOT / "results"


def models_root(outdir=None) -> Path:
    """Folder that holds <run_name>/seed<k>/ model folders."""
    return Path(outdir).expanduser() if outdir else data_root() / "models"


def run_dir(run_name: str, seed: int, outdir=None) -> Path:
    """Folder for one trained network: <models_root>/<run_name>/seed<seed>/"""
    return models_root(outdir) / run_name / f"seed{seed}"
