"""Execute notebooks/fixed_points.ipynb for one model and save the executed copy.

    python scripts/run_fixed_points.py sta              -> notebooks/fixed_points_sta.ipynb
    python scripts/run_fixed_points.py sta_memory       -> notebooks/fixed_points_sta_memory.ipynb
    python scripts/run_fixed_points.py sta N_TRIALS=200 -> override any parameter

Only the parameter cell (tagged "parameters") changes between models; figures and summary.npz also go to
$PLANDYN_DATA/analysis/<model>/.
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main(model, *overrides):
    nb = nbformat.read(ROOT / "notebooks" / "fixed_points.ipynb", as_version=4)
    cell = next(c for c in nb.cells if "parameters" in c.metadata.get("tags", []))
    lines = [f'MODEL = "{model}"'] + list(overrides)
    cell.source += "\n\n# overrides from run_fixed_points.py\n" + "\n".join(lines)
    NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
    out = ROOT / "notebooks" / f"fixed_points_{model}.ipynb"
    nbformat.write(nb, out)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
