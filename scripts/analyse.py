"""Computes the analyses of every model and saves them in results/analysis/<model>/<name>.npz (see
plandyn.analysis). Only missing results are computed unless --rerun is given.

    python scripts/analyse.py                          all kinds, all analyses
    python scripts/analyse.py planning_only continual  some kinds
    python scripts/analyse.py --rerun execution        recompute one analysis
"""
import sys
import time

from plandyn import analysis

args = sys.argv[1:]
rerun = []
if "--rerun" in args:
    i = args.index("--rerun")
    rerun = [a for a in args[i + 1:] if a in analysis.NAMES] or analysis.NAMES
    args = args[:i]
kinds = [a for a in args if a in analysis.KINDS] or analysis.KINDS
for kind in kinds:
    for model in analysis.models(kind):
        for name in analysis.NAMES:
            t = time.time()
            analysis.result(model, name, rerun=name in rerun)
            print(f"{analysis.tag(model):24s} {name:13s} {time.time() - t:6.0f} s", flush=True)
