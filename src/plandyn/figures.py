"""Shared helpers for the section notebooks: loading results for every kind, colours, and common plot elements."""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import analysis, paths

KINDS = ["sta", "sta_memory", "planning_only", "continual"]     # continual_jitter is analysed but not plotted:
RNNS = ["planning_only", "continual"]                           # its results match continual
LABEL = {"sta": "STA", "sta_memory": "STA + memory", "planning_only": "working memory",
         "continual": "continual", "continual_jitter": "continual (jitter)"}
COLOR = {"sta": "#222222", "sta_memory": "#8c8c8c", "planning_only": "#f47230",
         "continual": "#257de0", "continual_jitter": "#00b894"}
GRAY = "#b0b0b0"
FIG_DIR = paths.data_root() / "figures" / "notebooks"   # SVGs of every notebook figure


def style():
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "font.size": 9, "axes.titlesize": 10, "figure.dpi": 110,
                         "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "TeX Gyre Heros", "Arial", "DejaVu Sans"],
                         "svg.fonttype": "none"})        # SVG text stays text (editable), not outlines


def show(name, fig=None):
    """Saves the figure (default: the current one) as FIG_DIR/<name>.svg, then shows it."""
    fig = fig or plt.gcf()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.svg", bbox_inches="tight", dpi=600)   # dpi: resolution of rasterised parts only
    plt.show()


def load(name, kinds=KINDS):
    """{kind: [result per model]}; computes missing results."""
    return {k: analysis.collect(k, name) for k in kinds}


def clock_records(kinds=("planning_only", "continual", "continual_jitter")):
    """results/analysis/clock_check.jsonl (scripts/clock_check.py) grouped by kind: {kind: [record per network]}."""
    f = paths.data_root() / "analysis" / "clock_check.jsonl"
    recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    return {k: [r for r in recs if r.get("kind", r.get("condition")) == k] for k in kinds}


def values(results, key):
    return np.stack([np.asarray(r[key], dtype=float) for r in results])


def mean_sem(results, key, reduce=None):
    v = values(results, key)
    v = reduce(v) if reduce else v
    return v.mean(0), (v.std(0, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.zeros_like(v[0]))


def fmt(results, key, reduce=None, digits=2):
    m, e = mean_sem(results, key, reduce)
    if np.isnan(m).all():
        return "n/a"
    return f"{m:.{digits}f}" + (f" ± {e:.{digits}f}" if len(results) > 1 else "")


def report(D, title, key, reduce=None, digits=2, kinds=None):
    """Prints one line per kind: mean ± SEM over models (value for a single model)."""
    print(title)
    for k in kinds or D:
        n = len(D[k])
        print(f"  {LABEL[k]:20s} {fmt(D[k], key, reduce, digits):>14s}   (n = {n})")


def line(ax, x, results, key, kind, reduce=None, label=None, **kw):
    m, e = mean_sem(results, key, reduce)
    ax.plot(x, m, color=COLOR[kind], label=LABEL[kind] if label is None else label, **kw)
    if len(results) > 1:
        ax.fill_between(x, m - e, m + e, color=COLOR[kind], alpha=0.2, lw=0)


def kind_legend(fig, kinds, **kw):
    fig.legend(handles=[Line2D([], [], color=COLOR[k], lw=2, label=LABEL[k]) for k in kinds],
               loc=kw.pop("loc", "lower center"), ncol=kw.pop("ncol", len(kinds)), **kw)


FP_RED = "#d62728"


def traj3d(ax, planning, after, reference=None, var=None, ticks=True, fp=None, stable=None, unstable=None, end_marker="x"):
    """Planning (grey) from the shared initial state (black dot), then each trial in its own colour from its
    end-of-planning state (dot) to its last state (x). reference: end-of-planning state of the trial the new reward
    comes from (star). ticks=False: no tick labels (axis labels with the variance explained only).
    fp (trials, 3), stable, unstable (trials,): fixed points found from the end of each trajectory
    (analysis.trajectories): stable ones as a red X in place of the end marker, unstable ones as a thin black x;
    trials without a stable fixed point keep their last state (small black square). end_marker: marker of the last
    state when fp is None ("x"; "*" for the end of execution).
    A 3D axes (projection="3d") shows PC1-3; an ordinary 2D axes shows PC1-2 of the same basis."""
    is3d = getattr(ax, "name", "") == "3d"
    d = 3 if is3d else 2
    P = lambda a: np.asarray(a)[..., :d]                       # the components shown
    kw = dict(depthshade=False) if is3d else {}
    if is3d:
        ax.computed_zorder = False
    for j in range(after.shape[1]):
        col = plt.cm.tab10(j % 10)
        ax.plot(*P(planning[:, j]).T, color=GRAY, lw=0.7, zorder=0)
        ax.plot(*P(after[:, j]).T, color=col, lw=0.9, alpha=0.85, zorder=1)
        ax.scatter(*P(after[0, j]), s=18, color=col, edgecolor="#222222", linewidth=0.4, zorder=3, **kw)
        if fp is None:
            ax.scatter(*P(after[-1, j]), s=40 if end_marker == "*" else 18, marker=end_marker, color="#222222",
                       zorder=3, **kw)
            continue
        if stable[j]:
            ax.scatter(*P(fp[j]), s=80, marker="x", color=FP_RED, linewidths=1.3, zorder=5, **kw)
        else:
            ax.scatter(*P(after[-1, j]), s=10, marker="s", color="#222222", zorder=3, **kw)
        if unstable[j]:
            ax.scatter(*P(fp[j]), s=22, marker="x", color="#222222", linewidths=0.7, zorder=4, **kw)
    ax.scatter(*P(planning[0, 0]), s=8, color="black", zorder=4, **kw)
    if reference is not None:
        ax.scatter(*P(reference), s=160, marker="*", color="#222222", edgecolor="white", zorder=5, **kw)
    pad = (-8 if ticks else -12) if is3d else 2
    if var is not None:
        ax.set_xlabel(f"PC1 ({var[0]:.0%})", labelpad=pad)
        ax.set_ylabel(f"PC2 ({var[1]:.0%})", labelpad=pad)
        if is3d:
            ax.set_zlabel(f"PC3 ({var[2]:.0%})", labelpad=pad)
    ax.tick_params(labelsize=6, pad=-2 if is3d else 2)
    if not ticks:
        ax.set_xticklabels([]); ax.set_yticklabels([])
        if is3d:
            ax.set_zticklabels([])
        ax.tick_params(length=0)
    if is3d:
        ax.view_init(elev=22, azim=-58)


def traj_legend(fig, end_label, reference=False, fixed=None, end_marker="x"):
    """fixed: None (end marker: end_label), or a set of {"stable", "unstable", "end"} to show in the legend for the
    fixed-point markers of traj3d (end: last state of trials without a stable fixed point, labelled end_label)."""
    h = [Line2D([], [], color="black", marker="o", markersize=3, ls="", label="initial state"),
         Line2D([], [], color=GRAY, lw=1.5, label="planning"),
         Line2D([], [], color=plt.cm.tab10(0), marker="o", markeredgecolor="#222222", lw=1.5,
                label="end of planning, then one trial (one colour per trial)")]
    if fixed is None:
        h.append(Line2D([], [], color="#222222", marker=end_marker, markersize=8 if end_marker == "*" else 6, ls="",
                        label=end_label))
    else:
        if "stable" in fixed:
            h.append(Line2D([], [], color=FP_RED, marker="x", markersize=8, markeredgewidth=1.3, ls="", label="stable fixed point"))
        if "unstable" in fixed:
            h.append(Line2D([], [], color="#222222", marker="x", markersize=5, markeredgewidth=0.7, ls="", label="unstable fixed point"))
        if "end" in fixed:
            h.append(Line2D([], [], color="#222222", marker="s", markersize=3, ls="", label=end_label))
    if reference:
        h.append(Line2D([], [], color="#222222", marker="*", markersize=10, ls="", label="end of planning, trial with the new reward"))
    fig.legend(handles=h, loc="lower center", ncol=len(h), fontsize=8)


# ---------------------------------------------------------------- panels shared by the notebooks

def planning_horizon(ax, FP, kinds=KINDS):
    """Decoding accuracy per future step at the end of planning; dotted: start location only."""
    steps = np.arange(1, 7)
    for k in kinds:
        line(ax, steps, FP[k], "ceiling", k, marker="o", markersize=4)
    fl = np.mean(np.concatenate([values(FP[k], "floor") for k in kinds]), 0)
    ax.plot(steps, fl, color=GRAY, ls=":", lw=1.5, label="start location only")
    ax.set(xlabel="future step", ylabel="decoding accuracy", ylim=(0, 1), xticks=steps, title="plan at the end of planning")


def swap_sweep(axs, SW, kinds=KINDS):
    """axs (2, len(kinds)). Top: own / new / neither plan against c. Bottom: median distance to the new state and to
    the own end-of-planning state (same-start spread; per-seed lines and geometric mean, log axis)."""
    c = np.asarray(SW[kinds[0]][0]["sweep_c"], dtype=float)
    for i, k in enumerate(kinds):
        ax = axs[0, i]
        for j, (name, ls) in enumerate([("own plan", "-"), ("new plan", "--"), ("neither", ":")]):
            line(ax, c, SW[k], "labels", k, reduce=lambda v, j=j: v[:, j], label=name, ls=ls)
        ax.set(title=LABEL[k], ylim=(-0.03, 1.03))
        ax = axs[1, i]
        for key, ls, name in [("d_own_med", "-", "to own end-of-planning state"), ("d_donor_med", "--", "to new state")]:
            v = np.maximum(values(SW[k], key), 1e-18)
            if len(v) > 1:
                for row in v:
                    ax.plot(c, row, color=COLOR[k], ls=ls, lw=0.6, alpha=0.35)
            ax.plot(c, np.exp(np.log(v).mean(0)), color=COLOR[k], ls=ls, lw=1.6, label=name)
        ax.set(xlabel="new reward strength c", yscale="log")
        ax.set_xscale("symlog", linthresh=0.01); ax.set_xlim(0, 1.05)
    axs[0, 0].set_ylabel("fraction of endpoints"); axs[1, 0].set_ylabel("median distance\n(same-start spread)")
    axs[0, -1].legend(fontsize=7); axs[1, -1].legend(fontsize=7)


# ---------------------------------------------------------------- end of planning (notebook 2)

def plan_decoding(ax, EP, kinds, cond):
    """Plan decoding from the start of planning (−6) to 15 steps after it (analysis.end_of_planning), cond "on"
    (own reward held on) or "off" (reward removed): end-of-planning decoders (solid) and decoders retrained at each
    time (dashed), mean over the 6 plan steps; grey dashed: chance (start location only); dotted: t = 0 and t = 6."""
    for k in kinds:
        t = np.concatenate([np.asarray(EP[k][0]["plan_t"], float), np.asarray(EP[k][0]["after_t"], float)])
        for dec, ls, lab in [("end", "-", LABEL[k]), ("time", "--", "_")]:
            v = np.stack([np.concatenate([np.asarray(r[f"plan_{dec}"]), np.asarray(r[f"{cond}_{dec}"])]).mean(-1)
                          for r in EP[k]])
            m, e = v.mean(0), (v.std(0, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0 * v[0])
            ax.plot(t, m, color=COLOR[k], ls=ls, lw=1.4, label=lab)
            if len(v) > 1:
                ax.fill_between(t, m - e, m + e, color=COLOR[k], alpha=0.15, lw=0)
    ax.axhline(np.mean([values(EP[k], "floor").mean() for k in kinds]), color=GRAY, ls="--", lw=1)
    for x in [0, 6]:
        ax.axvline(x, color="#555555", ls=":", lw=0.9)
    ax.set(xlabel="time since end of planning (steps)", ylabel="plan decoding accuracy", ylim=(0, 1.02),
           xlim=(-6.3, t[-1] + 0.3), xticks=[-6, -3, 0, 3, 6, 9, 12, 15])


def decoding_legend(ax, kinds, **kw):
    h = [Line2D([], [], color=COLOR[k], lw=2, label=LABEL[k]) for k in kinds] + [
        Line2D([], [], color="#444444", lw=1.4, label="decoder trained at end of planning"),
        Line2D([], [], color="#444444", lw=1.4, ls="--", label="decoder retrained at each time"),
        Line2D([], [], color=GRAY, lw=1, ls="--", label="chance (start location only)")]
    ax.legend(handles=h, fontsize=7, loc=kw.pop("loc", "upper left"), bbox_to_anchor=kw.pop("bbox_to_anchor", (1.01, 1)), **kw)


def same_start_distance(ax, EP, kinds, cond, floor=1e-6, log=True, ylim=None):
    """Mean distance (rates) between trials from the same start location, relative to its value at the end of
    planning, against time since then (analysis.end_of_planning); cond "on" or "off". log=True: log axis, floored at
    `floor`; log=False: linear axis (e.g. ylim=(0.98, 1.02) for the reward-on case, where it stays within 1%).
    Plain tick labels; the y-label sits at a fixed position, so figures of the same size save at the same size."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    rel = (lambda v: np.maximum(v / v[:, :1], floor)) if log else (lambda v: v / v[:, :1])
    for k in kinds:
        t = np.asarray(EP[k][0]["dist_t"], float)
        line(ax, t, EP[k], f"dist_{cond}", k, reduce=rel, lw=1.2)
    ax.axhline(1, color=GRAY, lw=0.8)
    ax.axvline(6, color="#555555", ls=":", lw=0.9)
    ax.set(xlabel="time since end of planning (steps)", ylabel="distance between same-start trials\n(relative to end of planning)",
           xlim=(0, t[-1]), xticks=[0, 3, 6, 9, 12, 15])
    if log:
        ax.set_yscale("log")
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_label_coords(-0.14, 0.5)


def unit_circle(ax, eigs, color, note=None):
    """Eigenvalues (rows: fixed points) in the complex plane with the unit circle. The points are rasterised in
    saved SVGs (many fixed points x N eigenvalues); the circle and text stay vector."""
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(th), np.sin(th), color=GRAY, lw=0.8, zorder=3)
    ev = np.asarray(eigs).ravel()
    ev = ev[np.isfinite(ev)]
    ax.scatter(ev.real, ev.imag, s=3, color=color, alpha=0.25, lw=0, rasterized=True)
    if note:
        ax.text(0, 0, note, ha="center", va="center", fontsize=7)
    a = np.abs(np.asarray(eigs))
    lim = max(1.15, 1.05 * np.nanmax(a)) if np.isfinite(a).any() else 1.15
    ax.set(aspect="equal", xlim=(-lim, lim), ylim=(-lim, lim), xlabel="Re λ")


# ---------------------------------------------------------------- push towards another plan (notebook 4)

def eps_scale(E):
    """Colour scale for push size eps (plasma without its palest yellow, as in problem set 1)."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    cmap = LinearSegmentedColormap.from_list("eps", plt.get_cmap("plasma")(np.linspace(0.05, 0.85, 256)))
    return cmap, Normalize(vmin=float(np.min(E)), vmax=float(np.max(E)))


def perturb_state_paths(ax, r, back_tol=0.01):
    """Example pair, reward held on (PC1-2 of firing rates). Grey dashed curve: the pushed states, eps = 0 to 1.5 (a
    straight push in the model's state coordinates, curved in rates); dots: each pushed state, coloured by eps; solid:
    its path afterwards. Open circle: i's fixed point (where returning paths end); open square: j's end-of-planning
    state (eps = 1); red x: where a path that does not return settles (distance to i's fixed point > back_tol at the
    end)."""
    E, Pp = np.asarray(r["eps"], float), np.asarray(r["ex_paths"])
    cmap, norm = eps_scale(E)
    ax.plot(*Pp[0, :, :2].T, color="#777777", ls="--", lw=1, zorder=1)
    for e_i, e in enumerate(E):
        col = cmap(norm(e))
        ax.plot(*Pp[:, e_i, :2].T, color=col, lw=1.2, zorder=2)
        ax.scatter(*Pp[0, e_i, :2], s=12, color=col, zorder=3)
    away = np.asarray(r["ex_dist"])[-1] > back_tol
    if away.any():
        ax.scatter(*Pp[-1, away, :2].T, s=60, marker="x", color=FP_RED, linewidths=1.3, zorder=5)
    ax.scatter(*np.asarray(r["ex_fp_own"])[:2], s=70, facecolor="white", edgecolor="#222222", lw=1.2, zorder=4)
    ax.scatter(*np.asarray(r["ex_x_other"])[:2], s=70, marker="s", facecolor="white", edgecolor="#222222", lw=1.2, zorder=4)
    var = np.asarray(r["ex_var"])
    ax.set(xlabel=f"PC1 ({var[0]:.0%})", ylabel=f"PC2 ({var[1]:.0%})", xticks=[], yticks=[])


def push_legend(fig, **kw):
    h = [Line2D([], [], color="#777777", ls="--", lw=1, label="pushed states (ε = 0 to 1.5)"),
         Line2D([], [], color=eps_scale([0, 1])[0](0.5), lw=1.2, marker="o", markersize=3, label="path after the push"),
         Line2D([], [], color="#222222", marker="o", markerfacecolor="white", ls="", markersize=7, label="own fixed point (trial i)"),
         Line2D([], [], color="#222222", marker="s", markerfacecolor="white", ls="", markersize=7,
                label="other trial's end-of-planning state (ε = 1)"),
         Line2D([], [], color=FP_RED, marker="x", markeredgewidth=1.3, ls="", markersize=7, label="where a path settles instead")]
    fig.legend(handles=h, fontsize=7, **kw)


def perturb_distance(ax, r, floor=1e-8):
    """Example pair, reward held on: distance to the own fixed point (same-start spreads) against time since the push,
    coloured by eps; log axis."""
    E = np.asarray(r["eps"], float)
    cmap, norm = eps_scale(E)
    t, D = np.asarray(r["ex_t"], float), np.maximum(np.asarray(r["ex_dist"]), floor)
    for e_i, e in enumerate(E):
        ax.plot(t, D[:, e_i], color=cmap(norm(e)), lw=1.1)
    ax.set(yscale="log", xlabel="time since the push (steps)", ylabel="distance to own fixed point\n(same-start spread)",
           xlim=(0, t[-1]))


def perturb_population(ax, PP, kind):
    """All pairs of all seeds: fraction of pairs whose behaviour follows the own path (solid), the other trial's path
    (dashed) or neither (dotted), against push size; black dash-dot: fraction whose state, with the reward held on,
    does not return to the own fixed point; thin: own path after a random push of the same size."""
    E = np.asarray(PP[kind][0]["eps"], float)
    frac = lambda key, val: np.stack([(np.asarray(r[key]) == val).mean(1) for r in PP[kind]])
    for key, val, ls, lab in [("outcome_towards", 0, "-", "own path"), ("outcome_towards", 1, "--", "other trial's path"),
                              ("outcome_towards", 2, ":", "neither")]:
        v = frac(key, val)
        m, e = v.mean(0), (v.std(0, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0 * v[0])
        ax.plot(E, m, color=COLOR[kind], ls=ls, lw=1.5, label=lab)
        if len(v) > 1:
            ax.fill_between(E, m - e, m + e, color=COLOR[kind], alpha=0.15, lw=0)
    v = frac("outcome_random", 0)
    ax.plot(E, v.mean(0), color=COLOR[kind], lw=0.8, alpha=0.5, label="own path, random push")
    v = np.stack([1 - np.nanmean(np.asarray(r["returned_towards"], float), 1) for r in PP[kind]])
    ax.plot(E, v.mean(0), color="#222222", ls="-.", lw=1.2, label="state left own fixed point\n(reward held on)")
    ax.set(xlabel="push size ε (1 = the other trial's state)", ylabel="fraction of pairs", ylim=(-0.03, 1.03),
           title=LABEL[kind])


# ---------------------------------------------------------------- plan decoding against phase (notebooks 2 and 3)

def phase_profile(ax, PD, kinds, which):
    """Plan decoding against the phase within the step (analysis.phase_decoding): which = "off" (reward removed,
    averaged over the steps after removal) or "exec" (execution, averaged over the 6 steps, remaining plan steps).
    Solid: end-of-planning decoders; dashed: decoders retrained at each time; grey dashed: chance."""
    for k in kinds:
        R = [r for r in PD[k] if len(r)]
        if not R:
            continue
        for dec, ls, lab in [("end", "-", LABEL[k]), ("time", "--", "_")]:
            if which == "off":
                v = np.stack([np.asarray(r[f"off_{dec}"]).mean(-1).reshape(-1, 10).mean(0) for r in R])
            else:
                v = np.stack([np.asarray(r[f"exec_{dec}"]).mean(0) for r in R])
            m, e = v.mean(0), (v.std(0, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0 * v[0])
            ph = np.arange(1, 11)
            ax.plot(ph, m, color=COLOR[k], ls=ls, lw=1.4, marker="o", markersize=3, label=lab)
            if len(v) > 1:
                ax.fill_between(ph, m - e, m + e, color=COLOR[k], alpha=0.15, lw=0)
    key = "off_floor" if which == "off" else "exec_floor"
    ax.axhline(np.mean([np.mean(r[key]) for k in kinds for r in PD[k] if len(r)]), color=GRAY, ls="--", lw=1)
    ax.set(xlabel="phase within the step (RNN iteration; STA: tenths of a step)", ylabel="plan decoding accuracy",
           ylim=(0, 1.02), xticks=range(1, 11), xlim=(0.6, 10.4))
