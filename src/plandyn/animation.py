"""Animated 3D trajectories: the trial as in training, and reward removed / new reward after planning."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.lines import Line2D


def animate(T, condition, path, title, tail_tau=2.0, fps=12, pause_s=1.5):
    """Writes an mp4 of T["planning"] followed by T[condition] ("reward_off": reward removed, or "reward_on":
    new reward), projected onto the top three principal components of the post-planning states."""
    P, X = T["planning"], T[condition]
    dt = float(T["every_tau"])
    N = X.shape[-1]
    A = X.reshape(-1, N)
    mu = A.mean(0)
    _, sv, Vt = np.linalg.svd(A - mu, full_matrices=False)
    proj = lambda r: (r - mu) @ Vt[:3].T
    var = sv ** 2 / (sv ** 2).sum()
    phase = {"reward_held": "own reward held on", "reward_off": "reward removed", "reward_on": "new reward"}[condition]
    n_plan = len(P)

    def label(f):
        if f < n_plan:
            return f"planning (reward on)\nt = {f * dt:5.1f}τ"
        return f"{phase}\ntime after planning = {(f - n_plan + 1) * dt:5.1f}τ"

    ref = proj(T["reference"]) if condition == "reward_on" else None
    return render(proj(P), proj(X), var, path, title, label, f"after planning, last {tail_tau:g}τ",
                  reference=ref, tail=max(1, int(round(tail_tau / dt))), fps=fps, pause_s=pause_s)


def animate_execution(E, path, title, fps=12, pause_s=1.5):
    """Writes an mp4 of a model's trial as in training, from analysis.execution(): planning, then the 6 actions,
    in the projection saved with it (fit to the whole trial). Tails cover the last 2 tau."""
    t, P = np.asarray(E["traj_t"]), np.asarray(E["traj"])
    n_plan = int(np.sum(t <= 0))
    cond = "no reward input" if str(E["condition"]) == "planning_only" else "reward input"

    def label(f):
        if f < n_plan:
            return f"planning (reward input)\nplanning step {min(int(np.floor(t[f])) + 7, 6)} of 6"
        return f"execution ({cond})\naction {min(int(np.ceil(t[f])), 6)} of 6"

    return render(P[:n_plan], P[n_plan - 1:], np.asarray(E["traj_var"]), path, title, label,
                  "execution, last 2τ", tail=10, fps=fps, pause_s=pause_s)


def render(PP, XX, var, path, title, label, after_label, reference=None, tail=10, fps=12, pause_s=1.5):
    """Animates projected trajectories: PP (planning) then XX (after planning, starting at the end-of-planning
    state), both (time, trials, 3). Each trial is a dot with a tail; the video holds still for pause_s at the end
    of planning. label(f) gives the title's second part for frame f of the concatenated sequence."""
    n = XX.shape[1]
    seq = np.concatenate([PP, XX[1:]])
    n_plan = len(PP)
    cols = [plt.cm.tab10(j % 10) for j in range(n)]
    lo, hi = seq.reshape(-1, 3).min(0), seq.reshape(-1, 3).max(0)

    with matplotlib.rc_context({"figure.dpi": 120}):
        fig = plt.figure(figsize=(6.4, 5.6))
        ax = fig.add_subplot(projection="3d")
        ax.computed_zorder = False
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]),
               xlabel=f"PC1 ({var[0]:.0%})", ylabel=f"PC2 ({var[1]:.0%})", zlabel=f"PC3 ({var[2]:.0%})")
        ax.scatter(*PP[0, 0], s=12, color="black", depthshade=False, zorder=5)
        for j in range(n):
            ax.plot(*XX[:, j].T, color=cols[j], lw=0.4, alpha=0.12, zorder=0)
        handles = [Line2D([], [], color="black", marker="o", markersize=4, ls="", label="initial state"),
                   Line2D([], [], color="#9a9a9a", lw=2, label="planning"),
                   Line2D([], [], color=cols[0], lw=2, label=f"{after_label} (one colour per trial)")]
        if reference is not None:
            ax.scatter(*reference, s=250, marker="*", color="#222222", edgecolor="white", depthshade=False, zorder=4)
            handles.append(Line2D([], [], color="#222222", marker="*", markersize=11, ls="", label="end of planning, trial with the new reward"))
        fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False)
        tails = [ax.plot([], [], [], color=cols[j], lw=2, zorder=2)[0] for j in range(n)]
        heads = [ax.plot([], [], [], "o", color=cols[j], markeredgecolor="#222", markersize=5, zorder=3)[0] for j in range(n)]
        text = ax.set_title("")
        n_pause = int(round(pause_s * fps))
        order = list(range(n_plan)) + [n_plan - 1] * n_pause + list(range(n_plan, len(seq)))

        def update(k):
            f = order[k]
            for j in range(n):
                seg = seq[max(0, f - tail):f + 1, j]
                tails[j].set_data_3d(seg[:, 0], seg[:, 1], seg[:, 2])
                tails[j].set_color("#9a9a9a" if f < n_plan else cols[j])
                heads[j].set_data_3d([seq[f, j, 0]], [seq[f, j, 1]], [seq[f, j, 2]])
            paused = n_plan <= k < n_plan + n_pause
            text.set_text(f"{title}: " + ("end of planning" if paused else label(f)))
            ax.view_init(elev=22, azim=-58 + 0.25 * f)
            return tails + heads

        anim = FuncAnimation(fig, update, frames=len(order))
        anim.save(path, writer=FFMpegWriter(fps=fps, codec="libx264",
                                            extra_args=["-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "23"]))
        plt.close(fig)
    return path
