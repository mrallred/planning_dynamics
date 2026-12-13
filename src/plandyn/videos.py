"""Videos of the network trajectories (notebooks/5_videos.ipynb).

all_models     the four models side by side (STA, STA + memory, working-memory RNN, continual RNN): planning, then
               the reward held on ("on"), the reward removed ("off"), or the trial as trained ("execution"); 2D or
               3D principal components. Reads results/analysis/<model>/trajectories.npz (or execution.npz); no PyTorch.
               -> results/animations/<reward_on|reward_off|execution>_all_models[_3d].mp4
long_reward_off  one working-memory network with the reward removed for a long time (default 2,000 steps), to see
               whether its rhythm settles onto a limit cycle or keeps contracting. Needs PyTorch and the models.
               -> results/animations/single/planning_only_<seed>_reward_off_long.mp4, and the per-step amplitude and
               spread in results/analysis/planning_only_<seed>/reward_off_long.npz
Both need ffmpeg (e.g. conda install -c conda-forge ffmpeg).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation

from . import paths

KINDS = [("sta", "STA"), ("sta_memory", "STA + memory"), ("planning_only", "working memory RNN"), ("continual", "continual RNN")]
PLAN_STEPS, FRAMES_PER_STEP = 6, 10                              # one frame per RNN iteration
TAIL, FPS, PAUSE_S, END_S = 8, 10, 1.5, 1.5
CONDITIONS = {"on": ("reward_held", "reward held on", "reward_on_all_models", 5),
              "off": ("reward_off", "reward removed", "reward_off_all_models", 5),
              "execution": ("traj", "execution", "execution_all_models", 6)}
WRITER = dict(codec="libx264", extra_args=["-preset", "veryfast", "-pix_fmt", "yuv420p", "-crf", "20"])


def _style():
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica", "TeX Gyre Heros", "Arial", "DejaVu Sans"], "font.size": 10})


def _load(kind, condition, D):
    """(frames, trials, D): planning then the condition, sampled once per RNN-iteration equivalent (1/10 step)."""
    key, _, _, after_steps = CONDITIONS[condition]
    root = paths.data_root() / "analysis"
    name = "execution.npz" if condition == "execution" else "trajectories.npz"
    f = root / kind / name
    if not f.exists():
        f = sorted(root.glob(f"{kind}_seed*/{name}"))[0]          # first model of the kind
    r = np.load(f, allow_pickle=True)
    if condition == "execution":                                   # whole trial, own condition (analysis.execution)
        X, t = r["traj"][..., :D], np.asarray(r["traj_t"])
        P, H = X[t <= 0], X[t > 0]
        k = (len(P) - 1) // (PLAN_STEPS * FRAMES_PER_STEP)
        H = H[k - 1::k]                                            # H starts one sample after the end of planning
    else:
        P, H = r[f"{key}_planning"][..., :D], r[key][..., :D]
        k = (len(P) - 1) // (PLAN_STEPS * FRAMES_PER_STEP)         # samples per frame: 1 (RNN), 4 (STA)
        H = H[::k][1:]                                             # H starts at the end-of-planning state
    P = P[::k][:PLAN_STEPS * FRAMES_PER_STEP + 1]
    return np.concatenate([P, H[:after_steps * FRAMES_PER_STEP]])


def all_models(condition="on", dims=2):
    """The four models side by side, 10 trials from one start location (first model of each kind; panels aligned by
    planning step, counter in RNN iterations). condition: "on", "off" or "execution"; dims: 2 or 3 (3D with a slow
    rotation). Returns the path of the video."""
    _style()
    D = dims
    _, after_label, name, _ = CONDITIONS[condition]
    out = paths.data_root() / "animations" / f"{name}{'_3d' if D == 3 else ''}.mp4"
    data = [_load(k, condition, D) for k, _ in KINDS]
    n_plan = PLAN_STEPS * FRAMES_PER_STEP                          # frame index of the end of planning
    n = len(data[0])
    cols = [plt.cm.tab10(j % 10) for j in range(data[0].shape[1])]

    def put(line, pts):
        pts = np.zeros((0, D)) if pts is None else pts
        if D == 3:
            line.set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
        else:
            line.set_data(pts[:, 0], pts[:, 1])

    fig = plt.figure(figsize=(13, 3.6) if D == 2 else (14, 4.2))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.82 if D == 2 else 0.86, bottom=0.08 if D == 2 else 0.02,
                        wspace=0.12 if D == 2 else 0.0)
    axs = [fig.add_subplot(1, len(KINDS), i + 1, **({"projection": "3d"} if D == 3 else {})) for i in range(len(KINDS))]
    tails, heads, ends = [], [], []
    for ax, X, (_, title) in zip(axs, data, KINDS):
        lo, hi = X.reshape(-1, D).min(0), X.reshape(-1, D).max(0)
        pad = 0.08 * (hi - lo)
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("PC1", labelpad=-8 if D == 3 else 4); ax.set_ylabel("PC2", labelpad=-8 if D == 3 else 2)
        if D == 3:
            ax.set_zlim(lo[2] - pad[2], hi[2] + pad[2]); ax.set_zticks([]); ax.set_zlabel("PC3", labelpad=-8)
            ax.computed_zorder = False
            ax.set_box_aspect(None, zoom=0.78)                     # room for the PC3 label
            for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
                pane.set_facecolor((0.97, 0.97, 0.97, 1.0))
        else:
            for sp in ["top", "right"]:
                ax.spines[sp].set_visible(False)
        ax.set_title(title, fontsize=11)
        ax.plot(*X[0, 0], "o", color="black", markersize=4, zorder=5)               # shared initial state
        tails.append([ax.plot(*[[]] * D, color=c, lw=1.8, zorder=2)[0] for c in cols])
        heads.append([ax.plot(*[[]] * D, "o", color=c, markeredgecolor="#222", markersize=5, zorder=4)[0] for c in cols])
        ends.append([ax.plot(*[[]] * D, "o", mfc="none", mec=c, markersize=9, mew=1.2, zorder=3)[0] for c in cols])
        for j, c in enumerate(cols):                                                  # faint full path
            ax.plot(*X[:, j].T, color=c, lw=0.5, alpha=0.15, zorder=0)
    counter = fig.text(0.5, 0.95, "", ha="center", va="center", fontsize=12)
    marker = fig.text(0.5, 0.895, "", ha="center", va="center", fontsize=10, color="#c8202a")
    order = list(range(n_plan + 1)) + [n_plan] * int(PAUSE_S * FPS) + list(range(n_plan + 1, n)) + [n - 1] * int(END_S * FPS)

    def update(k):
        f = order[k]
        for X, T, Hd, E in zip(data, tails, heads, ends):
            for j in range(X.shape[1]):
                put(T[j], X[max(0, f - TAIL):f + 1, j])
                put(Hd[j], X[f:f + 1, j])
                put(E[j], X[n_plan:n_plan + 1, j] if f >= n_plan else None)
        if D == 3:
            for ax in axs:
                ax.view_init(elev=25, azim=-70 + 35 * k / len(order))                 # slow rotation, 35 degrees
        counter.set_text(f"iteration {f}")
        marker.set_text("end of planning (6 steps)" if n_plan <= f < n_plan + 2 * FRAMES_PER_STEP else
                        (after_label if f >= n_plan + 2 * FRAMES_PER_STEP else ""))
        return [counter, marker]

    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, update, frames=len(order)).save(out, dpi=150, writer=FFMpegWriter(fps=FPS, **WRITER))
    plt.close(fig)
    return out


def long_reward_off(seed=None, n_steps=2000, n_frames=360, fps=20, trail=2, faint=20):
    """One working-memory network (seed, e.g. "seed33"; default the first) with the reward removed for n_steps steps,
    noiseless, 10 trials from the start location with most trials (as analysis.trajectories). Left: PC1-2 of the
    firing rates (basis fit to states sampled over the whole run), the last `trail` steps of each trial bright and the
    last `faint` steps faint. Right: per step, the rhythm's amplitude (mean distance of the rates from their mean over
    that step, relative to the mean's norm; mean over trials) and the mean distance between the trials, against steps
    since removal (log axis). Frames are log-spaced in time. Returns the path of the video."""
    import torch
    from . import analysis as A, fixedpoints as fp

    _style()
    model = next(m for m in A.models("planning_only") if seed is None or f"/{seed}/" in m)
    tag = A.tag(model)
    dyn, env = A.load(model, 1000, 0)
    d = dyn.run_trials(env, "planning_only")
    _, _, ids = A._pick(d["start"].numpy(), d["optimal_plan"].numpy(), 10)
    u = dyn.prepare(fp.scale_reward(env, d["obs_end"][ids], 0.0))
    its = A._iters_per_step(dyn)
    T = n_steps * its

    def run(every):
        x = d["x_end"][ids].clone()
        yield 0, x
        with torch.no_grad():
            for t in range(1, T + 1):
                x = dyn.F(x, u)
                if t % every == 0:
                    yield t, x

    S = torch.cat([dyn.rates(x) for _, x in run(7)]).numpy()      # every 7 iterations: all phases
    mu = S.mean(0)
    _, sv, Vt = np.linalg.svd(S - mu, full_matrices=False)
    var = sv ** 2 / (sv ** 2).sum()
    Pr, amp, spread, buf = [], [], [], []
    for t, x in run(1):
        r = dyn.rates(x)
        Pr.append((r.numpy() - mu) @ Vt[:2].T)
        if t > 0:
            buf.append(r)
            if len(buf) == its:
                W = torch.stack(buf)
                m = W.mean(0)
                amp.append(((W - m).norm(dim=-1).mean(0) / m.norm(dim=-1)).mean().item())
                spread.append(torch.pdist(m).mean().item())
                buf = []
    Pr, amp, spread = np.stack(Pr), np.array(amp), np.array(spread)
    steps = np.arange(1, n_steps + 1)
    np.savez(paths.data_root() / "analysis" / tag / "reward_off_long.npz", steps=steps, amp=amp, spread=spread, var=var[:3])
    print(f"amplitude, first and last 10 steps: {amp[:10].mean():.3f}, {amp[-10:].mean():.3f} | "
          f"spread: {spread[:10].mean():.3f}, {spread[-10:].mean():.3f}")

    frame_t = np.unique(np.round(np.logspace(np.log10(its), np.log10(T), n_frames)).astype(int))
    cols = [plt.cm.tab10(j % 10) for j in range(Pr.shape[1])]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw=dict(width_ratios=[1, 1.15]))
    fig.subplots_adjust(left=0.05, right=0.97, top=0.84, bottom=0.14, wspace=0.3)
    lo, hi = Pr.reshape(-1, 2).min(0), Pr.reshape(-1, 2).max(0)
    pad = 0.06 * (hi - lo)
    ax.set(xlim=(lo[0] - pad[0], hi[0] + pad[0]), ylim=(lo[1] - pad[1], hi[1] + pad[1]), xticks=[], yticks=[],
           xlabel=f"PC1 ({var[0]:.0%})", ylabel=f"PC2 ({var[1]:.0%})")
    faint_l = [ax.plot([], [], color=c, lw=0.6, alpha=0.25)[0] for c in cols]
    bright = [ax.plot([], [], color=c, lw=1.8)[0] for c in cols]
    heads = [ax.plot([], [], "o", color=c, markeredgecolor="#222", markersize=5)[0] for c in cols]
    sp_scaled = spread / spread[0] * amp[0]
    ax2.plot(steps, amp, color="#f47230", lw=1.4, label="rhythm amplitude (relative)")
    ax2.plot(steps, sp_scaled, color="#555555", lw=1.2, ls="--", label="distance between trials (scaled to start at the amplitude)")
    ax2.set(xscale="log", xlabel="steps since reward removal", ylim=(0, max(amp.max(), sp_scaled.max()) * 1.15), xlim=(1, n_steps))
    ax2.legend(fontsize=8, loc="lower left")
    now = ax2.axvline(1, color="#c8202a", lw=1)
    fig.suptitle(f"working memory ({tag}), reward removed", fontsize=11, y=0.97)
    counter = fig.text(0.27, 0.9, "", ha="center", fontsize=10)

    def update(k):
        t = frame_t[k]
        for j in range(Pr.shape[1]):
            faint_l[j].set_data(*Pr[max(0, t - faint * its):t + 1, j].T)
            bright[j].set_data(*Pr[max(0, t - trail * its):t + 1, j].T)
            heads[j].set_data(Pr[t:t + 1, j, 0], Pr[t:t + 1, j, 1])
        now.set_xdata([t / its, t / its])
        counter.set_text(f"iteration {t:,}  (step {t / its:,.0f})")
        return faint_l + bright + heads + [now, counter]

    out = paths.data_root() / "animations" / "single" / f"planning_only_{tag.split('_')[-1]}_reward_off_long.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, update, frames=len(frame_t)).save(out, dpi=150, writer=FFMpegWriter(fps=fps, **WRITER))
    plt.close(fig)
    return out
