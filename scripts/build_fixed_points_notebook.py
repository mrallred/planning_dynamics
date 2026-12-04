"""Builds notebooks/fixed_points.ipynb (the unexecuted template)."""
import sys
import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Fixed-point analysis

Implements the report's Methods: **Plan decoding**, **Fixed and slow points**, **Reward-off test**, **Reward-on test** (with the reward-scaling sweep). All logic lives in `plandyn.fixedpoints`; this notebook runs it and shows the results.

Run it for one model at a time by setting `MODEL` below, or with `python scripts/run_fixed_points.py <model>`, which saves an executed copy per model. Currently: the two handcrafted references, `"sta"` (expected: hypothesis ii) and `"sta_memory"` (expected: i)."""))

cells.append(code("""# parameters
MODEL = "sta"            # "sta" | "sta_memory"
SEED = 0                 # sets the maze and the trials
N_TRIALS = 1000          # analysis trials
N_DECODER_TRIALS = 1000  # separate trials for training the decoders
N_TAU_LONG = 2000        # long run, in time constants
N_TAU_RELAX = 400        # reward-on relaxation, in time constants
SWEEP_C = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]   # denser near 0, where stored plans can give way
SWEEP_N_STARTS = 4       # start locations included in the sweep (one reference trial each)
Q_TOL = 1e-12            # q below this: fixed point; above: slow point
D_TOL = 1e-2             # distance (firing rates) for "same state"
EIG_TOL = 1e-6           # |λ| within this of 1 counts as marginal (neutral direction)
N_TAU_TRAJ = 200         # length of the trajectories shown in section 5c\""""), )
cells[-1].metadata["tags"] = ["parameters"]

cells.append(code("""import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from IPython.display import Markdown, display
from plandyn import fixedpoints as fp, paths

torch.manual_seed(SEED); np.random.seed(SEED)
OUT = paths.data_root() / "analysis" / MODEL
OUT.mkdir(parents=True, exist_ok=True)

COL = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "gray": "#8c8c8c"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "lines.linewidth": 2, "lines.markersize": 7,
                     "legend.frameon": False, "font.size": 10, "figure.dpi": 110})

def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)

env = fp.make_env(N_TRIALS, seed=SEED)                      # one fixed maze for everything below
dyn = fp.STADynamics(env, kappa=1.0 if MODEL == "sta_memory" else 0.0)
A = env.adjacency[0]
print(f"{MODEL}: {dyn.N} units, tau = {dyn.tau:g} iterations; results -> {OUT}")"""))

cells.append(md("""## 1. Trials and task performance

One batch of trials per condition, planning fixed at 6 steps, greedy actions, noise as in pysta. Task accuracy = fraction of execution steps on which the chosen move is optimal. For a handcrafted network the planning phase is identical in both conditions, so the end-of-planning states used below come from the planning-only batch (which also gives the state after execution step 0, with reward input already off)."""))

cells.append(code("""t0 = time.time()
trials = {c: dyn.run_trials(env, c, record_every_tau=(2 if c == "planning_only" else None))
          for c in ["continual", "planning_only"]}
dec_trials = dyn.run_trials(env, "planning_only")          # separate trials, same maze, for the decoders
d = trials["planning_only"]
start, opt = d["start"].numpy(), d["optimal_plan"].numpy()
print(f"{time.time() - t0:.0f} s")
display(Markdown("| condition | task accuracy |\\n|---|---|\\n" +
                 "\\n".join(f"| {c} | {trials[c]['accuracy']:.3f} |" for c in trials)))"""))

cells.append(md("""## 2. Plan decoding

One L2-regularised logistic regression per future step δ, from firing rates at the end of planning to the location δ steps ahead on the optimal path (regularisation chosen by 5-fold cross-validation on the decoder trials). Checks:
- **held-out accuracy vs δ** on the analysis trials (planning horizon);
- **read-off check**: decoded plan vs the most active unit in each subspace (STA only);
- **transfer check**: decoding the state after execution step 0 in planning-only trials (reward input off, agent not yet moved);
- **confidence threshold**: 5th percentile of the lowest per-step confidence among correctly decoded held-out trials. Points below it are counted as encoding no plan."""))

cells.append(code("""t0 = time.time()
dec = fp.PlanDecoders(L=env.num_locs).fit(dyn.rates(dec_trials["x_end"]), dec_trials["optimal_plan"])
r_end = dyn.rates(d["x_end"])
thr = dec.choose_threshold(r_end, opt)
base_plan, base_conf, base_ok = dec.decode(r_end, thr)                     # each trial's baseline plan
exec_plan, exec_conf, exec_ok = dec.decode(dyn.rates(d["x_exec0"]), thr)
readout = dyn.readout_plan(d["x_end"]).numpy()
print(f"decoders fitted in {time.time() - t0:.0f} s; confidence threshold {thr:.3f}")
print(f"read-off check: decoded == most active unit for {(base_plan == readout).mean():.3f} of steps "
      f"({(base_plan == readout).all(1).mean():.3f} of whole plans)")
print(f"end-of-planning states with a decodable plan: {base_ok.mean():.3f}; after reward removal (exec step 0): {exec_ok.mean():.3f}")

delta = np.arange(1, opt.shape[1] + 1)
fig, ax = plt.subplots(figsize=(4.2, 3))
ax.plot(delta, (base_plan == opt).mean(0), "o-", color=COL["blue"], label="end of planning")
ax.plot(delta, (exec_plan == opt).mean(0), "o--", color=COL["orange"], label="after reward removed (exec. step 0)")
ax.set(xlabel="future step δ", ylabel="decoding accuracy (optimal path)", ylim=(0, 1.02), title=f"{MODEL}: plan decoding")
ax.legend(loc="lower left"); save(fig, "decoding"); plt.show()"""))

cells.append(md("""## 3. Fixed and slow points (reward off)

Reward input removed, location and walls kept. From each end-of-planning state: 10τ of noiseless dynamics, then minimise q = ½‖F(x) − x‖² (speed measured on firing rates for the STA). Each point is **fixed** (q < `Q_TOL`) or **slow**. From each point the dynamics are then run for `N_TAU_LONG` τ (stopping early once nothing moves): the **endpoint** is the attractor the point leads to. A point's **plan persists** if it is decodable both at the point and at the endpoint, and unchanged. Stability is classified from the Jacobian's eigenvalues at the endpoints, which are exact fixed points: **stable** (all |λ| < 1), **marginal** (largest |λ| = 1 within `EIG_TOL`: a neutral direction with no restoring force, as in an integrator or line attractor), or **unstable** (some |λ| > 1). Stable and marginal endpoints both hold their state; fixed points that move away during the long run are checked for saddles."""))

cells.append(code("""t0 = time.time()
u_off = dyn.prepare(fp.scale_reward(env, d["obs_end"], 0.0))
x_pt, q = fp.find_fixed_points(dyn, d["x_end"], u_off)
x_long, t_long = fp.relax(dyn, x_pt, u_off, n_tau=N_TAU_LONG)
r_pt, r_long = dyn.rates(x_pt), dyn.rates(x_long)
pt_plan, _, pt_ok = dec.decode(r_pt, thr)
long_plan, long_conf, long_ok = dec.decode(r_long, thr)
moved = (r_long - r_pt).norm(dim=1).numpy()
persistent = pt_ok & long_ok & (pt_plan == long_plan).all(1)               # plan decodable and unchanged
q_long = fp.speed(dyn, x_long, u_off).numpy()
rho = fp.jacobian_eigs(dyn, x_long, u_off).abs().max(1).values.numpy()     # spectral radius at endpoints
exact = q_long < Q_TOL
stable = exact & (rho < 1 - EIG_TOL)
marginal = exact & (np.abs(rho - 1) <= EIG_TOL)
unstable = exact & (rho > 1 + EIG_TOL)
holds = stable | marginal                                                    # endpoint holds its state
is_fixed = (q < Q_TOL).numpy()
# fixed points that did not persist are candidate saddles: check their own Jacobian
cand = np.where(is_fixed & (moved > D_TOL))[0]
saddle = np.zeros(len(q), bool)
if len(cand):
    saddle[cand] = fp.jacobian_eigs(dyn, x_pt[cand], u_off[cand]).abs().max(1).values.numpy() > 1 + EIG_TOL
print(f"{time.time() - t0:.0f} s; long run stopped after {t_long} tau")
display(Markdown(f\"\"\"| | fraction of points |
|---|---|
| fixed (q < {Q_TOL:g}) | {is_fixed.mean():.3f} |
| slow | {(~is_fixed).mean():.3f} |
| moved during the long run (median distance, rates) | {np.median(moved):.2g} |
| endpoint stable (all \\\\|λ\\\\| < 1) | {stable.mean():.3f} |
| endpoint marginal (largest \\\\|λ\\\\| = 1) | {marginal.mean():.3f} |
| endpoint unstable (some \\\\|λ\\\\| > 1) | {unstable.mean():.3f} |
| saddle (fixed, moved away, some \\\\|λ\\\\| > 1) | {saddle.mean():.3f} |
| endpoint with a decodable plan | {long_ok.mean():.3f} |
| plan persists (decodable, unchanged) | {persistent.mean():.3f} |\"\"\"))

fig, axs = plt.subplots(1, 2, figsize=(8, 2.8))
axs[0].hist(np.log10(q.numpy() + 1e-30), bins=40, color=COL["blue"])
axs[0].axvline(np.log10(Q_TOL), color=COL["gray"], ls="--", lw=1); axs[0].text(np.log10(Q_TOL), axs[0].get_ylim()[1]*0.9, " Q_TOL", color="#555")
axs[0].set(xlabel="log10 q at the points found", ylabel="points", title="speed")
axs[1].hist(rho, bins=40, color=COL["blue"])
axs[1].axvline(1, color=COL["gray"], ls="--", lw=1); axs[1].text(1, axs[1].get_ylim()[1]*0.9, " |λ| = 1", color="#555")
axs[1].set(xlabel="max |λ| at the long-run endpoint", title="stability")
save(fig, "fixed_points"); plt.show()"""))

cells.append(md("""## 4. Reward-off test

Per start location, as a function of the number of trials sampled: distinct **decodable plans** that persist at endpoints that hold their state (stable or marginal), distinct **held states** (those endpoints clustered within `D_TOL`), and distinct **optimal plans** among the same trials. (i) predicts the plan count tracks the optimal-plan count and each point keeps its trial's baseline plan; (ii) predicts about one state per start location, with no decodable plan."""))

cells.append(code("""good = holds                       # endpoint holds its state (stable or marginal)
ok = holds & persistent             # ...with a decodable plan that persisted
labels = fp.cluster(r_long, D_TOL)
ns = [n for n in [10, 30, 100, 300] if n < N_TRIALS] + [N_TRIALS]
plans_n, opt_n = fp.count_curve(start, long_plan, ok, opt, ns)
states_n, _ = fp.count_curve(start, labels[:, None], good, opt, ns)
keeps = ((long_plan == base_plan).all(1) & ok & base_ok).sum() / max(base_ok.sum(), 1)
print(f"points keeping their trial's whole baseline plan: {keeps:.3f}")
display(Markdown("| trials sampled | distinct optimal plans / start | persistent decodable plans / start | distinct held states / start |\\n|---|---|---|---|\\n" +
                 "\\n".join(f"| {n} | {o:.1f} | {p:.1f} | {s:.1f} |" for n, o, p, s in zip(ns, opt_n, plans_n, states_n))))

fig, axs = plt.subplots(1, 2, figsize=(8.4, 3))
axs[0].plot(ns, opt_n, "o--", color=COL["gray"], label="distinct optimal plans")
axs[0].plot(ns, plans_n, "o-", color=COL["blue"], label="persistent decodable plans")
axs[0].plot(ns, states_n, "o-", color=COL["orange"], label="distinct held states")
axs[0].set(xscale="log", xlabel="trials sampled", ylabel="count per start location", title=f"{MODEL}: reward off")
axs[0].legend(loc="upper left")
sel_r = good & base_ok
retained = (long_plan == base_plan)[sel_r].mean(0) if sel_r.any() else np.zeros(len(delta))
axs[1].plot(delta, retained, "o-", color=COL["orange"])
axs[1].set(xlabel="future step δ", ylabel="endpoint matches trial's baseline plan", ylim=(0, 1.02),
           title="plan retained at each step (reward off)")
save(fig, "reward_off"); plt.show()"""))

cells.append(md("""## 5. Reward-on test

For each start location: one reference trial; its full input (reward on) is applied to the end-of-planning states of all other trials from that location, which then relax for up to `N_TAU_RELAX` τ. Each endpoint is **own** (keeps its baseline plan, which the reference reward does not favour), **favoured** (a path the reference reward favours: top 1% of all valid paths from that start), or **neither**."""))

cells.append(code("""t0 = time.time()
rng = np.random.default_rng(SEED)
idx_start, idx_ref = [], []
for s in np.unique(start):
    ids = np.where((start == s) & base_ok)[0]
    if len(ids) < 5:
        continue
    ref = rng.choice(ids)
    others = ids[ids != ref]
    idx_start += list(others); idx_ref += [ref] * len(others)
idx_start, idx_ref = np.array(idx_start), np.array(idx_ref)
x_on, t_on = fp.relax(dyn, d["x_end"][idx_start], dyn.prepare(d["obs_end"][idx_ref]), n_tau=N_TAU_RELAX)
end_plan, _, end_ok = dec.decode(dyn.rates(x_on), thr)
label, rank = fp.classify_endpoints(end_plan, end_ok, base_plan[idx_start], d["start"][idx_ref], d["rews"][idx_ref], A)
_, rank_own = fp.classify_endpoints(base_plan[idx_start], np.ones(len(idx_start), bool), base_plan[idx_start],
                                    d["start"][idx_ref], d["rews"][idx_ref], A)
frac = {k: (label == k).mean() for k in ["own", "favoured", "neither"]}
same_ref = (end_plan == base_plan[idx_ref]).all(1).mean()
print(f"{len(idx_start)} endpoints, {time.time() - t0:.0f} s, relaxed {t_on} tau")
display(Markdown("| own | favoured | neither | = reference trial's plan |\\n|---|---|---|---|\\n" +
                 f"| {frac['own']:.3f} | {frac['favoured']:.3f} | {frac['neither']:.3f} | {same_ref:.3f} |"))

fig, axs = plt.subplots(1, 2, figsize=(8.4, 2.8))
axs[0].bar(["own", "favoured", "neither"], [frac["own"], frac["favoured"], frac["neither"]],
           color=[COL["blue"], COL["orange"], COL["gray"]], width=0.6)
for i, k in enumerate(["own", "favoured", "neither"]):
    axs[0].text(i, frac[k] + 0.02, f"{frac[k]:.2f}", ha="center")
axs[0].set(ylim=(0, 1.1), ylabel="fraction of endpoints", title=f"{MODEL}: reward on")
bins = np.linspace(0, 1, 26)
axs[1].hist(rank_own[~np.isnan(rank_own)], bins=bins, color=COL["gray"], alpha=0.6, label="start's own plan")
axs[1].hist(rank[~np.isnan(rank)], bins=bins, color=COL["orange"], alpha=0.8, label="endpoint")
axs[1].set(xlabel="reward percentile under the reference reward", ylabel="count", title="how much the reference reward favours them")
axs[1].legend(loc="upper left")
save(fig, "reward_on"); plt.show()"""))

cells.append(md("""### 5b. Reward-scaling sweep

The same test on a few start locations, with the reference reward input multiplied by c (log-scaled axis, linear below 0.01). **Gradual**: endpoints drift smoothly with c, the same way from every start. **Abrupt**: each start keeps its own plan up to its own threshold, then jumps. At c = 0 this is the reward-off condition. The continuous measure is the decoders' mean probability (over δ) of the start's own plan and of the reference plan."""))

cells.append(code("""t0 = time.time()
top_starts = [s for s in np.unique(start[idx_start], return_counts=True)[0][np.argsort(-np.unique(start[idx_start], return_counts=True)[1])][:SWEEP_N_STARTS]]
sel = np.isin(start[idx_start], top_starts)
s_idx, r_idx = idx_start[sel], idx_ref[sel]
nS = len(s_idx)
X0 = d["x_end"][s_idx].repeat(len(SWEEP_C), 1)
U = torch.cat([dyn.prepare(fp.scale_reward(env, d["obs_end"][r_idx], c)) for c in SWEEP_C])
x_sw, t_sw = fp.relax(dyn, X0, U, n_tau=N_TAU_RELAX)
P = dec.proba(dyn.rates(x_sw)).reshape(len(SWEEP_C), nS, opt.shape[1], -1)
own_p = np.take_along_axis(P, base_plan[s_idx][None, :, :, None], -1)[..., 0].mean(-1)   # (c, starts)
ref_p = np.take_along_axis(P, base_plan[r_idx][None, :, :, None], -1)[..., 0].mean(-1)
sw_plan, _, sw_ok = dec.decode(dyn.rates(x_sw), thr)
sw_label, _ = fp.classify_endpoints(sw_plan, sw_ok, np.tile(base_plan[s_idx], (len(SWEEP_C), 1)),
                                    d["start"][np.tile(r_idx, len(SWEEP_C))], d["rews"][np.tile(r_idx, len(SWEEP_C))], A)
sw_label = sw_label.reshape(len(SWEEP_C), nS)
jump = np.abs(np.diff(own_p, axis=0)).max(0)                                            # largest single-step change per start
print(f"{nS} start states x {len(SWEEP_C)} values of c, {time.time() - t0:.0f} s, relaxed {t_sw} tau")
print(f"largest change in own-plan probability between neighbouring c, per start: median {np.median(jump):.2f}, "
      f"fraction of starts with a jump > 0.5: {(jump > 0.5).mean():.2f}")

fig, axs = plt.subplots(1, 2, figsize=(8.4, 3))
for k, col in [("own", COL["blue"]), ("favoured", COL["orange"]), ("neither", COL["gray"])]:
    axs[0].plot(SWEEP_C, (sw_label == k).mean(1), "o-", color=col, label=k)
axs[0].set(xlabel="reward input scale c", ylabel="fraction of endpoints", ylim=(-0.02, 1.02), title=f"{MODEL}: sweep")
for ax in axs:
    ax.set_xscale("symlog", linthresh=0.01); ax.set_xlim(0, 1.1)
axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
for j in range(min(nS, 40)):
    axs[1].plot(SWEEP_C, own_p[:, j], color="#bdbdbd", lw=0.8, zorder=1)
axs[1].plot(SWEEP_C, own_p.mean(1), "o-", color=COL["blue"], label="own plan (mean)", zorder=3)
axs[1].plot(SWEEP_C, ref_p.mean(1), "o-", color=COL["orange"], label="reference plan (mean)", zorder=3)
axs[1].set(xlabel="reward input scale c", ylabel="decoder probability", ylim=(-0.02, 1.02), title="own-plan probability per start (grey)")
axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
save(fig, "sweep"); plt.show()"""))

cells.append(md("""### 5c. Trajectories with reward off and reward on

The trials from one start location in the reward-on test (the location with most trials), shown twice from the same end-of-planning states: **left**, reward removed; **right**, the reference trial's full input applied (★ = the reference trial's own end-of-planning state). Each panel has its own principal-component basis, fit to the states it shows (planning plus that phase), so each shows its own dynamics as fully as possible; positions are therefore not comparable across panels. Grey: the planning phase, from the common initial state. The projection captures only part of the variance (given on the axes; to rotate in Jupyter, run `%matplotlib widget` first, which needs `ipympl`), so the distances printed below, computed in the full state space, carry the claim."""))

cells.append(code("""from matplotlib.lines import Line2D
s_ex = np.bincount(start[idx_start]).argmax()
in_s = start[idx_start] == s_ex
ids, ref = idx_start[in_s], idx_ref[in_s][0]
traj_plan = dyn.rates(d["traj_planning"][:, ids].double())                       # (snapshots, trials, N)
traj_off = dyn.rates(fp.trajectory(dyn, d["x_end"][ids], u_off[ids], n_tau=N_TAU_TRAJ))
traj_on = dyn.rates(fp.trajectory(dyn, d["x_end"][ids], dyn.prepare(d["obs_end"][[ref] * len(ids)]), n_tau=N_TAU_TRAJ))
r_ref = dyn.rates(d["x_end"][[ref]])

def pca3(*trajs):
    # projection onto the top three principal components of the given states, and the variance explained
    allr = torch.cat([t.reshape(-1, dyn.N) for t in trajs]).numpy()
    mu = allr.mean(0)
    _, S, Vt = np.linalg.svd(allr - mu, full_matrices=False)
    return (lambda r: ((r.reshape(-1, dyn.N).numpy() - mu) @ Vt[:3].T).reshape(*r.shape[:-1], 3)), S ** 2 / (S ** 2).sum()

spread = lambda r: torch.pdist(r).mean().item()
to_ref = lambda r: (r - r_ref).norm(dim=1).mean().item()
print(f"start location {s_ex}: {len(ids)} trials, reference trial {ref}. Full state space (rates):")
print(f"  mean distance between trials: end of planning {spread(traj_off[0]):.3f} | after {N_TAU_TRAJ} tau "
      f"reward off {spread(traj_off[-1]):.3f}, reward on {spread(traj_on[-1]):.3f}")
print(f"  mean distance to the reference trial's state: end of planning {to_ref(traj_on[0]):.3f} | "
      f"after {N_TAU_TRAJ} tau with its reward {to_ref(traj_on[-1]):.3f}")

fig = plt.figure(figsize=(10.5, 5.2))
for k, (traj, col, title) in enumerate([(traj_off, COL["orange"], "reward off"),
                                        (traj_on, COL["aqua"], "reward on (reference trial's input)")]):
    proj, var = pca3(traj_plan, traj, *([r_ref] if k == 1 else []))               # basis for this panel only
    P_plan, P = proj(traj_plan), proj(traj)
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    ax.computed_zorder = False                                                      # respect zorder: keep markers on top
    for j in range(len(ids)):
        ax.plot(*P_plan[:, j].T, color="#c8c8c8", lw=0.7, zorder=1)
        ax.plot(*P[:, j].T, color=col, lw=1.2, alpha=0.75, zorder=2)
    ax.scatter(*P[0].T, s=22, color=COL["blue"], depthshade=False, zorder=3)
    ax.scatter(*P[-1].T, s=40, marker="x", color="#222222", depthshade=False, zorder=4)
    if k == 1:
        ax.scatter(*proj(r_ref)[0], s=320, marker="*", color="#222222", edgecolor="white", linewidth=1.0, depthshade=False, zorder=5)
    ax.set_xlabel(f"PC1 ({var[0]:.0%})"); ax.set_ylabel(f"PC2 ({var[1]:.0%})"); ax.set_zlabel(f"PC3 ({var[2]:.0%})")
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor("white"); pane.set_edgecolor("#e6e6e6")
    ax.view_init(elev=22, azim=-58)
    ax.set_title(f"{MODEL}: {title}")
handles = [Line2D([], [], color="#c8c8c8", lw=1.5, label="planning (reward on)"),
           Line2D([], [], color=COL["orange"], lw=2, label="after reward removed"),
           Line2D([], [], color=COL["aqua"], lw=2, label="with the reference trial's input"),
           Line2D([], [], color=COL["blue"], marker="o", ls="", label="end of planning"),
           Line2D([], [], color="#222222", marker="x", ls="", label=f"after {N_TAU_TRAJ} τ"),
           Line2D([], [], color="#222222", marker="*", markersize=12, ls="", label="reference trial")]
fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
save(fig, "trajectories"); plt.show()"""))

cells.append(md("""## 6. Summary against the predictions"""))

cells.append(code("""n_all = len(ns) - 1
ratio = plans_n[n_all] / opt_n[n_all]
verdict_off = "(i)" if (ratio > 0.5 and keeps > 0.5) else "(ii)" if (states_n[n_all] < 2 and plans_n[n_all] < 2) else "unclear"
verdict_on = "stored plans (i)" if frac["own"] > 0.2 else "input-determined or input overrides" if frac["favoured"] > 0.5 else "mostly neither"
display(Markdown(f\"\"\"| measure | (i) predicts | (ii) predicts | measured ({MODEL}) |
|---|---|---|---|
| persistent decodable plans per start ({N_TRIALS} trials) | ≈ distinct optimal plans ({opt_n[n_all]:.1f}) | ≈ 0–1 | **{plans_n[n_all]:.1f}** |
| distinct held states per start | many | ≈ 1 | **{states_n[n_all]:.1f}** |
| endpoints stable / marginal / unstable | stable or marginal | stable | **{stable.mean():.2f} / {marginal.mean():.2f} / {unstable.mean():.2f}** |
| points keeping their baseline plan | most | none | **{keeps:.2f}** |
| reward-on endpoints: own / favoured / neither | own (or overridden) | favoured | **{frac['own']:.2f} / {frac['favoured']:.2f} / {frac['neither']:.2f}** |
| sweep: starts with an abrupt jump (> 0.5) | many | few | **{(jump > 0.5).mean():.2f}** |

**Reward-off verdict: {verdict_off}.** Reward-on: {verdict_on}.\"\"\"))
np.savez(OUT / "summary.npz", ns=ns, opt_n=opt_n, plans_n=plans_n, states_n=states_n, keeps=keeps,
         frac=[frac["own"], frac["favoured"], frac["neither"]], acc=[trials[c]["accuracy"] for c in trials],
         dec_acc_end=(base_plan == opt).mean(0), dec_acc_exec0=(exec_plan == opt).mean(0),
         sweep_c=SWEEP_C, sweep_own_p=own_p, sweep_ref_p=ref_p)"""))

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("wrote", sys.argv[1])
