"""Analyses of one model, each cached as results/analysis/<tag>/<name>.npz (notebooks 1-4):

    training       loss and accuracy over training (RNNs; read from train_log.csv)
    behaviour      task accuracy in both conditions; timing tests (RNNs)
    chance         accuracy of a random valid move at every step (the chance level for behaviour)
    execution      the trial as trained (planning, then execution): speed, spread, plan information, readout
    stimulation    own reward held on, state pushed towards another plan's fixed point: does it return? return time
    fixed_points   decoding accuracy per future step at the end of planning (planning horizon; also reward-removed
                   fixed-point counts and a reward swap, not used in the notebooks)
    swap_sweep     a new reward input scaled by c, from the end-of-planning state (notebook 4)
    trajectories   3D projections of 10 trials with the own reward held on, removed, or replaced, and their fixed points
    end_of_planning  plan decoding and same-start distance from the start of planning to 15 steps after it, with the
                   own reward held on or removed
    reward_off_fixed_points  fixed points with the own reward on and removed (Gauss-Newton), Jacobians, leading
                   complex eigenvalue, rhythm period
    perturb_paths  end-of-planning state pushed towards another trial's: state with the reward held, and behaviour in
                   the trial as trained (STA, working memory, continual)
    phase_decoding plan decoding against the phase within the step (10 per step), reward removed and during execution,
                   with end-of-planning and retrained decoders

`result(model, name)` loads or computes one; `collect(kind, name)` does so for every model of a kind. Models are
"sta", "sta_memory" or a trained network's final.pt; kinds are "sta", "sta_memory", "planning_only", "continual",
"continual_jitter".
"""
import warnings
from pathlib import Path

import numpy as np
import torch

from . import fixedpoints as fp, paths

PARAMS = dict(
    seed=0,                   # maze (STA) and trials
    n_trials=1000,            # analysis trials
    n_decoder_trials=1000,    # separate trials for training the decoders
    n_tau_long=2000,          # long run from each point (tau)
    n_tau_relax=400,          # reward-on relaxation (tau)
    sweep_c=(0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
    sweep_n_starts=4,         # start locations in the reward-scaling sweep
    q_tol=1e-12,              # q below this: fixed point
    d_tol=None,               # "same state" distance (rates); None: 1e-2 (STA), 0.3% of median distance (RNN)
    eig_tol=1e-6,             # |λ| within this of 1: marginal
    times_tau=(0, 2, 4, 6, 12, 20, 40, 100, 200, 500, 1000, 2000),   # times since reward removal (tau)
    n_g_points=100,           # starts for the one-step-map search (RNNs)
)
REFERENCES = ("sta", "sta_memory")
warnings.filterwarnings("ignore", message="The least populated class")      # rare plans in cross-validation folds


def models(kind):
    if kind in REFERENCES:
        return [kind]
    return sorted(str(p) for p in (paths.data_root() / "models" / kind).glob("seed*/final.pt"))


def tag(model):
    p = Path(model)
    return f"{p.parent.parent.name}_{p.parent.name}" if p.suffix == ".pt" else str(model)


def load(model, n_trials, seed=0):
    """Returns (dyn, env) for a reference or a checkpoint."""
    torch.manual_seed(seed); np.random.seed(seed)
    if model in REFERENCES:
        env = fp.make_env(n_trials, seed=seed)
        return fp.STADynamics(env, kappa=1.0 if model == "sta_memory" else 0.0), env
    return fp.RNNDynamics.from_checkpoint(Path(model), n_trials, seed=seed)


KINDS = ["sta", "sta_memory", "planning_only", "continual", "continual_jitter"]
NAMES = ["training", "behaviour", "chance", "execution", "stimulation", "fixed_points", "swap_sweep", "trajectories",
         "end_of_planning", "reward_off_fixed_points", "perturb_paths", "phase_decoding"]


def result(model, name, rerun=False):
    out = paths.data_root() / "analysis" / tag(model) / f"{name}.npz"
    if rerun or not out.exists():
        R = COMPUTE[name](model)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **R)
    return dict(np.load(out, allow_pickle=True))


def collect(kind, name, rerun=False):
    return [result(m, name, rerun) for m in models(kind)]


def own_condition(model, dyn):
    """The condition a model runs in naturally: its training condition; the STA as in Jensen et al. (continual)."""
    return "continual" if model in REFERENCES or dyn.condition != "planning_only" else "planning_only"


def _task_accuracy(dyn, env, condition, exe_its, seed=1):
    """RNN accuracy with exe_its iterations per execution step (planning steps keep their trained length)."""
    np.random.seed(seed); torch.manual_seed(seed)
    fp.set_condition(env, condition); env.reset(); B = env.batch
    x = dyn.x0.expand(B, -1).clone(); correct = []
    while not torch.all(env.finished):
        u = dyn.prepare(env.observation())
        its = dyn.iters_per_step if env.step_num < 0 else exe_its
        n = its if isinstance(its, int) else int(np.random.choice(its))
        for _ in range(n):
            x = dyn.F(x, u, noise=torch.randn(B, dyn.N, dtype=dyn.dtype) * dyn.rec_noise)
        adj = env.adjacency[env.batch_inds, env.loc]
        a = ((dyn.policy(x).float() + 1e-20) * adj).argmax(-1)
        if env.step_num >= 0:
            ok = env.optimal_actions()[env.batch_inds, a]; ok[env.finished] = float("nan"); correct.append(ok)
        env.step(a)
    return torch.nanmean(torch.stack(correct)).item()


def chance(model, n_trials=1000, seed=0):
    """Chance level for task accuracy: the agent picks uniformly among the valid moves (the locations the network's
    readout can choose: adjacent ones and staying) and moves there. At each execution step the expected fraction of
    optimal moves, (optimal and valid) / valid, is computed exactly; the trajectory follows the random moves. Inputs
    play no role, so this is the same in both conditions. Depends only on the maze, hence one value per model."""
    _, env = load(model, n_trials, seed)
    np.random.seed(seed); torch.manual_seed(seed)
    fp.set_condition(env, "planning_only"); env.reset()
    per_step = []
    while not torch.all(env.finished):
        adj = env.adjacency[env.batch_inds, env.loc]
        if env.step_num >= 0:
            p = (env.optimal_actions() * adj).sum(-1) / adj.sum(-1)
            p[env.finished] = float("nan")
            per_step.append(p)
        env.step(torch.multinomial(adj, 1)[:, 0])
    per_step = torch.stack(per_step)
    return {"acc_chance": torch.nanmean(per_step).item(), "acc_chance_per_step": torch.nanmean(per_step, 1).numpy()}


def training(model):
    """Loss and accuracy logged during training (every 200 batches of 200 trials); empty for the references."""
    if model in REFERENCES:
        return {}
    log = np.genfromtxt(Path(model).parent / "train_log.csv", delimiter=",", names=True)
    return {"batch": log["epoch"], "loss": log["loss"], "acc": log["acc"]}


def behaviour(model, n_trials=1000, seed=0):
    dyn, env = load(model, n_trials, seed)
    R = {c: dyn.run_trials(env, c)["accuracy"] for c in ["planning_only", "continual"]}
    R = {"acc_planning_only": R["planning_only"], "acc_continual": R["continual"]}
    exe_its, plan_steps = [8, 9, 10, 11, 12], [1, 2, 3, 4, 6, 8, 10, 15]
    R.update(exe_its=exe_its, plan_steps=plan_steps,
             acc_exe_its=np.full(len(exe_its), np.nan), acc_plan_steps=np.full(len(plan_steps), np.nan))
    if model not in REFERENCES:
        own = own_condition(model, dyn)
        R["acc_exe_its"] = np.array([_task_accuracy(dyn, env, own, k) for k in exe_its])
        acc = []
        for p in plan_steps:
            torch.manual_seed(seed); np.random.seed(seed)
            d_p, e_p = fp.RNNDynamics.from_checkpoint(Path(model), n_trials, seed=seed, planning_steps=p)
            acc.append(d_p.run_trials(e_p, own)["accuracy"])
        R["acc_plan_steps"] = np.array(acc)
    return R


def _pick(start, opt, n_show):
    """The start location with most trials; its first trial (the reference: where the new reward comes from) and up to n_show trials with
    different optimal plans."""
    s = np.bincount(start).argmax()
    ids = np.where(start == s)[0]
    ref, ids = ids[0], ids[1:]
    _, first = np.unique(opt[ids], axis=0, return_index=True)
    return s, ref, ids[np.sort(first)][:n_show]


def _pca3(X):
    X = X.reshape(-1, X.shape[-1])
    mu = X.mean(0)
    _, sv, Vt = np.linalg.svd(X - mu, full_matrices=False)
    return (lambda r: (r - mu) @ Vt[:3].T), sv ** 2 / (sv ** 2).sum()


def execution(model, n_trials=1000, seed=0, every_tau=0.2, n_show=10, max_per_start=40):
    """One batch of trials exactly as in training (own condition), every state recorded every 0.2 tau. Time is
    expressed in steps: planning steps -6..0, execution 0..6 (step k ends at time k + 1)."""
    dyn, env = load(model, n_trials, seed)
    own = own_condition(model, dyn)
    d = dyn.run_trials(env, own, record_every_tau=every_tau, record_all=True)
    Rt = dyn.rates(d["traj_all"]).numpy()                                        # (T, B, N), float32
    step = d["traj_step"]
    start, opt = d["start"].numpy(), d["optimal_plan"].numpy()
    t = np.zeros(len(step))                                                      # in steps; 0 = end of planning
    t[0] = step[0]
    for v in np.unique(step):
        idx = np.where(step == v)[0]
        idx = idx[idx > 0]
        t[idx] = v + np.arange(1, len(idx) + 1) / len(idx)
    speed = np.median(np.linalg.norm(np.diff(Rt, axis=0), axis=-1), axis=1) / every_tau   # per tau
    groups = [np.where(start == s)[0][:max_per_start] for s in np.unique(start) if np.sum(start == s) > 1]
    spread = np.array([np.mean([np.mean(torch.pdist(torch.from_numpy(Rt[k, g])).numpy()) for g in groups])
                       for k in range(len(Rt))])
    # plan information at the end of every step: decoders retrained on half the trials, tested on the other half,
    # on the plan steps not yet executed
    ends = np.where(np.diff(step) != 0)[0].tolist() + [len(step) - 1]
    half = np.arange(n_trials) < n_trials // 2
    floor_plan = fp.start_baseline(start[half], opt[half], start[~half])
    plan_t, plan_acc, plan_floor = [], [], []
    for k in ends:
        done = max(int(step[k]), 0)                                              # actions already taken
        dec = fp.PlanDecoders(L=env.num_locs, Cs=(0.1, 1.0), cv=3).fit(torch.from_numpy(Rt[k, half]), opt[half])
        p = dec.decode(torch.from_numpy(Rt[k, ~half]))[0]
        plan_t.append(t[k]); plan_acc.append((p == opt[~half])[:, done:].mean())
        plan_floor.append((floor_plan == opt[~half])[:, done:].mean())
    s, _, ids = _pick(start, opt, n_show)
    proj, var = _pca3(Rt[:, ids])
    grid = np.linspace(-6, 6, 121)                     # common time axis (steps): speed and spread interpolated onto it
    return dict(condition=own, t=grid, speed=np.interp(grid, (t[1:] + t[:-1]) / 2, speed), spread=np.interp(grid, t, spread),
                plan_t=np.array(plan_t), plan_acc=np.array(plan_acc),
                plan_floor=np.array(plan_floor), readout=np.nanmean(d["correct_steps"].numpy(), axis=1),
                traj=proj(Rt[:, ids]), traj_var=var[:3], traj_t=t)


def _same_start_scale(r, start):
    """Median over start locations of the median distance between end-of-planning rates from that location."""
    return float(np.median([torch.pdist(r[torch.as_tensor(np.where(start == s)[0])].double()).median().item()
                            for s in np.unique(start) if np.sum(start == s) > 1]))


def stimulation(model, n_pairs=60, s_values=(0.1, 0.25, 0.5, 0.75, 1.0, 1.5),
                times_tau=(0, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 200), back_tol=0.01, settle_tol=1e-20,
                **overrides):
    """Stimulation test (Part 1): with each trial's own reward input held fixed and the location held, the state is
    pushed from the trial's fixed point towards the fixed point of another trial from the same start location with a
    different optimal plan, then released.

    pairs      n_pairs (i, j): j from the same start as i, different optimal plan (the same trials as fixed_points).
    fixed pts  x_i, x_j: each trial's fixed point under its own input, found by _find_fixed_points (the search used by
               reward_off_fixed_points and trajectories).
    pushes     x_i + s (x_j - x_i) for each s ("towards"), and x_i + s |x_j - x_i| v with v a random unit vector
               ("random", the same v for every s), in the model's state coordinates; run under i's input.
    measured   at times_tau: distance (rates, same-start spreads) to x_i and to x_j; the decoded plan's agreement with
               i's and j's plans (fraction of steps). At the end, each push is: returned (distance to x_i < back_tol),
               elsewhere (settled, q < settle_tol, but not at x_i: another fixed point under i's input; x_j itself is a
               fixed point only under j's input), or unsettled. For pushes that end elsewhere, the plan there is
               compared with i's and j's plans. Return time: median over pushes of the exponential decay time of the
               distance to x_i, against the slowest decay time of the Jacobian at x_i.
    excluded   pairs where no fixed point was found for i or j. Every fraction, median and mean is over the remaining
               pairs (n_valid)."""
    P = {**PARAMS, **overrides}
    dyn, env = load(model, P["n_trials"], P["seed"])
    for cond in ["continual", "planning_only"]:          # the same batches, in the same order, as fixed_points
        d = dyn.run_trials(env, cond)
    dec_trials = dyn.run_trials(env, "planning_only")
    start, opt = d["start"].numpy(), d["optimal_plan"].numpy()
    dec = fp.PlanDecoders(L=env.num_locs).fit(dyn.rates(dec_trials["x_end"]), dec_trials["optimal_plan"])
    scale = _same_start_scale(dyn.rates(d["x_end"]), start)

    rng = np.random.default_rng(P["seed"])
    I, Jp = [], []
    for i in rng.permutation(len(start)):
        cand = np.where((start == start[i]) & (opt != opt[i]).any(1))[0]
        if len(cand):
            I.append(i); Jp.append(rng.choice(cand))
        if len(I) == n_pairs:
            break
    I, Jp = np.array(I), np.array(Jp)
    ui, uj = dyn.prepare(d["obs_end"][I]), dyn.prepare(d["obs_end"][Jp])
    Si, Sj = _find_fixed_points(dyn, d["x_end"][I], ui), _find_fixed_points(dyn, d["x_end"][Jp], uj)
    xi, xj = Si["x"], Sj["x"]
    ri, rj = dyn.rates(xi), dyn.rates(xj)
    q_i = fp.residual_q(dyn, xi, ui).numpy()
    plan_i = dec.decode(ri)[0]; plan_j = dec.decode(rj)[0]

    n, S = len(I), np.asarray(s_values, dtype=float)
    delta = xj - xi
    v = torch.randn(n, dyn.N, dtype=dyn.dtype, generator=torch.Generator().manual_seed(P["seed"]))
    v = v / v.norm(dim=1, keepdim=True) * delta.norm(dim=1, keepdim=True)
    X0 = torch.cat([xi + s * delta for s in S] + [xi + s * v for s in S])        # (2 nS n, N)
    U = ui.repeat(2 * len(S), 1)
    X = fp.rollout(dyn, X0, U, times_tau)                                       # (T, 2 nS n, N)
    R = dyn.rates(X)
    T = len(times_tau)
    shp = (T, 2, len(S), n)
    d_i = ((R - ri.repeat(2 * len(S), 1)[None]).norm(dim=-1) / scale).numpy().reshape(shp)
    d_j = ((R - rj.repeat(2 * len(S), 1)[None]).norm(dim=-1) / scale).numpy().reshape(shp)
    P_dec = np.stack([dec.decode(R[k])[0] for k in range(T)])                   # (T, M, steps)
    agree_i = (P_dec == np.tile(plan_i, (2 * len(S), 1))[None]).mean(-1).reshape(shp)
    agree_j = (P_dec == np.tile(plan_j, (2 * len(S), 1))[None]).mean(-1).reshape(shp)

    # exponential decay time of the distance to x_i (tau): from consecutive samples in the clean decay range
    t = np.asarray(times_tau, dtype=float)
    def decay_time(dd):
        out = []
        for k in range(T - 1):
            a, b = dd[k], dd[k + 1]
            if 1e-11 < b < a < 1e-2 * max(dd[0], 1e-300):
                out.append((t[k + 1] - t[k]) / np.log(a / b))
        return np.median(out) if out else np.nan
    v = Si["ok"] & Sj["ok"]                                                   # pairs with both fixed points found
    q_end = fp.residual_q(dyn, X[-1], U).numpy().reshape(2, len(S), n)
    returned = d_i[-1] < back_tol                                             # (2, nS, n)
    settled = q_end < settle_tol
    elsewhere, unsettled = settled & ~returned, ~settled & ~returned
    frac = lambda a: a[..., v].mean(-1)                                       # over valid pairs
    def plan_where(agree, mask):                                              # mean plan agreement at the end, over mask
        return np.array([agree[-1, 0, si][v & mask[0, si]].mean() if (v & mask[0, si]).any() else np.nan
                         for si in range(len(S))])
    t_fit = np.array([[decay_time(d_i[:, 0, si, p]) for p in np.where(v)[0]] for si in range(len(S))])
    cls = Si["cls"]                                                           # Jacobian at x_i (nan where not found)
    return dict(tag=tag(model), s_values=S, times_tau=t, n_pairs=n, n_valid=int(v.sum()), n_excluded=int((~v).sum()),
                scale=scale, back_tol=back_tol, settle_tol=settle_tol, fp_q_i=q_i,
                d_ij=((ri - rj).norm(dim=-1) / scale).numpy()[v], plan_differs=(plan_i != plan_j).any(1)[v].mean(),
                returned_towards=frac(returned[0]), returned_random=frac(returned[1]),
                elsewhere_towards=frac(elsewhere[0]), elsewhere_random=frac(elsewhere[1]),
                unsettled_towards=frac(unsettled[0]), unsettled_random=frac(unsettled[1]),
                plan_own_elsewhere=plan_where(agree_i, elsewhere), plan_other_elsewhere=plan_where(agree_j, elsewhere),
                d_own_towards=np.median(d_i[:, 0][..., v], -1).T, d_own_random=np.median(d_i[:, 1][..., v], -1).T,
                agree_own_towards=agree_i[:, 0][..., v].mean(-1).T, agree_other_towards=agree_j[:, 0][..., v].mean(-1).T,
                agree_own_random=agree_i[:, 1][..., v].mean(-1).T,
                t_fit=np.nanmedian(t_fit, 1), t_jac=np.nanmedian(cls["t_slow"][v]), rho_i=cls["rho"])


def fixed_points(model, **overrides):
    P = {**PARAMS, **overrides}
    is_sta = model in REFERENCES
    dyn, env = load(model, P["n_trials"], P["seed"])
    A = env.adjacency[0]
    R = {"tag": tag(model), "n_trials": P["n_trials"]}

    # trials: both conditions; end-of-planning states from the working-memory batch (planning is identical)
    trials = {c: dyn.run_trials(env, c) for c in ["continual", "planning_only"]}
    dec_trials = dyn.run_trials(env, "planning_only")
    d = trials["planning_only"]
    start, opt = d["start"].numpy(), d["optimal_plan"].numpy()
    start_dec, opt_dec = dec_trials["start"].numpy(), dec_trials["optimal_plan"].numpy()
    its = dyn.iters_per_step if isinstance(dyn.iters_per_step, int) else round(float(np.mean(dyn.iters_per_step)))
    R.update(acc_continual=trials["continual"]["accuracy"], acc_planning_only=trials["planning_only"]["accuracy"],
             task_tau=opt.shape[1] * its / dyn.tau)

    # plan decoding
    dec = fp.PlanDecoders(L=env.num_locs).fit(dyn.rates(dec_trials["x_end"]), dec_trials["optimal_plan"])
    r_end = dyn.rates(d["x_end"])
    thr = dec.choose_threshold(r_end, opt)
    base_plan, _, base_ok = dec.decode(r_end, thr)
    exec_plan, _, exec_ok = dec.decode(dyn.rates(d["x_exec0"]), thr)
    floor_plan = fp.start_baseline(start_dec, opt_dec, start)
    d_tol = P["d_tol"] or (1e-2 if is_sta else 0.003 * torch.pdist(r_end[:300]).median().item())
    R.update(ceiling=(base_plan == opt).mean(0), floor=(floor_plan == opt).mean(0),
             ceiling_whole=(base_plan == opt).all(1).mean(), floor_whole=(floor_plan == opt).all(1).mean(),
             dec_acc_exec0=(exec_plan == opt).mean(0),
             exec0_whole_baseline=((exec_plan == base_plan).all(1) & exec_ok).mean())

    # fixed and slow points, reward off (location and walls kept)
    u_off = dyn.prepare(fp.scale_reward(env, d["obs_end"], 0.0))
    x_pt, q = fp.find_fixed_points(dyn, d["x_end"], u_off)
    x_long, _ = fp.relax(dyn, x_pt, u_off, n_tau=P["n_tau_long"])
    r_pt, r_long = dyn.rates(x_pt), dyn.rates(x_long)
    pt_plan, _, pt_ok = dec.decode(r_pt, thr)
    long_plan, _, long_ok = dec.decode(r_long, thr)
    moved = (r_long - r_pt).norm(dim=1).numpy()
    persistent = pt_ok & long_ok & (pt_plan == long_plan).all(1)
    labels = fp.cluster(r_long, d_tol)
    reps = np.array([np.where(labels == k)[0][0] for k in range(labels.max() + 1)])
    rho = fp.jacobian_eigs(dyn, x_long[reps], u_off[reps]).abs().max(1).values.numpy()[labels]
    exact = fp.speed(dyn, x_long, u_off).numpy() < P["q_tol"]
    stable = exact & (rho < 1 - P["eig_tol"])
    marginal = exact & (np.abs(rho - 1) <= P["eig_tol"])
    unstable = exact & (rho > 1 + P["eig_tol"])
    holds = stable | marginal
    is_fixed = (q < P["q_tol"]).numpy()
    cand = np.where(is_fixed & (moved > d_tol))[0]
    saddle = np.zeros(len(q), bool)
    if len(cand):
        saddle[cand] = fp.jacobian_eigs(dyn, x_pt[cand], u_off[cand]).abs().max(1).values.numpy() > 1 + P["eig_tol"]
    R.update(frac_fixed=is_fixed.mean(), frac_stable=stable.mean(), frac_marginal=marginal.mean(),
             frac_unstable=unstable.mean(), frac_saddle=saddle.mean(), frac_holds=holds.mean(),
             frac_persistent=persistent.mean(), moved_median=np.median(moved))

    # one-step map G = F^K (RNNs): fixed points include step-locked cycles
    R["g_fixed"] = np.nan
    if not is_sta:
        n = min(P["n_g_points"], P["n_trials"])
        _, qg = fp.find_fixed_points(fp.StepMap(dyn), d["x_end"][:n], u_off[:n], steps=3000, lr=0.05,
                                     lr_final=1e-6, pre_relax_tau=20)
        R["g_fixed"] = (qg.numpy() < P["q_tol"]).mean()

    # reward-off counts per start location (one maze), and endpoint plans vs optimal
    ok = holds & persistent
    ns = [n for n in [10, 30, 100, 300] if n < P["n_trials"]] + [P["n_trials"]]
    plans_n, opt_n = fp.count_curve(start, long_plan, ok, opt, ns)
    states_n, _ = fp.count_curve(start, labels[:, None], holds, opt, ns)
    nan = np.full(opt.shape[1], np.nan)
    R.update(ns=ns, opt_n=opt_n, plans_n=plans_n, states_n=states_n,
             keeps=((long_plan == base_plan).all(1) & ok & base_ok).sum() / max(base_ok.sum(), 1),
             fp_opt=(long_plan == opt)[holds].mean(0) if holds.any() else nan,
             fp_opt_whole=(long_plan == opt).all(1)[holds].mean() if holds.any() else np.nan)

    # decoding vs time since reward removal: end-of-planning decoders, and decoders retrained at each time
    times = np.array(P["times_tau"], dtype=float)
    u_off_dec = dyn.prepare(fp.scale_reward(env, dec_trials["obs_end"], 0.0))
    R_an = dyn.rates(fp.rollout(dyn, d["x_end"], u_off, times))
    R_dec = dyn.rates(fp.rollout(dyn, dec_trials["x_end"], u_off_dec, times))
    acc_fixed, acc_time = [], []
    for k in range(len(times)):
        dec_k = fp.PlanDecoders(L=env.num_locs, Cs=(0.1, 1.0), cv=3).fit(R_dec[k], opt_dec)
        acc_fixed.append((dec.decode(R_an[k])[0] == opt).mean(0))
        acc_time.append((dec_k.decode(R_an[k])[0] == opt).mean(0))
    late_plan = dec_k.decode(r_long)[0]
    R.update(times_tau=times, acc_fixed=np.array(acc_fixed), acc_time=np.array(acc_time),
             fp_opt_late=(late_plan == opt)[holds].mean(0) if holds.any() else nan,
             fp_opt_late_whole=(late_plan == opt).all(1)[holds].mean() if holds.any() else np.nan)

    # reward on: one reference trial per start location, its full input applied to the others' states
    rng = np.random.default_rng(P["seed"])
    idx_start, idx_ref = [], []
    for s in np.unique(start):
        ids = np.where((start == s) & base_ok)[0]
        if len(ids) < 5:
            continue
        ref = rng.choice(ids)
        idx_start += list(ids[ids != ref]); idx_ref += [ref] * (len(ids) - 1)
    idx_start, idx_ref = np.array(idx_start), np.array(idx_ref)
    x_on, _ = fp.relax(dyn, d["x_end"][idx_start], dyn.prepare(d["obs_end"][idx_ref]), n_tau=P["n_tau_relax"])
    end_plan, _, end_ok = dec.decode(dyn.rates(x_on), thr)
    label, _ = fp.classify_endpoints(end_plan, end_ok, base_plan[idx_start], d["start"][idx_ref], d["rews"][idx_ref], A,
                                     ref_plan=base_plan[idx_ref])
    R.update(frac_on=[(label == k).mean() for k in ["own", "favoured", "neither"]],
             same_ref=(end_plan == base_plan[idx_ref]).all(1).mean())

    # reward-scaling sweep on the start locations with most trials
    vals, counts = np.unique(start[idx_start], return_counts=True)
    sel = np.isin(start[idx_start], vals[np.argsort(-counts)][:P["sweep_n_starts"]])
    s_idx, r_idx = idx_start[sel], idx_ref[sel]
    C = list(P["sweep_c"])
    U = torch.cat([dyn.prepare(fp.scale_reward(env, d["obs_end"][r_idx], c)) for c in C])
    x_sw, _ = fp.relax(dyn, d["x_end"][s_idx].repeat(len(C), 1), U, n_tau=P["n_tau_relax"])
    sw_plan, _, sw_ok = dec.decode(dyn.rates(x_sw), thr)
    sw_label, _ = fp.classify_endpoints(sw_plan, sw_ok, np.tile(base_plan[s_idx], (len(C), 1)),
                                        d["start"][np.tile(r_idx, len(C))], d["rews"][np.tile(r_idx, len(C))], A,
                                        ref_plan=np.tile(base_plan[r_idx], (len(C), 1)))   # as in the c = 1 swap
    sw_label = sw_label.reshape(len(C), len(s_idx))
    R.update(sweep_c=C, sweep_labels=np.stack([(sw_label == k).mean(1) for k in ["own", "favoured", "neither"]]))

    return R


def swap_sweep(model, close_tol=0.1, **overrides):
    """The reward-swap sweep, recomputed (results saved before this fix are in fixed_points.npz as sweep_labels).

    Reproduces the trials, decoders, new-reward trials and sweep start locations of fixed_points (same seeds and order), then:
      labels       own / new / neither plan per c, classified as in the c = 1 swap (the decoded plan of the trial the new
                   reward comes from counts as the new plan); labels_old: the earlier classification (top 1% of paths only)
      d_donor_med  median distance (rates) from each endpoint to the new state: the state reached from the end-of-planning
                   state of the trial the new reward comes from,
                   end-of-planning state under the same scaled input and for the same time; d_own_med: to the
                   trial's own end-of-planning state. Both in units of the median distance between end-of-planning
                   states from the same start location; frac_at_donor / frac_at_own: fraction below close_tol
      check_frac_on  the c = 1 swap on all start locations; should equal fixed_points' frac_on
    """
    P = {**PARAMS, **overrides}
    dyn, env = load(model, P["n_trials"], P["seed"])
    A = env.adjacency[0]
    for cond in ["continual", "planning_only"]:          # the same batches, in the same order, as fixed_points
        d = dyn.run_trials(env, cond)
    dec_trials = dyn.run_trials(env, "planning_only")
    start, opt = d["start"].numpy(), d["optimal_plan"].numpy()
    dec = fp.PlanDecoders(L=env.num_locs).fit(dyn.rates(dec_trials["x_end"]), dec_trials["optimal_plan"])
    r_end = dyn.rates(d["x_end"])
    thr = dec.choose_threshold(r_end, opt)
    base_plan, _, base_ok = dec.decode(r_end, thr)

    rng = np.random.default_rng(P["seed"])
    idx_start, idx_ref = [], []
    for s in np.unique(start):
        ids = np.where((start == s) & base_ok)[0]
        if len(ids) < 5:
            continue
        ref = rng.choice(ids)
        idx_start += list(ids[ids != ref]); idx_ref += [ref] * (len(ids) - 1)
    idx_start, idx_ref = np.array(idx_start), np.array(idx_ref)
    names = ["own", "favoured", "neither"]

    # check: the c = 1 swap on all start locations, exactly as in fixed_points
    x_on, _ = fp.relax(dyn, d["x_end"][idx_start], dyn.prepare(d["obs_end"][idx_ref]), n_tau=P["n_tau_relax"])
    end_plan, _, end_ok = dec.decode(dyn.rates(x_on), thr)
    label, _ = fp.classify_endpoints(end_plan, end_ok, base_plan[idx_start], d["start"][idx_ref], d["rews"][idx_ref],
                                     A, ref_plan=base_plan[idx_ref])
    check = np.array([(label == k).mean() for k in names])

    # the sweep: swept trials and the trials their new reward comes from, relaxed together (same duration) under the scaled new reward
    vals, counts = np.unique(start[idx_start], return_counts=True)
    sel = np.isin(start[idx_start], vals[np.argsort(-counts)][:P["sweep_n_starts"]])
    s_idx, r_idx = idx_start[sel], idx_ref[sel]
    donors = np.unique(r_idx)
    C = list(P["sweep_c"])
    nC, n, nd = len(C), len(s_idx), len(donors)
    X0 = torch.cat([d["x_end"][s_idx].repeat(nC, 1), d["x_end"][donors].repeat(nC, 1)])
    U = torch.cat([torch.cat([dyn.prepare(fp.scale_reward(env, d["obs_end"][r_idx], c)) for c in C]),
                   torch.cat([dyn.prepare(fp.scale_reward(env, d["obs_end"][donors], c)) for c in C])])
    X, t_run = fp.relax(dyn, X0, U, n_tau=P["n_tau_relax"])
    Rx = dyn.rates(X)
    r_sw, r_don = Rx[:nC * n], Rx[nC * n:]

    sw_plan, _, sw_ok = dec.decode(r_sw, thr)
    ref_plans = np.tile(base_plan[r_idx], (nC, 1))
    args = (sw_plan, sw_ok, np.tile(base_plan[s_idx], (nC, 1)), d["start"][np.tile(r_idx, nC)],
            d["rews"][np.tile(r_idx, nC)], A)
    lab_old, _ = fp.classify_endpoints(*args)
    lab_new, _ = fp.classify_endpoints(*args, ref_plan=ref_plans)
    frac = lambda lab: np.stack([(lab.reshape(nC, n) == k).mean(1) for k in names])
    same_ref = (sw_plan == ref_plans).all(1).reshape(nC, n).mean(1)

    pos = np.searchsorted(donors, r_idx)
    r_sw3, r_don3 = r_sw.reshape(nC, n, -1), r_don.reshape(nC, nd, -1)
    own = r_end[torch.as_tensor(s_idx)].to(r_sw3.dtype)
    scale = float(np.median([torch.pdist(r_end[torch.as_tensor(np.where(start == s)[0])].double()).median().item()
                             for s in np.unique(start[s_idx])]))
    d_donor = (r_sw3 - r_don3[:, torch.as_tensor(pos)]).norm(dim=-1).numpy() / scale
    d_own = (r_sw3 - own[None]).norm(dim=-1).numpy() / scale
    return dict(tag=tag(model), sweep_c=np.array(C, dtype=float), labels=frac(lab_new), labels_old=frac(lab_old),
                same_ref=same_ref, d_donor=d_donor, d_own=d_own, d_donor_med=np.median(d_donor, 1),
                d_own_med=np.median(d_own, 1), frac_at_donor=(d_donor < close_tol).mean(1),
                frac_at_own=(d_own < close_tol).mean(1), close_tol=close_tol, scale=scale, t_run=t_run,
                check_frac_on=check, n_sweep=n, n_donors=nd, sweep_starts=np.unique(start[s_idx]))


def _fp_converged(dyn, x, u, q, tol):
    """Fixed point: q < tol in state coordinates, or, for the STAs, in firing rates (dyn.coords). In log-rate
    coordinates, units near the floor (rates ~e^-100) can keep drifting while no rate changes measurably; those
    points are fixed points of the rates."""
    ok = q < tol
    c = getattr(dyn, "coords", None)
    if c is not None:
        ok = ok | (0.5 * ((c(dyn.F(x, u)) - c(x)) ** 2).sum(-1) < tol)
    return ok.numpy()


def _iters_per_step(dyn):
    its = dyn.iters_per_step
    return its if isinstance(its, int) else round(float(np.mean(its)))


def _find_fixed_points(dyn, x0, u, run_steps=100, window_steps=20, n_window_starts=8, fp_tol=1e-24):
    """The fixed-point search shared by trajectories and reward_off_fixed_points. Each state in x0 (n, N) is run
    noiselessly for run_steps steps under its input u; the last window_steps steps are kept (every iteration for the
    RNNs, every 40 iterations for the STAs). Candidates: the last state itself, and Gauss-Newton
    (fixedpoints.newton_fixed_points; up to 300 iterations, stall after 30 without a 1e-4 relative gain) from the last
    state, from the centre of the window (its mean state; Sussillo & Barak 2013 found the fixed point of an
    oscillation at its centre) and from n_window_starts states spread through the window. A candidate is a fixed point
    when _fp_converged. Per trial, the representative is the fixed point closest (rates) to the window's mean state:
    the one the trajectory settles on, if it settles. At most one per trial, and only if a search converged.

    Returns x (n, N; the representative, zeros where none), ok (n,), conv_last, conv_centre (n,), conv_window
    (fraction, n), n_distinct (distinct fixed points found per trial), win (window states, (W, n, N)), stride
    (iterations between window samples), and the classify_jacobian dict at x (nan where none), cls."""
    its = _iters_per_step(dyn)
    n = len(x0)
    stride = max(1, its // 10)
    T, W = run_steps * its, window_steps * its
    x, win = x0.clone(), []
    with torch.no_grad():
        for t in range(1, T + 1):
            x = dyn.F(x, u)
            if t > T - W and (T - t) % stride == 0:
                win.append(x.clone())
    win = torch.stack(win)                                                     # (W / stride, n, N)
    picks = np.linspace(0, len(win) - 1, n_window_starts).round().astype(int)
    starts = torch.cat([win[-1], win.mean(0)] + [win[p] for p in picks])      # start type major, trial minor
    k = len(starts) // n
    xf, qf, _ = fp.newton_fixed_points(dyn, starts, u.repeat(k, 1), tol=fp_tol, max_iter=300, patience=30,
                                       min_gain=1e-4)
    xf = torch.cat([win[-1], xf])                                              # candidate 0: the last state itself
    qf = torch.cat([fp.residual_q(dyn, win[-1], u), qf])
    k += 1
    conv = _fp_converged(dyn, xf, u.repeat(k, 1), qf, fp_tol).reshape(k, n)
    xf = xf.reshape(k, n, -1)
    mean_r = dyn.rates(win).mean(0)
    x_rep = torch.zeros(n, dyn.N, dtype=dyn.dtype)
    n_distinct = np.zeros(n, int)
    for j in range(n):
        m = np.where(conv[:, j])[0]
        if len(m) == 0:
            continue
        r = dyn.rates(xf[m, j])
        n_distinct[j] = fp.cluster(r, 1e-6 * max(r.norm(dim=1).max().item(), 1e-12)).max() + 1
        x_rep[j] = xf[m[(r - mean_r[j]).norm(dim=1).argmin()], j]
    ok = conv.any(0)
    J = torch.cat([fp.jacobian(dyn, x_rep[s:s + 25], u[s:s + 25]) for s in range(0, n, 25)])
    cls = fp.classify_jacobian(J, dyn.tau)
    for key, v in cls.items():
        v = v.astype(complex if key == "eigs" else float)
        v[~ok] = np.nan
        cls[key] = v
    return dict(x=x_rep, ok=ok, conv_last=conv[1], conv_centre=conv[2], conv_window=conv[3:].mean(0),
                n_distinct=n_distinct, win=win, stride=stride, cls=cls)


def raw_trajectories(model, n_trials=1000, n_tau=40, n_show=10, seed=0, every_tau=0.2, with_fixed_points=False):
    """From the start location with most trials: up to n_show trials with different optimal plans. Their planning
    phase, then n_tau from their end-of-planning states with their own input held on (reward_held), with reward
    removed, and with one reference trial's full input (the new reward), sampled every `every_tau` (0.2 tau = every
    iteration for the RNNs). Returns (time, trials, N) rate arrays and the reference trial's end-of-planning rates.
    with_fixed_points: also, per condition, the fixed point found for each trial by _find_fixed_points (the same
    search as reward_off_fixed_points): <condition>_fp (rates, nan where none), _fp_stable, _fp_unstable (no / some
    eigenvalue with |lambda| > 1), _fp_eigs (Jacobian eigenvalues, (trials, N)), _fp_n_distinct."""
    dyn, env = load(model, n_trials, seed)
    d = dyn.run_trials(env, "planning_only", record_every_tau=every_tau)
    start, opt = d["start"].numpy(), d["optimal_plan"].numpy()
    s, ref, ids = _pick(start, opt, n_show)
    U = {"reward_off": dyn.prepare(fp.scale_reward(env, d["obs_end"][ids], 0.0)),
         "reward_on": dyn.prepare(d["obs_end"][[ref] * len(ids)]),
         "reward_held": dyn.prepare(d["obs_end"][ids])}
    out = dict(start=s, planning=dyn.rates(d["traj_planning"][:, ids].double()).numpy(),
               reference=dyn.rates(d["x_end"][[ref]]).numpy()[0], n_tau=n_tau, every_tau=every_tau)
    for key, u in U.items():
        X = fp.trajectory(dyn, d["x_end"][ids], u, n_tau, every_tau=every_tau)
        out[key] = dyn.rates(X).numpy()
        if with_fixed_points:
            S = _find_fixed_points(dyn, d["x_end"][ids], u)
            r = dyn.rates(S["x"]).numpy()
            r[~S["ok"]] = np.nan
            nu = S["cls"]["n_unstable"]
            out.update({f"{key}_fp": r, f"{key}_fp_stable": S["ok"] & (nu == 0), f"{key}_fp_unstable": S["ok"] & (nu > 0),
                        f"{key}_fp_eigs": S["cls"]["eigs"], f"{key}_fp_n_distinct": S["n_distinct"]})
    return out


def trajectories(model, n_show=10):
    """3D projections for the trajectory figures: each condition has its own principal-component basis, fit to the
    states after planning; the planning phase, the end-of-planning state of the trial the new reward comes from, and
    the fixed point found for each trial (stable or unstable; _find_fixed_points) are projected onto it. The fixed
    points' Jacobian eigenvalues are kept (<condition>_fp_eigs) for the Jacobian figures."""
    T = raw_trajectories(model, n_show=n_show, with_fixed_points=True)
    R = {"every_tau": T["every_tau"], "n_tau": T["n_tau"]}
    for key in ["reward_held", "reward_off", "reward_on"]:
        proj, var = _pca3(T[key])
        R.update({f"{key}_planning": proj(T["planning"]), key: proj(T[key]), f"{key}_var": var[:3],
                  f"{key}_reference": proj(T["reference"]), f"{key}_fp": proj(np.nan_to_num(T[f"{key}_fp"])),
                  **{f"{key}_fp_{x}": T[f"{key}_fp_{x}"] for x in ["stable", "unstable", "eigs", "n_distinct"]}})
    return R


def end_of_planning(model, after_steps=(0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15), spread_end=15, spread_every=0.1,
                    max_per_start=40, **overrides):
    """Plan decoding and the distance between same-start trials from the start of planning (time -6, in steps) to
    after_steps steps after it, under two inputs after planning (location held, noiseless): the trial's own reward
    held on ("on") and the reward input removed ("off"). Same trials as fixed_points; one step = 10 RNN iterations
    (2 tau) or 400 STA iterations (8 tau).

    decoding   mean over the 6 plan steps, against the optimal plan, with two decoders: trained on the separate
               decoder trials at the end of planning and applied at every time (dec_end), or retrained on the
               decoder trials at each time (dec_time). During planning (times -6..0, the end of each planning step;
               recorded during the normal noisy trial) both conditions share the same states.
               plan_t, plan_end, plan_time: (7, 6); after_t, on_end, on_time, off_end, off_time: (len(after_steps), 6).
               floor: each plan step predicted from the start location (chance).
    distance   mean over start locations of the mean pairwise distance (rates) between that start's trials (up to
               max_per_start), every spread_every steps from 0 to spread_end: dist_t, dist_on, dist_off; dist_plan
               at plan_t. Jitter networks: planning snapshots every 10 iterations (approximately one step)."""
    P = {**PARAMS, **overrides}
    dyn, env = load(model, P["n_trials"], P["seed"])
    its = _iters_per_step(dyn)
    step_tau = its / dyn.tau
    dyn.run_trials(env, "continual")                     # the same batches, in the same order, as fixed_points
    d = dyn.run_trials(env, "planning_only", record_every_tau=step_tau)
    dec_trials = dyn.run_trials(env, "planning_only", record_every_tau=step_tau)
    start, opt = d["start"].numpy(), d["optimal_plan"].numpy()
    start_dec, opt_dec = dec_trials["start"].numpy(), dec_trials["optimal_plan"].numpy()
    L = env.num_locs

    Xp, Xpd = d["traj_planning"].double(), dec_trials["traj_planning"].double()
    Xp[-1], Xpd[-1] = d["x_end"], dec_trials["x_end"]
    plan_t = np.linspace(-6, 0, len(Xp))                  # 6 planning steps: initial state, then the end of each

    dec_end = fp.PlanDecoders(L=L).fit(dyn.rates(dec_trials["x_end"]), opt_dec)

    def score(R_an, R_dec):
        dec_k = fp.PlanDecoders(L=L, Cs=(0.1, 1.0), cv=3).fit(R_dec, opt_dec)
        return (dec_end.decode(R_an)[0] == opt).mean(0), (dec_k.decode(R_an)[0] == opt).mean(0)

    plan_end, plan_time = zip(*[score(dyn.rates(Xp[k]), dyn.rates(Xpd[k])) for k in range(len(Xp))])
    R = dict(tag=tag(model), plan_t=plan_t, plan_end=np.array(plan_end), plan_time=np.array(plan_time),
             floor=(fp.start_baseline(start_dec, opt_dec, start) == opt).mean(0))

    after = np.asarray(after_steps, dtype=float)
    groups = [np.where(start == s)[0][:max_per_start] for s in np.unique(start) if np.sum(start == s) > 1]

    def spread(r):
        return float(np.mean([torch.pdist(r[torch.as_tensor(g)]).mean().item() for g in groups]))

    R["dist_plan"] = np.array([spread(dyn.rates(Xp[k])) for k in range(len(Xp))])
    stride = max(1, int(round(spread_every * its)))
    n_dist = int(round(spread_end * its / stride))
    R["dist_t"] = np.arange(n_dist + 1) * stride / its
    for cond, c in [("on", 1.0), ("off", 0.0)]:
        u = dyn.prepare(fp.scale_reward(env, d["obs_end"], c))
        ud = dyn.prepare(fp.scale_reward(env, dec_trials["obs_end"], c))
        R_an = dyn.rates(fp.rollout(dyn, d["x_end"], u, after * step_tau))
        R_dec = dyn.rates(fp.rollout(dyn, dec_trials["x_end"], ud, after * step_tau))
        acc_end, acc_time = zip(*[score(R_an[k], R_dec[k]) for k in range(len(after))])
        R[f"{cond}_end"], R[f"{cond}_time"] = np.array(acc_end), np.array(acc_time)
        x, dist = d["x_end"], [spread(dyn.rates(d["x_end"]))]
        with torch.no_grad():
            for _ in range(n_dist):
                for _ in range(stride):
                    x = dyn.F(x, u)
                dist.append(spread(dyn.rates(x)))
        R[f"dist_{cond}"] = np.array(dist)
    R["after_t"] = after
    return R


def _leading_complex(eigs):
    """Per row: the complex eigenvalue (Im > 0) of largest modulus; nan if all eigenvalues are real."""
    out = np.full(len(eigs), np.nan + 1j * np.nan)
    for k, ev in enumerate(eigs):
        c = ev[ev.imag > 1e-9]
        if len(c):
            out[k] = c[np.argmax(np.abs(c))]
    return out


def reward_off_fixed_points(model, n_fp=30, run_steps=100, window_steps=20, n_window_starts=8, fp_tol=1e-24,
                            **overrides):
    """Fixed points with the reward input removed (location held), and the same trials' fixed points with their own
    reward held on, for comparison. The first n_fp trials (of the same batch as fixed_points); all seeds. The search is
    _find_fixed_points, the same as for the trajectory figures: run_steps steps from the end-of-planning state under
    the input, then Gauss-Newton from the last state, the centre of the last window_steps steps and n_window_starts
    states through them; per trial the fixed point closest to that centre.

    off_*, on_*  classify_jacobian at that fixed point (nan where no search converged); ok_off, ok_on: one was found.
    search       conv_last, conv_centre (bool), conv_window (fraction), n_distinct: for the reward-off searches.
    leading      lead_on, lead_off: the complex eigenvalue (Im > 0) of largest modulus at each fixed point.
    rhythm       over the reward-off window: rhythm_amp, mean distance (rates) from the window's mean state relative
                 to its norm; rhythm_period (iterations), from the peak of the spectrum of the projection on the
                 window's first principal component (zero-padded FFT); nan where the amplitude is below 1e-6 (settled).
    centre       d_centre: distance from the reward-off fixed point to the window's mean state, relative to the
                 window's mean distance from it (rhythm models only)."""
    P = {**PARAMS, **overrides}
    dyn, env = load(model, P["n_trials"], P["seed"])
    for cond in ["continual", "planning_only"]:          # the same batches, in the same order, as fixed_points
        d = dyn.run_trials(env, cond)
    idx = np.arange(min(n_fp, P["n_trials"]))
    n = len(idx)
    kw = dict(run_steps=run_steps, window_steps=window_steps, n_window_starts=n_window_starts, fp_tol=fp_tol)
    S_on = _find_fixed_points(dyn, d["x_end"][idx], dyn.prepare(d["obs_end"][idx]), **kw)
    S_off = _find_fixed_points(dyn, d["x_end"][idx], dyn.prepare(fp.scale_reward(env, d["obs_end"][idx], 0.0)), **kw)
    c_on, c_off = S_on["cls"], S_off["cls"]

    Rw = dyn.rates(S_off["win"])
    mean_r = Rw.mean(0)
    amp = ((Rw - mean_r).norm(dim=-1).mean(0) / mean_r.norm(dim=-1).clamp_min(1e-300)).numpy()
    period = np.full(n, np.nan)
    for j in range(n):
        if amp[j] < 1e-6:
            continue
        Y = (Rw[:, j] - mean_r[j]).numpy()
        pc = Y @ np.linalg.svd(Y, full_matrices=False)[2][0]
        nfft = 1 << 15
        spec = np.abs(np.fft.rfft(pc - pc.mean(), nfft))
        spec[0] = 0
        f = np.argmax(spec) / nfft                                             # cycles per sample
        period[j] = S_off["stride"] / f if f > 0 else np.nan
    abs_amp = (Rw - mean_r).norm(dim=-1).mean(0).numpy()
    d_centre = (dyn.rates(S_off["x"]) - mean_r).norm(dim=-1).numpy() / np.maximum(abs_amp, 1e-300)
    d_centre[~S_off["ok"] | (amp < 1e-6)] = np.nan
    return dict(tag=tag(model), n_fp=n, run_steps=run_steps, window_steps=window_steps,
                iters_per_step=_iters_per_step(dyn), conv_last=S_off["conv_last"], conv_centre=S_off["conv_centre"],
                conv_window=S_off["conv_window"], n_distinct=S_off["n_distinct"], ok_off=S_off["ok"], ok_on=S_on["ok"],
                **{f"off_{k}": v for k, v in c_off.items()}, **{f"on_{k}": v for k, v in c_on.items()},
                lead_off=_leading_complex(c_off["eigs"]), lead_on=_leading_complex(c_on["eigs"]),
                rhythm_amp=amp, rhythm_period=period, d_centre=d_centre)


def perturb_paths(model, n_trials=300, n_pairs=60, eps=tuple(np.round(np.arange(0, 1.501, 0.05), 2)), n_tau_end=200,
                  n_steps_paths=20, back_tol=0.01, **overrides):
    """Push the end-of-planning state towards another plan's, then follow (a) the state with the reward held on and
    (b) the behaviour in the trial as trained (problem set 1, part 5; Sussillo & Barak 2013, Fig. 3).
    STA, working-memory and continual models only ({} for the others).

    trials     n_trials trials run as trained in the model's own condition (STA: continual), noise during planning
               as in every analysis, noiseless after it. pairs (i, j): same start location, different executed paths
               in the unperturbed run (n_pairs).
    push       at the end of planning, x_i <- x_i + eps (x_j - x_i) ("towards"), or by the same distance in a random
               direction ("random"), in the model's state coordinates; for the STAs then mapped to the nearest valid
               state (dyn.project: normalised, clamped log-rates).
    (b)        the trial then runs as trained, noiselessly, from the pushed state; the executed path (6 locations) is
               compared with i's and j's unperturbed paths: follow_own, follow_other (fraction of moves; (eps, pairs)),
               outcome 0 = i's whole path, 1 = j's whole path, 2 = neither.
    (a)        from the pushed state, i's own end-of-planning input held on, location held, noiseless, n_tau_end tau:
               returned (distance to i's fixed point < back_tol same-start spreads; nan where no fixed point was
               found for i; state_valid), d_end. Fixed points of i and j under their own inputs: _find_fixed_points.
    switch     eps_beh: smallest eps whose behaviour is not i's path; eps_state: smallest eps that does not return.
    example    one pair whose unperturbed paths both follow their optimal plans and differ at the first move, chosen
               as typical (ex_rule): the one whose state switch (eps_state; STA) or behaviour switch (eps_beh;
               RNNs) is closest to the median over pairs, counting "never" as beyond every eps; if the median pair
               never switches, the first eligible pair that never switches.
               ex_paths, (a) every 0.1 step for n_steps_paths steps (ex_t, in steps), projected on 3
               principal components fit to all its paths (ex_var), ex_dist (distance to i's settled state, same-start spreads), ex_fp_own/other
               (settled states of i and j under their own inputs, projected), ex_locs (executed locations, (eps,
               6)), ex_own_path, ex_other_path, ex_opt_own/other, ex_start, maze (adjacency, side)."""
    tg = tag(model)
    if tg == "sta_memory" or tg.startswith("continual_jitter"):
        return {}
    P = {**PARAMS, **overrides}
    dyn, env = load(model, n_trials, P["seed"])
    own = own_condition(model, dyn)

    def run(x_override=None):
        torch.manual_seed(P["seed"] + 11); np.random.seed(P["seed"] + 11)
        return dyn.run_trials(env, own, x_override=x_override, noiseless_execution=True)

    base = run()
    x_end = base["x_end"]
    same = (run(x_end)["locs"] == base["locs"]).all().item()             # the override reproduces the batch
    start, opt = base["start"].numpy(), base["optimal_plan"].numpy()
    path = base["locs"].numpy().T                                          # (B, 6) executed locations
    scale = _same_start_scale(dyn.rates(x_end), start)

    rng = np.random.default_rng(P["seed"])
    I, J = [], []
    for i in rng.permutation(len(start)):
        cand = np.where((start == start[i]) & (path != path[i]).any(1))[0]
        if len(cand):
            I.append(i); J.append(rng.choice(cand))
        if len(I) == n_pairs:
            break
    I, J = np.array(I), np.array(J)
    n, E = len(I), np.asarray(eps, dtype=float)
    valid = getattr(dyn, "project", lambda x: x)                         # STA: pushed log-rates back to valid states
    delta = x_end[J] - x_end[I]
    v = torch.randn(n, dyn.N, dtype=dyn.dtype, generator=torch.Generator().manual_seed(P["seed"]))
    v = v / v.norm(dim=1, keepdim=True) * delta.norm(dim=1, keepdim=True)

    # (b) behaviour
    out = {}
    for name, dirn in [("towards", delta), ("random", v)]:
        locs = []
        for e in E:
            xo = x_end.clone()
            xo[I] = valid(x_end[I] + e * dirn)
            locs.append(run(xo)["locs"].numpy().T[I])                          # (n, 6)
        locs = np.stack(locs)                                                   # (eps, n, 6)
        f_own, f_other = (locs == path[I][None]).mean(-1), (locs == path[J][None]).mean(-1)
        outcome = np.where(f_own == 1, 0, np.where(f_other == 1, 1, 2))
        out[name] = dict(locs=locs, follow_own=f_own, follow_other=f_other, outcome=outcome)

    # (a) state, reward held on
    u_i, u_j = dyn.prepare(base["obs_end"][I]), dyn.prepare(base["obs_end"][J])
    Si, Sj = _find_fixed_points(dyn, x_end[I], u_i), _find_fixed_points(dyn, x_end[J], u_j)
    x_i, x_j, valid_fp = Si["x"], Sj["x"], Si["ok"]
    X0 = valid(torch.cat([x_end[I] + e * delta for e in E] + [x_end[I] + e * v for e in E]))
    U = u_i.repeat(2 * len(E), 1)
    X = fp.rollout(dyn, X0, U, [n_tau_end])[-1]
    d_end = ((dyn.rates(X) - dyn.rates(x_i).repeat(2 * len(E), 1)).norm(dim=-1) / scale).numpy().reshape(2, len(E), n)
    returned = np.where(valid_fp[None, None], d_end < back_tol, np.nan)      # nan: no fixed point found for i

    def first(mask):                                                            # smallest eps where mask holds
        return np.array([E[np.argmax(m)] if m.any() else np.nan for m in mask.T])
    left = returned[0] == 0                                                     # did not return (False where nan)

    R = dict(tag=tg, condition=own, eps=E, n_pairs=n, n_trials=n_trials, scale=scale, back_tol=back_tol,
             override_reproduces=same, pairs=np.stack([I, J], 1),
             d_end_towards=d_end[0], d_end_random=d_end[1], returned_towards=returned[0], returned_random=returned[1],
             state_valid=valid_fp, eps_state=np.where(valid_fp, first(left), np.nan),
             eps_beh=first(out["towards"]["outcome"] != 0))
    for name in ["towards", "random"]:
        for key in ["follow_own", "follow_other", "outcome"]:
            R[f"{key}_{name}"] = out[name][key]

    # example pair
    ok = (path[I] == opt[I]).all(1) & (path[J] == opt[J]).all(1) & (path[I][:, 0] != path[J][:, 0])
    ok = ok if ok.any() else np.ones(n, bool)
    if model in REFERENCES:                                                    # STA: where the state switches
        crit, rule = R["eps_state"], "state switch"
        ok = ok & valid_fp if (ok & valid_fp).any() else ok
    else:                                                                      # RNNs: where behaviour switches
        crit, rule = R["eps_beh"], "behaviour switch"
    c = np.where(np.isnan(crit), np.inf, crit)                                 # never switches: beyond every eps
    med = np.median(c)                                                         # typical pair: closest to the median
    if np.isinf(med) or not np.isfinite(c[ok]).any():
        k, rule = int(np.argmax(ok & np.isinf(c))) if (ok & np.isinf(c)).any() else int(np.argmax(ok)), f"no {rule} (typical)"
    else:
        k = int(np.nanargmin(np.where(ok & np.isfinite(c), np.abs(c - med), np.nan)))
    i, j = I[k], J[k]
    X0 = valid(torch.stack([x_end[i] + e * delta[k] for e in E]))
    step_tau = _iters_per_step(dyn) / dyn.tau
    T = fp.trajectory(dyn, X0, u_i[[k] * len(E)], n_steps_paths * step_tau, every_tau=step_tau / 10)   # (T, eps, N)
    Rt = dyn.rates(T)
    proj, var = _pca3(Rt.numpy())
    R.update(ex_pair=np.array([i, j]), ex_rule=rule, ex_switch=crit[k], ex_paths=proj(Rt.numpy()), ex_var=var[:3],
             ex_t=np.arange(T.shape[0]) / 10, step_tau=step_tau,
             ex_dist=((Rt - dyn.rates(x_i[[k]])[None]).norm(dim=-1) / scale).numpy(),
             ex_fp_own=proj(dyn.rates(x_i[[k]]).numpy())[0], ex_fp_other=proj(dyn.rates(x_j[[k]]).numpy())[0],
             ex_x_own=proj(dyn.rates(x_end[[i]]).numpy())[0], ex_x_other=proj(dyn.rates(x_end[[j]]).numpy())[0],
             ex_locs=out["towards"]["locs"][:, k], ex_own_path=path[i], ex_other_path=path[j],
             ex_opt_own=opt[i], ex_opt_other=opt[j], ex_start=int(start[i]),
             ex_follow_own=out["towards"]["follow_own"][:, k], ex_follow_other=out["towards"]["follow_other"][:, k],
             maze=env.adjacency[0].numpy(), side=int(round(np.sqrt(env.num_locs))))
    return R


def phase_decoding(model, off_steps=10, **overrides):
    """Plan decoding against the phase within the environment step, sampled 10 times per step (every RNN iteration;
    every 40 STA iterations), with two decoders: trained on the separate decoder trials at the end of planning and
    applied at every time (end), or retrained on the decoder trials at each time (time). Against the optimal plan.
    Jitter networks ({}): their steps have no fixed length.

    reward off  location held, reward removed, noiseless, off_steps steps from the end of planning (the same trials
                as fixed_points): off_end, off_time (off_steps * 10, 6 plan steps); sample k is phase (k mod 10) + 1 of
                step k // 10 + 1.
    execution   the trial as trained (own condition, noise as in training; the same trials as execution): during
                execution step s (0-5, s moves already made) the remaining plan steps s..5 are scored; exec_end,
                exec_time (6 steps, 10 phases), mean over the remaining plan steps; phase 10 is the end of the step,
                where the action is read out. exec_floor: each remaining plan step predicted from the start location.
    floor       off_floor: each plan step predicted from the start location (chance)."""
    tg = tag(model)
    if tg.startswith("continual_jitter"):
        return {}
    P = {**PARAMS, **overrides}
    dyn, env = load(model, P["n_trials"], P["seed"])
    its = _iters_per_step(dyn)
    stride = its // 10
    L_ = env.num_locs
    R = dict(tag=tg, phases=np.arange(1, 11), off_steps=off_steps, stride=stride)

    # reward off (same batches as fixed_points)
    for cond in ["continual", "planning_only"]:
        d = dyn.run_trials(env, cond)
    dd = dyn.run_trials(env, "planning_only")
    opt, opt_d = d["optimal_plan"].numpy(), dd["optimal_plan"].numpy()
    dec_end = fp.PlanDecoders(L=L_).fit(dyn.rates(dd["x_end"]), opt_d)
    x, xd = d["x_end"], dd["x_end"]
    u = dyn.prepare(fp.scale_reward(env, d["obs_end"], 0.0))
    ud = dyn.prepare(fp.scale_reward(env, dd["obs_end"], 0.0))
    acc_end, acc_time = [], []
    with torch.no_grad():
        for _ in range(off_steps * 10):
            for _ in range(stride):
                x, xd = dyn.F(x, u), dyn.F(xd, ud)
            r, rd = dyn.rates(x), dyn.rates(xd)
            dec_k = fp.PlanDecoders(L=L_, Cs=(0.1, 1.0), cv=3).fit(rd, opt_d)
            acc_end.append((dec_end.decode(r)[0] == opt).mean(0))
            acc_time.append((dec_k.decode(r)[0] == opt).mean(0))
    R.update(off_end=np.array(acc_end), off_time=np.array(acc_time),
             off_floor=(fp.start_baseline(dd["start"].numpy(), opt_d, d["start"].numpy()) == opt).mean(0))

    # execution, the trial as trained (own condition): the analysis trials (the same batch as execution) and then
    # separate decoder trials; only the execution-phase states are kept
    dyn, env = load(model, P["n_trials"], P["seed"])
    own = own_condition(model, dyn)

    def exec_states():
        e = dyn.run_trials(env, own, record_every_tau=stride / dyn.tau, record_all=True)
        st = np.asarray(e["traj_step"])
        X = e["traj_all"][st >= 0]                                             # (6 * 10, B, N), steps 0..5
        return X, e["optimal_plan"].numpy(), e["start"].numpy(), e["x_end"]

    Xa, opt_a, start_a, _ = exec_states()
    Xd, opt_d, start_d, xend_d = exec_states()
    dec_end = fp.PlanDecoders(L=L_).fit(dyn.rates(xend_d.float()), opt_d)
    floor_plan = fp.start_baseline(start_d, opt_d, start_a)
    n_exec = Xa.shape[0] // 10
    ex_end, ex_time, ex_floor = np.zeros((n_exec, 10)), np.zeros((n_exec, 10)), np.zeros(n_exec)
    for s in range(n_exec):
        ex_floor[s] = (floor_plan == opt_a)[:, s:].mean()
        for p in range(10):
            k = s * 10 + p
            ra, rd = dyn.rates(Xa[k].double()), dyn.rates(Xd[k].double())
            ex_end[s, p] = (dec_end.decode(ra)[0][:, s:] == opt_a[:, s:]).mean()
            dec_k = fp.PlanDecoders(L=L_, Cs=(0.1, 1.0), cv=3).fit(rd, opt_d[:, s:])
            ex_time[s, p] = (dec_k.decode(ra)[0] == opt_a[:, s:]).mean()
    R.update(condition=own, exec_end=ex_end, exec_time=ex_time, exec_floor=ex_floor)
    return R


COMPUTE = {"training": training, "behaviour": behaviour, "chance": chance, "execution": execution, "stimulation": stimulation,
           "fixed_points": fixed_points, "swap_sweep": swap_sweep, "trajectories": trajectories,
           "end_of_planning": end_of_planning, "reward_off_fixed_points": reward_off_fixed_points,
           "perturb_paths": perturb_paths, "phase_decoding": phase_decoding}
