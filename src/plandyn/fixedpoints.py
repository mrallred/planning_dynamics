"""Fixed-point analysis of planning networks.

Follows the report's Methods: Plan decoding, Fixed and slow points, Reward-off test, Reward-on test.

The analysis functions are model-agnostic. A model enters through an adapter with:
    tau, N                      time constant (iterations) and state size
    prepare(obs) -> u           network input from an environment observation
    F(x, u) -> x                one noiseless iteration of the dynamics
    rates(x) -> r               firing rates (what the decoders see)
    coords(x)                   coordinates in which speed is measured (STA: rates; an RNN would use x itself)
    readout_plan(x)             the model's own plan if it has an explicit one (STA), else None
    run_trials(env)             one batch of trials -> dict (see STADynamics.run_trials)
`STADynamics` implements this for the STA (kappa=0, Eq. 3) and the STA with memory (kappa=1, Eq. 4).
An RNN adapter with the same methods can be added later without changing anything else.
"""
import warnings

import numpy as np
import torch
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import envs


# ---------------------------------------------------------------- environment helpers

def make_env(n_trials, condition="continual", seed=0, max_steps=6, planning_steps=6):
    """A batch of n_trials trials in one fixed maze (chosen by the seed), planning fixed at `planning_steps`."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    return envs.MazeEnv(batch_size=n_trials, max_steps=max_steps, planning_steps=[planning_steps],
                        working_memory=(condition == "planning_only"), changing_trial_maze=False,
                        inp_noise=0.0, inp_noise_planning=0.0)


def set_condition(env, condition):
    env.working_memory = (condition == "planning_only")


def reward_channels(env):
    return torch.as_tensor(env.obs_inds()["goal"])


def scale_reward(env, obs, c):
    """Observation with the reward input multiplied by c (c = 0 removes it)."""
    obs = obs.clone()
    obs[:, reward_channels(env)] *= c
    return obs


def optimal_plans(env):
    """Locations at delta = 1..T on the optimal path from each trial's start (dynamic programming)."""
    loc, plan = env.loc.clone(), []
    for t in range(env.max_steps):
        nxt = env.neighbors[env.batch_inds, loc]                       # (B, actions)
        v = env.vs[env.batch_inds[:, None], t + 1, nxt]
        loc = nxt[env.batch_inds, v.argmax(-1)]
        plan.append(loc)
    return torch.stack(plan, 1)


def path_reward(plan, rews):
    """Total reward of plans (B, T) under reward functions rews (B, T+1, L), excluding the start."""
    t = torch.arange(plan.shape[1]) + 1
    return rews[torch.arange(len(plan))[:, None], t[None], plan].sum(1)


def is_valid_path(plan, start, A):
    prev = torch.cat([start[:, None], plan[:, :-1]], 1)
    return (A[plan, prev] > 0).all(1)


def enumerate_paths(A, start, T):
    """All valid T-step paths from `start` (moves to adjacent locations or staying): LongTensor (n_paths, T)."""
    paths = torch.tensor([[start]])
    for _ in range(T):
        nxt = [torch.cat([p.expand(int((A[:, p[-1]] > 0).sum()), -1), torch.where(A[:, p[-1]] > 0)[0][:, None]], 1)
               for p in paths]
        paths = torch.cat(nxt, 0)
    return paths[:, 1:]


def reward_rank(plans, starts, rews, A):
    """Percentile of each plan's total reward among all valid paths from its start, under its own row of `rews`
    (0 = worst, 1 = best; ties count half). NaN for plans that are not valid paths."""
    plans, starts = torch.as_tensor(plans), torch.as_tensor(starts)
    T = plans.shape[1]
    out = torch.full((len(plans),), float("nan"), dtype=torch.float64)
    valid = is_valid_path(plans, starts, A)
    t = torch.arange(T) + 1
    for s in starts.unique().tolist():
        idx = torch.where((starts == s) & valid)[0]
        if len(idx) == 0:
            continue
        P = enumerate_paths(A, s, T)                                      # (n_paths, T)
        R_all = rews[idx][:, t[None, :], P].sum(-1).double()              # (n, n_paths)
        R = path_reward(plans[idx], rews[idx]).double()[:, None]
        out[idx] = ((R_all < R - 1e-9).double() + 0.5 * ((R_all - R).abs() <= 1e-9).double()).mean(1)
    return out


# ---------------------------------------------------------------- the STA adapter

class STADynamics:
    """The handcrafted STA of Jensen et al. (kappa = 0) or the STA with memory (kappa = 1).

    State x = z, the log-rates of (T+1) subspaces x L locations, flattened to (B, N).
    One iteration (report Eq. 3/4):  z <- Norm[(1 - a + a*kappa) z + a (u + log(W_fwd r + b_fwd) + log(W_bwd r + b_bwd))],
    with r = exp(z), the logs floored at `floor`, and z clipped to [floor, 0]. Same parameters as pysta.
    """

    def __init__(self, env, kappa=0.0, beta=9.0, tau=50.0, loc_strength=20.0, iters_per_step=400,
                 rec_noise=0.1, shift_time=2.0, floor=-100.0, dtype=torch.float64):
        self.kappa, self.beta, self.tau, self.loc_strength = kappa, beta, tau, loc_strength
        self.iters_per_step, self.rec_noise, self.shift_time, self.floor = iters_per_step, rec_noise, shift_time, floor
        self.alpha, self.dtype = 1.0 / tau, dtype
        self.T1, self.L = env.max_steps + 1, env.num_locs
        self.N = self.T1 * self.L
        A = env.adjacency[0].to(dtype)                                   # one fixed maze
        S = torch.diag(torch.ones(self.T1 - 1, dtype=dtype), -1)         # S[d+1, d] = 1
        W_fwd, W_bwd = torch.kron(S, A), torch.kron(S.T.contiguous(), A)              # subspace d -> d+1, and d+1 -> d
        self.W = torch.cat([W_fwd, W_bwd], 0)                            # (2N, N): one matmul for both
        self.b = torch.zeros(2 * self.N, dtype=dtype)
        self.b[:self.L] = 1.0                                            # boundary: no subspace before 0
        self.b[2 * self.N - self.L:] = 1.0                               # boundary: no subspace after T
        self.W_shift = torch.kron(S.T.contiguous(), torch.eye(self.L, dtype=dtype))   # execution-phase shift d+1 -> d
        self.log_floor = torch.tensor(floor, dtype=dtype)
        self.name = "sta_memory" if kappa else "sta"

    # -- adapter interface
    def prepare(self, obs):
        """Observation -> input: location onto subspace 0 (weight 20*beta), reward d steps ahead onto subspace d (beta)."""
        o = obs.to(self.dtype).reshape(len(obs), -1, self.L)
        u = o[:, [0] + list(range(2, self.T1 + 1)), :].clone()          # location, reward at t = 1..T
        u[:, 0] *= self.loc_strength
        u = self.beta * u
        return (u - u.logsumexp(-1, keepdim=True)).reshape(len(obs), -1)  # constant shift: removed by Norm anyway

    def rates(self, x):
        return x.exp()

    def coords(self, x):
        """Speed is measured on firing rates: log-differences between units at the floor (rate ~e^-100) are
        physically meaningless but would dominate |F(x) - x| in log coordinates."""
        return x.exp()

    def readout_plan(self, x):
        return x.reshape(len(x), self.T1, self.L)[:, 1:].argmax(-1)

    def F(self, x, u, noise=None, shift=False):
        r = x.exp()
        m = torch.maximum(r @ self.W.T + self.b, self.log_floor.exp()).log()
        drive = u + m[:, :self.N] + m[:, self.N:]
        if shift:
            drive = drive + torch.maximum(r @ self.W_shift.T, self.log_floor.exp()).log()
        if noise is not None:
            drive = drive + noise
        z = (1 - self.alpha + self.alpha * self.kappa) * x + self.alpha * drive
        z = z.reshape(len(x), self.T1, self.L)
        z = z - z.logsumexp(-1, keepdim=True)
        return z.clamp(self.floor, 0.0).reshape(len(x), -1)

    def run_trials(self, env, condition, record_every_tau=None):
        """Run one batch of full trials (planning, then execution with greedy actions), with noise, as pysta does.
        Returns end-of-planning state and input, the state after execution step 0 (reward already off in the
        planning-only condition, agent not yet moved), start locations, optimal plans, rewards, and accuracy.
        With `record_every_tau`, also the planning-phase trajectory, 'traj_planning' (snapshots, B, N), float32."""
        set_condition(env, condition)
        env.reset()
        B = env.batch
        start, opt, rews = env.loc.clone(), optimal_plans(env), env.rews.clone()
        z = torch.full((B, self.N), -np.log(self.L), dtype=self.dtype)
        out, correct = {}, []
        rec = int(record_every_tau * self.tau) if record_every_tau else None
        traj = [z.float()] if rec else None
        while not torch.all(env.finished):
            obs = env.observation()
            u = self.prepare(obs)
            for it in range(self.iters_per_step):
                noise = torch.randn(B, self.N, dtype=self.dtype) * self.rec_noise
                z = self.F(z, u, noise=noise, shift=(env.step_num > 0 and it < self.tau * self.shift_time))
                if rec and env.step_num < 0 and (it + 1) % rec == 0:
                    traj.append(z.float())
            if env.step_num == -1:
                out["x_end"], out["obs_end"] = z.clone(), obs.clone()
            if env.step_num == 0:
                out["x_exec0"] = z.clone()
            pi = self.rates(z).reshape(B, self.T1, self.L)[:, 1].float()  # policy = subspace 1
            adj = env.adjacency[env.batch_inds, env.loc]
            action = ((pi + 1e-20) * adj).argmax(-1)
            if env.step_num >= 0:
                ok = env.optimal_actions()[env.batch_inds, action]
                ok[env.finished] = float("nan")
                correct.append(ok)
            env.step(action)
        out.update(start=start, optimal_plan=opt, rews=rews,
                   accuracy=torch.nanmean(torch.stack(correct)).item(), condition=condition)
        if rec:
            out["traj_planning"] = torch.stack(traj)
        return out


# ---------------------------------------------------------------- plan decoding

class PlanDecoders:
    """One L2-regularised logistic regression per future step d = 1..T, from rates to the location d steps ahead
    on the optimal path. Regularisation strength chosen by 5-fold cross-validation on the training trials."""

    def __init__(self, L=16, Cs=(0.01, 0.1, 1.0, 10.0)):
        self.L, self.Cs, self.models = L, Cs, []

    def fit(self, rates, plans):
        X = np.asarray(rates, dtype=np.float64)
        self.models = []
        for d in range(plans.shape[1]):
            clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=list(self.Cs), cv=5, max_iter=3000,
                                                                      class_weight="balanced", scoring="accuracy"))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)   # sklearn API-change notices, not about this fit
                clf.fit(X, np.asarray(plans[:, d]))
            self.models.append(clf)
        return self

    def proba(self, rates):
        """(B, T, L) predicted probability of each location at each future step."""
        X = np.asarray(rates, dtype=np.float64)
        P = np.zeros((len(X), len(self.models), self.L))
        for d, clf in enumerate(self.models):
            P[:, d, clf.classes_] = clf.predict_proba(X)
        return P

    def decode(self, rates, threshold=None):
        """Decoded plan (B, T), per-step confidence (B, T), and whether every step clears `threshold`."""
        P = self.proba(rates)
        plan, conf = P.argmax(-1), P.max(-1)
        decodable = np.ones(len(P), bool) if threshold is None else (conf >= threshold).all(1)
        return plan, conf, decodable

    def choose_threshold(self, rates, true_plans, quantile=0.05):
        """Confidence threshold: the 5th percentile of the lowest per-step confidence among held-out trials
        whose whole plan is decoded correctly. Points below it are counted as encoding no plan."""
        plan, conf, _ = self.decode(rates)
        ok = (plan == np.asarray(true_plans)).all(1)
        self.threshold = float(np.quantile(conf[ok].min(1), quantile)) if ok.any() else 1.0
        return self.threshold


# ---------------------------------------------------------------- fixed and slow points

def speed(dyn, x, u):
    """q(x) = 1/2 |F(x) - x|^2 per point, in the adapter's coordinates (identity unless it defines `coords`)."""
    c = getattr(dyn, "coords", lambda v: v)
    return 0.5 * ((c(dyn.F(x, u)) - c(x)) ** 2).sum(-1)


def find_fixed_points(dyn, x0, u, steps=4000, lr=0.1, lr_final=1e-5, tol=1e-14, pre_relax_tau=10, verbose=False):
    """Minimise q from each initial state (all points as one batch; they don't interact) with Adam and an
    exponentially decaying learning rate, after `pre_relax_tau` time constants of noiseless dynamics (starting
    from states on trajectories, as in Sussillo & Barak). Returns the points and their q."""
    with torch.no_grad():
        for _ in range(int(pre_relax_tau * getattr(dyn, "tau", 1))):
            x0 = dyn.F(x0, u)
    x = x0.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    gamma = (lr_final / lr) ** (1.0 / steps)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
    for i in range(steps):
        opt.zero_grad()
        q = speed(dyn, x, u)
        if q.max().item() < tol:
            break
        q.sum().backward()
        opt.step()
        sched.step()
        if verbose and i % 500 == 0:
            print(f"step {i}: median q {q.median().item():.2e}, max q {q.max().item():.2e}")
    x = x.detach()
    return x, speed(dyn, x, u).detach()


def relax(dyn, x, u, n_tau=2000, check_every_tau=50, tol=1e-10):
    """Run the noiseless dynamics for up to n_tau time constants, stopping early once no state moves by more than
    `tol` (max abs change, in the adapter's coordinates) over `check_every_tau` time constants.
    Returns the final state and the time run (in tau)."""
    c = getattr(dyn, "coords", lambda v: v)
    chunk = int(check_every_tau * dyn.tau)
    done = 0
    with torch.no_grad():
        while done < n_tau:
            x_prev = x
            for _ in range(chunk):
                x = dyn.F(x, u)
            done += check_every_tau
            if (c(x) - c(x_prev)).abs().max().item() < tol:
                break
    return x, done


def trajectory(dyn, x, u, n_tau, every_tau=1.0):
    """Noiseless trajectory from x under fixed input u, recorded every `every_tau` time constants:
    (n_tau / every_tau + 1, B, N), starting with x itself."""
    step = int(every_tau * dyn.tau)
    out = [x]
    with torch.no_grad():
        for _ in range(int(n_tau / every_tau)):
            for _ in range(step):
                x = dyn.F(x, u)
            out.append(x)
    return torch.stack(out)


def jacobian_eigs(dyn, x, u):
    """Eigenvalues of dF/dx at each point (autograd, vectorised over points)."""
    def f(xi, ui):
        return dyn.F(xi[None], ui[None])[0]
    J = torch.func.vmap(torch.func.jacrev(f))(x, u)
    return torch.linalg.eigvals(J)


def cluster(points, tol):
    """Greedy clustering: each point joins the first earlier representative closer than `tol` (Euclidean),
    otherwise it becomes a new representative. Returns integer labels."""
    D = torch.cdist(points, points)
    labels = -np.ones(len(points), int)
    k = 0
    for i in range(len(points)):
        if labels[i] >= 0:
            continue
        members = ((D[i] < tol) & torch.as_tensor(labels < 0)).numpy()
        labels[members] = k
        k += 1
    return labels


# ---------------------------------------------------------------- counting

def count_curve(start, plans, ok, optimal, ns, n_draws=20, seed=0):
    """For random subsets of n trials, the mean over start locations of (distinct plans among points with ok=True,
    distinct optimal plans). plans/optimal: (B, T) arrays; ok: (B,) bool. Returns arrays over ns."""
    rng = np.random.default_rng(seed)
    start = np.asarray(start)
    out_found, out_opt = [], []
    for n in ns:
        f, o = [], []
        for _ in range(n_draws):
            idx = rng.choice(len(start), n, replace=False)
            for s in np.unique(start[idx]):
                sel = idx[start[idx] == s]
                f.append(len({tuple(p) for p in np.asarray(plans)[sel][np.asarray(ok)[sel]]}))
                o.append(len({tuple(p) for p in np.asarray(optimal)[sel]}))
        out_found.append(np.mean(f))
        out_opt.append(np.mean(o))
    return np.array(out_found), np.array(out_opt)


def classify_endpoints(end_plan, end_ok, own_plan, ref_start, ref_rews, A, top=0.99):
    """Reward-on test. Each endpoint is 'own' (keeps its start state's baseline plan, which the reference reward
    does not favour), 'favoured' (a path the reference reward favours: in the top 1% of all valid paths from that
    start), or 'neither'. Also returns the reward percentile of each endpoint."""
    end_plan, own_plan = torch.as_tensor(end_plan), torch.as_tensor(own_plan)
    end_ok = torch.as_tensor(end_ok)
    rank_end = reward_rank(end_plan, ref_start, ref_rews, A)
    rank_own = reward_rank(own_plan, ref_start, ref_rews, A)
    fav = end_ok & (rank_end >= top)
    own = end_ok & (end_plan == own_plan).all(1) & ~(rank_own >= top)
    label = np.full(len(end_plan), "neither", dtype=object)
    label[fav.numpy()] = "favoured"
    label[own.numpy()] = "own"
    return label, rank_end.numpy()
