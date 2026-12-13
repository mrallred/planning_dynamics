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
`STADynamics` implements this for the STA (kappa=0, Eq. 3) and the STA with memory (kappa=1, Eq. 4);
`RNNDynamics` for a trained VanillaRNN (Eq. 1). Adapters may also provide `jacobian(x, u)` in closed form.
"""
import warnings

import numpy as np
import torch
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import envs, checkpoint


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

    def project(self, x):
        """The nearest valid state, as one iteration leaves it: each subspace normalised (log-sum-exp 0) and clamped
        to [floor, 0]. For states built by hand (pushes), which can leave that set."""
        z = x.reshape(len(x), self.T1, self.L)
        z = z - z.logsumexp(-1, keepdim=True)
        return z.clamp(self.floor, 0.0).reshape(len(x), -1)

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

    def run_trials(self, env, condition, record_every_tau=None, record_all=False, x_override=None,
                   noiseless_execution=False):
        """Run one batch of full trials (planning, then execution with greedy actions), with noise, as pysta does.
        x_override (B, N): replaces the state at the end of planning (before the first action; x_end is then the
        replaced state). noiseless_execution: no recurrent noise after planning. 'locs': the location after each
        action (actions, B).
        Returns end-of-planning state and input, the state after execution step 0 (reward already off in the
        working-memory condition, agent not yet moved), start locations, optimal plans, rewards, accuracy, and
        whether each action was optimal ('correct_steps', actions x B). With `record_every_tau`, also the
        planning-phase trajectory, 'traj_planning' (snapshots, B, N), float32; with record_all as well, the whole
        trial, 'traj_all', and the step each snapshot belongs to, 'traj_step' (planning steps < 0)."""
        set_condition(env, condition)
        env.reset()
        B = env.batch
        start, opt, rews = env.loc.clone(), optimal_plans(env), env.rews.clone()
        z = torch.full((B, self.N), -np.log(self.L), dtype=self.dtype)
        out, correct, locs = {}, [], []
        rec = int(record_every_tau * self.tau) if record_every_tau else None
        traj = [z.float()] if rec else None
        steps = [env.step_num] if rec else None
        while not torch.all(env.finished):
            obs = env.observation()
            u = self.prepare(obs)
            for it in range(self.iters_per_step):
                noise = None if (noiseless_execution and env.step_num >= 0) else \
                    torch.randn(B, self.N, dtype=self.dtype) * self.rec_noise
                z = self.F(z, u, noise=noise, shift=(env.step_num > 0 and it < self.tau * self.shift_time))
                if rec and (env.step_num < 0 or record_all) and (it + 1) % rec == 0:
                    traj.append(z.float()); steps.append(env.step_num)
            if env.step_num == -1 and x_override is not None:
                z = x_override.to(self.dtype).clone()
            if env.step_num == -1:
                out["x_end"], out["obs_end"] = z.clone(), obs.clone()
            if env.step_num == 0:
                out["x_exec0"] = z.clone()
            pi = self.rates(z).reshape(B, self.T1, self.L)[:, 1].float()  # policy = subspace 1
            adj = env.adjacency[env.batch_inds, env.loc]
            action = ((pi + 1e-20) * adj).argmax(-1)
            executing = env.step_num >= 0
            if executing:
                ok = env.optimal_actions()[env.batch_inds, action]
                ok[env.finished] = float("nan")
                correct.append(ok)
            env.step(action)
            if executing:
                locs.append(env.loc.clone())
        out.update(start=start, optimal_plan=opt, rews=rews, correct_steps=torch.stack(correct), locs=torch.stack(locs),
                   accuracy=torch.nanmean(torch.stack(correct)).item(), condition=condition)
        if rec:
            steps = np.array(steps)
            out["traj_planning"] = torch.stack(traj)[steps < 0] if record_all else torch.stack(traj)
            if record_all:
                out["traj_all"], out["traj_step"] = torch.stack(traj), steps
        return out


# ---------------------------------------------------------------- the RNN adapter

def condition_of(kwargs):
    """Training condition of a network from its kwargs."""
    if kwargs["working_memory"]:
        return "planning_only"
    return "continual" if isinstance(kwargs["iters_per_action"], int) else "continual_jitter"


class RNNDynamics:
    """A trained VanillaRNN (report Eq. 1). State x = pre-activations (B, N); rates ReLU(x); speed measured on x.

    One iteration:  x <- (1 - a) x + a (W_rec ReLU(x) + W_in u + b_rec)   (+ noise inside the bracket, as in pysta).
    """

    def __init__(self, rnn, dtype=torch.float64):
        assert not rnn.nonlin_output, "only the linear readout is implemented"
        g = lambda p: p.detach().to(dtype)
        self.W, self.W_in = g(rnn.Wrec), g(rnn.Win)
        self.b, self.x0 = g(rnn.brec)[:, 0], g(rnn.z0)[:, 0]
        self.W_out, self.b_out = g(rnn.Wout), g(rnn.bout)[:, 0]
        self.tau, self.N, self.dtype = float(rnn.tau), rnn.Nrec, dtype
        self.alpha = 1.0 / self.tau
        self.iters_per_step, self.rec_noise = rnn.iters_per_action, rnn.rec_noise
        self.name, self.condition, self.kwargs = "rnn", None, {}

    @classmethod
    def from_checkpoint(cls, path, n_trials, seed=0, planning_steps=6):
        """Load a trained network and a batch environment in its own training maze, planning fixed at
        `planning_steps`, input noise off (frozen, clean inputs for the analysis). Returns (dyn, env)."""
        np.random.seed(seed)
        torch.manual_seed(seed)
        rnn, env, ck = checkpoint.load_model(path, batch_size=n_trials, planning_steps=[planning_steps])
        env.inp_noise = env.inp_noise_planning = 0.0
        dyn = cls(rnn)
        dyn.kwargs, dyn.condition = dict(ck["kwargs"]), condition_of(ck["kwargs"])
        dyn.name = f"{ck['kwargs'].get('run_name', dyn.condition)}_seed{ck['kwargs']['seed']}"
        return dyn, env

    # -- adapter interface
    def prepare(self, obs):
        return obs.to(self.dtype) @ self.W_in.T + self.b

    def rates(self, x):
        return torch.relu(x)

    def readout_plan(self, x):
        return None                                                       # no explicit plan units

    def F(self, x, u, noise=None):
        drive = torch.relu(x) @ self.W.T + u
        if noise is not None:
            drive = drive + noise
        return (1 - self.alpha) * x + self.alpha * drive

    def jacobian(self, x, u):
        """Closed form: J = (1 - a) I + a W_rec diag(1[x > 0]), for each point (B, N, N)."""
        D = (x > 0).to(self.dtype)
        return (1 - self.alpha) * torch.eye(self.N, dtype=self.dtype) + self.alpha * self.W[None] * D[:, None, :]

    def policy(self, x):
        return torch.softmax(torch.relu(x) @ self.W_out.T + self.b_out, -1)

    def run_trials(self, env, condition, record_every_tau=None, record_all=False, x_override=None,
                   noiseless_execution=False):
        """As STADynamics.run_trials, for the RNN: greedy actions over reachable locations, recurrent noise as in
        training, a random 9-11 iterations per step for networks trained that way. x_override, noiseless_execution
        and 'locs' as there."""
        set_condition(env, condition)
        env.reset()
        B = env.batch
        start, opt, rews = env.loc.clone(), optimal_plans(env), env.rews.clone()
        x = self.x0.expand(B, -1).clone()
        out, correct, locs = {}, [], []
        rec = int(record_every_tau * self.tau) if record_every_tau else None
        traj = [x.float()] if rec else None
        steps = [env.step_num] if rec else None
        k = 0
        while not torch.all(env.finished):
            obs = env.observation()
            u = self.prepare(obs)
            n_it = self.iters_per_step if isinstance(self.iters_per_step, int) else int(np.random.choice(self.iters_per_step))
            for _ in range(n_it):
                noise = None if (noiseless_execution and env.step_num >= 0) else \
                    torch.randn(B, self.N, dtype=self.dtype) * self.rec_noise
                x = self.F(x, u, noise=noise)
                k += 1
                if rec and (env.step_num < 0 or record_all) and k % rec == 0:
                    traj.append(x.float()); steps.append(env.step_num)
            if env.step_num == -1 and x_override is not None:
                x = x_override.to(self.dtype).clone()
            if env.step_num == -1:
                out["x_end"], out["obs_end"] = x.clone(), obs.clone()
            if env.step_num == 0:
                out["x_exec0"] = x.clone()
            adj = env.adjacency[env.batch_inds, env.loc]
            action = ((self.policy(x).float() + 1e-20) * adj).argmax(-1)
            executing = env.step_num >= 0
            if executing:
                ok = env.optimal_actions()[env.batch_inds, action]
                ok[env.finished] = float("nan")
                correct.append(ok)
            env.step(action)
            if executing:
                locs.append(env.loc.clone())
        out.update(start=start, optimal_plan=opt, rews=rews, correct_steps=torch.stack(correct), locs=torch.stack(locs),
                   accuracy=torch.nanmean(torch.stack(correct)).item(), condition=condition)
        if rec:
            steps = np.array(steps)
            out["traj_planning"] = torch.stack(traj)[steps < 0] if record_all else torch.stack(traj)
            if record_all:
                out["traj_all"], out["traj_step"] = torch.stack(traj), steps
        return out


# ---------------------------------------------------------------- plan decoding

class PlanDecoders:
    """One L2-regularised logistic regression per future step d = 1..T, from rates to the location d steps ahead
    on the optimal path. Regularisation strength chosen by 5-fold cross-validation on the training trials."""

    def __init__(self, L=16, Cs=(0.01, 0.1, 1.0, 10.0), cv=5):
        self.L, self.Cs, self.cv, self.models = L, Cs, cv, []

    def fit(self, rates, plans):
        X = np.asarray(rates, dtype=np.float64)
        self.models = []
        for d in range(plans.shape[1]):
            clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=list(self.Cs), cv=self.cv, max_iter=3000,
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


def start_baseline(start_train, plans_train, start_test):
    """Floor for plan decoding: predict each future step from the start location alone, as the most common
    optimal location at that step among training trials from the same start. Returns (B_test, T)."""
    start_train, plans_train, start_test = map(np.asarray, (start_train, plans_train, start_test))
    T, L = plans_train.shape[1], int(max(plans_train.max(), start_test.max())) + 1
    table = {s: [np.bincount(plans_train[start_train == s, d], minlength=L).argmax() for d in range(T)]
             for s in np.unique(start_train)}
    return np.array([table.get(s, [-1] * T) for s in start_test])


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


def rollout(dyn, x, u, times_tau):
    """Noiseless states at the given times (in tau, ascending, multiples of 1/tau iterations) under constant
    input u, starting from x at time 0: (len(times_tau), B, N)."""
    its = [int(round(t * dyn.tau)) for t in times_tau]
    out, done = [], 0
    with torch.no_grad():
        for k in its:
            for _ in range(k - done):
                x = dyn.F(x, u)
            done = k
            out.append(x)
    return torch.stack(out)


class StepMap:
    """One environment step of a model: G(x) = F^K(x) under constant input, K = iterations per step.
    Every fixed point of F is a fixed point of G; G also has fixed points at cycles locked to the step, so
    finding none rules out plan-specific step-locked cycles as well as point attractors. Times (tau) are
    counted in steps, so find_fixed_points(StepMap(dyn), ..., pre_relax_tau=20) pre-relaxes 20 steps."""

    def __init__(self, dyn, K=None):
        its = dyn.iters_per_step
        self.dyn, self.K = dyn, int(K or (its if isinstance(its, int) else round(float(np.mean(its)))))
        self.N, self.dtype, self.tau = dyn.N, dyn.dtype, 1
        if hasattr(dyn, "coords"):
            self.coords = dyn.coords
        if hasattr(dyn, "jacobian"):
            self.jacobian = self._jacobian

    def F(self, x, u):
        for _ in range(self.K):
            x = self.dyn.F(x, u)
        return x

    def _jacobian(self, x, u):
        """dG/dx: the product of the single-iteration Jacobians along the step."""
        J = torch.eye(self.N, dtype=self.dtype).expand(len(x), -1, -1)
        for _ in range(self.K):
            J = self.dyn.jacobian(x, u) @ J
            x = self.dyn.F(x, u)
        return J

    def rates(self, x):
        return self.dyn.rates(x)


def jacobian(dyn, x, u):
    """dF/dx at each point (B, N, N): the adapter's closed form if it has one, else autograd."""
    if hasattr(dyn, "jacobian"):
        return dyn.jacobian(x, u)
    f = lambda xi, ui: dyn.F(xi[None], ui[None])[0]
    return torch.func.vmap(torch.func.jacrev(f))(x, u)


def residual_q(dyn, x, u):
    """q(x) = 1/2 |F(x) - x|^2 in state coordinates (the quantity the Gauss-Newton search drives to zero)."""
    return 0.5 * ((dyn.F(x, u) - x) ** 2).sum(-1)


def newton_fixed_points(dyn, x0, u, max_iter=60, tol=1e-24, chunk=25, max_halvings=40, patience=5, min_gain=1e-3):
    """Minimise q(x) = 1/2 |F(x) - x|^2 from each starting point by damped Gauss-Newton.

    Each step solves (J - I) dx = -(F(x) - x) (LU; least squares where that matrix is singular, e.g. along the
    marginal directions of the STA with memory), then halves the step until q decreases. For the ReLU RNN, F is
    affine within an activation pattern, so a full step lands exactly on that pattern's fixed point and iterating
    updates the pattern (the idea behind SCYFI, Eisenmann et al. 2023); convergence is to machine precision.
    A search stops when q < tol, when no step decreases q, or when q has fallen by less than a fraction min_gain
    over `patience` iterations (stalled away from a fixed point). Returns the points, their q, and the number of
    iterations used (B,)."""
    xs, qs, its = [], [], []
    for s in range(0, len(x0), chunk):
        x, uu = x0[s:s + chunk].clone(), u[s:s + chunk]
        q = residual_q(dyn, x, uu)
        it = torch.zeros(len(x), dtype=torch.long)
        live = q > tol
        eye = torch.eye(x.shape[1], dtype=x.dtype)
        hist = [q.clone()]
        for _ in range(max_iter):
            ids = torch.where(live)[0]
            if len(ids) == 0:
                break
            xa, ua, qa = x[ids], uu[ids], q[ids]
            r = dyn.F(xa, ua) - xa
            A = jacobian(dyn, xa, ua) - eye
            dx, info = torch.linalg.solve_ex(A, -r)
            bad = (info != 0) | ~torch.isfinite(dx).all(1)
            if bad.any():
                dx[bad] = torch.linalg.lstsq(A[bad], -r[bad].unsqueeze(-1)).solution[..., 0]
            t = torch.ones(len(ids), dtype=x.dtype)
            xn = xa + dx
            qn = residual_q(dyn, xn, ua)
            for _ in range(max_halvings):
                worse = ~(qn < qa)
                if not worse.any():
                    break
                t[worse] /= 2
                xn[worse] = xa[worse] + t[worse, None] * dx[worse]
                qn[worse] = residual_q(dyn, xn[worse], ua[worse])
            ok = qn < qa
            x[ids[ok]], q[ids[ok]] = xn[ok], qn[ok]
            it[ids] += 1
            live[ids[~ok]] = False                       # no decrease possible
            hist.append(q.clone())
            if len(hist) > patience:
                live &= ~(q > (1 - min_gain) * hist[-1 - patience])   # stalled
            live &= q > tol
        xs.append(x); qs.append(q); its.append(it)
    return torch.cat(xs), torch.cat(qs), torch.cat(its)


def classify_jacobian(J, tau, eig_tol=1e-6):
    """Linear stability of fixed points from the Jacobian of one iteration, J (B, N, N). Returns a dict of (B,)
    arrays: rho (largest |lambda|), n_unstable (|lambda| > 1), n_marginal (|lambda| = 1 within eig_tol),
    t_slow (decay time of the slowest mode, in tau; inf if rho >= 1), dom_period (period in iterations of the
    dominant eigenvalue's rotation; inf if it is real), and the eigenvalues themselves (B, N), complex."""
    lam = torch.linalg.eigvals(J)
    mag = lam.abs()
    rho = mag.max(1).values
    dom = lam[torch.arange(len(lam)), mag.argmax(1)]
    ang = dom.angle().abs()
    with np.errstate(divide="ignore"):
        period = np.where(ang.numpy() > 1e-9, 2 * np.pi / ang.numpy(), np.inf)
        t_slow = np.where(rho.numpy() < 1, -1.0 / np.log(rho.numpy()) / tau, np.inf)
    return dict(rho=rho.numpy(), n_unstable=(mag > 1 + eig_tol).sum(1).numpy(),
                n_marginal=((mag - 1).abs() <= eig_tol).sum(1).numpy(), t_slow=t_slow, dom_period=period,
                eigs=lam.numpy())


def jacobian_eigs(dyn, x, u, chunk=50):
    """Eigenvalues of dF/dx at each point: the adapter's closed-form `jacobian` if it has one, else autograd.
    Computed in chunks of points (an 800 x 800 Jacobian per point adds up quickly)."""
    def f(xi, ui):
        return dyn.F(xi[None], ui[None])[0]
    jac = getattr(dyn, "jacobian", None) or torch.func.vmap(torch.func.jacrev(f))
    return torch.cat([torch.linalg.eigvals(jac(x[i:i + chunk], u[i:i + chunk])) for i in range(0, len(x), chunk)])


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


def classify_endpoints(end_plan, end_ok, own_plan, ref_start, ref_rews, A, top=0.99, ref_plan=None):
    """Reward-on test. Each endpoint is 'own' (keeps its start state's baseline plan, which the reference reward
    does not favour), 'favoured' (a path the reference reward favours: in the top 1% of all valid paths from that
    start, or the reference trial's own decoded plan if `ref_plan` is given), or 'neither'. Also returns the reward
    percentile of each endpoint. `ref_plan` matters for imperfect decoders: a decoded plan with one wrong step is
    not a valid path and so has no reward rank, even when the state is the reference trial's own attractor."""
    end_plan, own_plan = torch.as_tensor(end_plan), torch.as_tensor(own_plan)
    end_ok = torch.as_tensor(end_ok)
    rank_end = reward_rank(end_plan, ref_start, ref_rews, A)
    rank_own = reward_rank(own_plan, ref_start, ref_rews, A)
    fav = end_ok & (rank_end >= top)
    if ref_plan is not None:
        fav = fav | (end_ok & (end_plan == torch.as_tensor(ref_plan)).all(1))
    own = end_ok & (end_plan == own_plan).all(1) & ~(rank_own >= top)
    label = np.full(len(end_plan), "neither", dtype=object)
    label[fav.numpy()] = "favoured"
    label[own.numpy()] = "own"
    return label, rank_end.numpy()
