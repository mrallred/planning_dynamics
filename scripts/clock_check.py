"""Seed check: does every working-memory network show the step clock, and does the one-step map G = F^K have
exact fixed points with reward off (location held)? Usage: python scripts/clock_check.py results/models/*/seed3*/final.pt > results/analysis/clock_check.jsonl"""
import json, sys, time
import numpy as np
import torch
from plandyn import fixedpoints as fp

N_TASK, N_HELD = 500, 100


def run(dyn, env, cond, plan_its, exe_its, seed=1):
    """One batch of task trials; returns accuracy and the median per-iteration speed |dr| (list of per-step arrays)."""
    np.random.seed(seed); torch.manual_seed(seed)
    fp.set_condition(env, cond); env.reset(); B = env.batch
    x = dyn.x0.expand(B, -1).clone(); correct, blocks = [], []
    while not torch.all(env.finished):
        u = dyn.prepare(env.observation())
        its = plan_its if env.step_num < 0 else exe_its
        n = its if isinstance(its, int) else int(np.random.choice(its))
        sp = []
        for _ in range(n):
            xn = dyn.F(x, u, noise=torch.randn(B, dyn.N, dtype=dyn.dtype) * dyn.rec_noise)
            sp.append((torch.relu(xn) - torch.relu(x)).norm(dim=1).median().item()); x = xn
        blocks.append((env.step_num, np.array(sp)))
        adj = env.adjacency[env.batch_inds, env.loc]
        a = ((dyn.policy(x).float() + 1e-20) * adj).argmax(-1)
        if env.step_num >= 0:
            ok = env.optimal_actions()[env.batch_inds, a]; ok[env.finished] = float("nan"); correct.append(ok)
        env.step(a)
    return torch.nanmean(torch.stack(correct)).item(), blocks


class StepMap:
    """One environment step of the network: G(x) = F^K(x) under constant input (K = 10 iterations)."""
    def __init__(self, dyn, K=10):
        self.d, self.K, self.N, self.tau, self.dtype = dyn, K, dyn.N, 1, dyn.dtype
    def F(self, x, u):
        for _ in range(self.K):
            x = self.d.F(x, u)
        return x
    def jacobian(self, x, u):
        J = torch.eye(self.N, dtype=self.dtype).expand(len(x), -1, -1)
        for _ in range(self.K):
            J = self.d.jacobian(x, u) @ J; x = self.d.F(x, u)
        return J
    def rates(self, x):
        return torch.relu(x)


def held(dyn, x, u, n_it=3000, keep=300):
    """Long noiseless run with constant input; late speed, lag-10 and lag-5 distances (rates)."""
    R = []
    with torch.no_grad():
        for i in range(n_it):
            x = dyn.F(x, u)
            if i >= n_it - keep:
                R.append(torch.relu(x))
    R = torch.stack(R)
    lag = lambda k: (R[k:] - R[:-k]).norm(dim=-1).median().item()
    return dict(speed=lag(1), lag5=lag(5), lag10=lag(10), norm=R.norm(dim=-1).median().item())


def check(path):
    t0 = time.time()
    dyn, env = fp.RNNDynamics.from_checkpoint(path, N_TASK, seed=0)
    own = dyn.condition if dyn.condition != "continual_jitter" else "continual"
    exe = dyn.iters_per_step                                    # 10, or [9, 10, 11] for jitter networks
    out = dict(net=dyn.name, condition=dyn.condition)
    out["acc_own"], blocks = run(dyn, env, own, 10, exe)
    out["acc_other"], _ = run(dyn, env, "planning_only" if own == "continual" else "continual", 10, exe)
    out["timing"] = {e: round(run(dyn, env, own, 10, e)[0], 3) for e in [8, 9, 10, 11, 12]}
    # task speed trace (fixed 10 iterations everywhere): end of planning, and the within-step modulation in execution
    _, b10 = run(dyn, env, own, 10, 10)
    plan = [s for k, s in b10 if k < 0]; exe_b = [s for k, s in b10 if k >= 1]
    out["plan_end_speed"] = float(plan[-1][-1])
    prof = np.stack(exe_b)                                      # (steps 1.., 10)
    out["exec_mod"] = float(np.mean((prof.max(1) - prof.min(1)) / prof.mean(1)))   # within-step modulation
    out["exec_profile"] = prof.mean(0).round(2).tolist()
    out["exec_profile_corr"] = float(np.mean([np.corrcoef(prof[i], prof[i + 1])[0, 1] for i in range(len(prof) - 1)]))
    # held location from end-of-planning states (working-memory condition trials, 6 planning steps)
    tr = dyn.run_trials(env, "planning_only")
    x0 = tr["x_end"][:N_HELD].to(dyn.dtype)
    u_off = dyn.prepare(fp.scale_reward(env, tr["obs_end"][:N_HELD], 0.0))
    u_on = dyn.prepare(tr["obs_end"][:N_HELD])
    out["held_off"], out["held_on"] = held(dyn, x0, u_off), held(dyn, x0, u_on)
    # one-step map G: fixed points with reward off
    G = StepMap(dyn, 10)
    xg, qg = fp.find_fixed_points(G, x0, u_off, steps=3000, lr=0.05, lr_final=1e-6, pre_relax_tau=20)
    qg = qg.numpy()
    xr = xg.clone()
    with torch.no_grad():
        for _ in range(200):
            xr = G.F(xr, u_off)
    stay = (torch.relu(xr) - torch.relu(xg)).norm(dim=1).numpy()
    rho = fp.jacobian_eigs(G, xg[:20], u_off[:20]).abs().max(1).values.numpy()
    out["G"] = dict(log10q_median=float(np.median(np.log10(qg + 1e-30))),
                    frac_q_lt_1e10=float((qg < 1e-10).mean()), frac_q_lt_1e6=float((qg < 1e-6).mean()),
                    moved_200_steps_median=float(np.median(stay)), frac_stay_lt_1e3=float((stay < 1e-3).mean()),
                    rho_median=float(np.median(rho)), rho_range=[float(rho.min()), float(rho.max())])
    out["seconds"] = round(time.time() - t0)
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(check(p)), flush=True)
