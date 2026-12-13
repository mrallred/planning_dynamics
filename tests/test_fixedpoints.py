"""Tests for plandyn.fixedpoints: the STA adapter matches pysta's STA, and the analysis steps give known answers."""
import numpy as np
import pytest
import torch

from plandyn import agents, fixedpoints as fp


@pytest.fixture(scope="module")
def setup():
    env = fp.make_env(8, condition="continual", seed=3)
    sta = agents.SpaceTimeAttractor(env, adj_noise=0.0, adj_bias=0.0, rec_noise=0.0)  # calls env.reset()
    env.step_num = -1
    return env, sta


def _pysta_one_step(sta, z, obs, iters=1):
    sta.z, sta.r = z.clone().reshape(sta.batch, sta.num_modules, sta.num_locs).float(), None
    sta.r = sta.z.exp()
    sta.iters_per_action = iters
    sta.step(obs.clone())
    return sta.z.reshape(sta.batch, -1).double()


def _random_state(B, dyn, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(B, dyn.T1, dyn.L, generator=g, dtype=torch.float64) * 3
    return (z - z.logsumexp(-1, keepdim=True)).clamp(-100, 0).reshape(B, -1)


def test_input_matches_pysta(setup):
    env, sta = setup
    dyn = fp.STADynamics(env)
    obs = env.observation()
    ref = sta.obs_to_rew_func(obs.clone())[..., 0].reshape(env.batch, -1).double()
    assert torch.allclose(dyn.prepare(obs), ref, atol=1e-4)


@pytest.mark.parametrize("step_num,shift", [(-1, False), (1, True)])
def test_F_matches_pysta_step(setup, step_num, shift):
    """One noiseless iteration equals pysta's SpaceTimeAttractor.step, during planning and with the execution shift."""
    env, sta = setup
    dyn = fp.STADynamics(env)
    env.step_num = step_num
    obs = env.observation()
    z = _random_state(env.batch, dyn)
    ref = _pysta_one_step(sta, z, obs)
    ours = dyn.F(z, dyn.prepare(obs), shift=shift)
    env.step_num = -1
    assert torch.allclose(ours, ref, atol=1e-4), (ours - ref).abs().max()


def test_memory_variant_cancels_leak(setup):
    env, _ = setup
    """With kappa = 1 the update is Norm[z + a * (u + messages)]: no leak (report Eq. 4)."""
    sta, mem = fp.STADynamics(env), fp.STADynamics(env, kappa=1.0)
    z, u = _random_state(env.batch, sta), sta.prepare(env.observation())
    a = sta.alpha
    lhs = mem.F(z, u)
    r = z.exp()
    m = torch.maximum(r @ mem.W.T + mem.b, torch.tensor(-100.0, dtype=z.dtype).exp()).log()
    expected = (z + a * (u + m[:, :mem.N] + m[:, mem.N:])).reshape(-1, mem.T1, mem.L)
    expected = (expected - expected.logsumexp(-1, keepdim=True)).clamp(-100, 0).reshape(len(z), -1)
    assert torch.allclose(lhs, expected)


def test_fixed_point_finder_and_eigs_on_linear_map():
    """For F(x) = M x + c, the minimiser finds the fixed point and the Jacobian eigenvalues are those of M."""
    class Linear:
        tau, N = 1.0, 3
        M = torch.tensor([[0.5, 0.1, 0.0], [0.0, 0.8, 0.0], [0.0, 0.0, -0.3]], dtype=torch.float64)
        def F(self, x, u):
            return x @ self.M.T + u
    dyn = Linear()
    u = torch.tensor([[1.0, -2.0, 0.5]], dtype=torch.float64).repeat(4, 1)
    x_star = torch.linalg.solve(torch.eye(3, dtype=torch.float64) - dyn.M, u[0])
    x, q = fp.find_fixed_points(dyn, torch.randn(4, 3, dtype=torch.float64), u, steps=6000, lr=0.1, lr_final=1e-5)
    assert torch.allclose(x, x_star.expand(4, 3), atol=1e-4)
    eig = fp.jacobian_eigs(dyn, x, u)
    assert np.allclose(np.sort(eig[0].real.numpy()), np.sort(torch.linalg.eigvals(dyn.M).real.numpy()))


def test_reward_rank_and_classification():
    """Open 2x2 maze, reward only on location 3: the path to 3 that stays there ranks top; a path that wanders
    away ranks low; a jump is invalid. Classification: keeping a low-ranked own plan is 'own'."""
    A = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 1]], dtype=torch.float64)  # 2x2 grid + stay
    T = 3
    assert len(fp.enumerate_paths(A, 0, T)) == 27                       # 3 options per step from every location
    rews = torch.full((3, T + 1, 4), -1.0)
    rews[:, :, 3] = 1.0
    start = torch.tensor([0, 0, 0])
    plans = torch.tensor([[1, 3, 3], [1, 0, 0], [3, 3, 3]])             # good, wandering, invalid jump
    rank = fp.reward_rank(plans, start, rews, A)
    assert rank[0] > 0.95 and rank[1] < 0.5 and torch.isnan(rank[2])
    label, _ = fp.classify_endpoints(plans[:2], torch.tensor([True, True]), torch.tensor([[1, 3, 3], [1, 0, 0]]),
                                     start[:2], rews[:2], A, top=0.95)
    assert list(label) == ["favoured", "own"]


def test_count_curve_simple():
    start = np.array([0, 0, 0, 1, 1, 1])
    plans = np.array([[1], [2], [2], [3], [3], [3]])
    ok = np.ones(6, bool)
    found, opt = fp.count_curve(start, plans, ok, plans, ns=[6], n_draws=1)
    assert found[0] == pytest.approx((2 + 1) / 2) and opt[0] == pytest.approx(1.5)


# ---------------------------------------------------------------- RNN adapter

def _small_rnn(seed=0, **kw):
    from plandyn import envs
    torch.manual_seed(seed)
    env = envs.MazeEnv(batch_size=6, planning_steps=[2], inp_noise=0.0, inp_noise_planning=0.0)
    rnn = agents.VanillaRNN(env, Nrec=30, tau=5.0, rec_noise=0.0, iters_per_action=1, **kw)
    with torch.no_grad():
        for p in rnn.parameters():
            p.add_(0.3 * torch.randn_like(p))                           # break symmetric init
    return rnn, env


def test_rnn_F_matches_vanillarnn_step():
    """One noiseless iteration of RNNDynamics.F equals VanillaRNN.step with one iteration and no noise."""
    rnn, env = _small_rnn()
    dyn = fp.RNNDynamics(rnn)
    rnn.reset()
    obs = env.observation()
    x0 = torch.randn(env.batch, rnn.Nrec)
    rnn.z, rnn.r = x0[..., None].clone(), torch.relu(x0[..., None])
    with torch.no_grad():
        rnn.step(obs)
    ours = dyn.F(x0.double(), dyn.prepare(obs))
    assert torch.allclose(ours, rnn.z[..., 0].double(), atol=1e-5)
    pi_ref = rnn.pi.double()
    assert torch.allclose(dyn.policy(ours), pi_ref, atol=1e-5)


def test_rnn_closed_form_jacobian_matches_autograd():
    rnn, env = _small_rnn(seed=1)
    dyn = fp.RNNDynamics(rnn)
    x = torch.randn(5, rnn.Nrec, dtype=torch.float64)
    u = dyn.prepare(env.observation()[:5])
    J_closed = dyn.jacobian(x, u)
    J_auto = torch.func.vmap(torch.func.jacrev(lambda xi, ui: dyn.F(xi[None], ui[None])[0]))(x, u)
    assert torch.allclose(J_closed, J_auto, atol=1e-10)


def test_rnn_from_checkpoint(tmp_path):
    """A freshly trained tiny network loads with its training maze and condition, and runs trials."""
    from plandyn import train
    rnn = train.main(["--condition", "continual", "--seed", "5", "--Nrec", "20", "--batch_size", "8",
                      "--num_epochs", "2", "--eval_freq", "1", "--num_eval", "1", "--snapshot_freq", "0",
                      "--outdir", str(tmp_path)])
    dyn, env = fp.RNNDynamics.from_checkpoint(tmp_path / "continual" / "seed5" / "final.pt", n_trials=12, seed=0)
    assert dyn.condition == "continual" and dyn.name == "continual_seed5"
    assert torch.equal(env.walls[0], rnn.env.walls[0]) and env.batch == 12
    out = dyn.run_trials(env, "planning_only", record_every_tau=2)
    assert out["x_end"].shape == (12, 20) and out["traj_planning"].shape[1:] == (12, 20)
    assert 0.0 <= out["accuracy"] <= 1.0


def test_stepmap_is_K_iterations_and_jacobian_matches_autograd():
    rnn, env = _small_rnn(seed=2)
    dyn = fp.RNNDynamics(rnn)
    G = fp.StepMap(dyn, K=3)
    x = torch.randn(4, rnn.Nrec, dtype=torch.float64)
    u = dyn.prepare(env.observation()[:4])
    assert torch.allclose(G.F(x, u), dyn.F(dyn.F(dyn.F(x, u), u), u))
    J_auto = torch.func.vmap(torch.func.jacrev(lambda xi, ui: G.F(xi[None], ui[None])[0]))(x, u)
    assert torch.allclose(G.jacobian(x, u), J_auto, atol=1e-10)
    # rollout returns the states at the requested times (tau = 5 iterations)
    R = fp.rollout(dyn, x, u, [0, 0.2, 1.0])
    assert torch.equal(R[0], x) and torch.allclose(R[1], dyn.F(x, u))


def test_start_baseline_predicts_most_common_location():
    start = np.array([0, 0, 0, 1, 1])
    plans = np.array([[1, 2], [1, 3], [4, 3], [5, 6], [5, 6]])
    out = fp.start_baseline(start, plans, np.array([0, 1, 1]))
    assert out.tolist() == [[1, 3], [5, 6], [5, 6]]
