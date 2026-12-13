"""Environment tests (ported from pysta tests/test_envs.py)."""
import itertools

import numpy as np
import torch

from plandyn import envs


def _one_step(env):
    env.observation()
    optimal_actions = env.optimal_actions()
    actions = torch.multinomial(optimal_actions, 1)[:, 0]
    env.step(actions)


def test_maze_env_runs():
    """Environments can be instantiated, give optimal actions, and step (many configurations)."""
    for (relative_rew, output_format, planning_steps, working_memory, dynamic_rew, changing_trial_rew, rew_landscape) in itertools.product(
            [True, False], ["egocentric", "allocentric"], [0, 3, [3, 4, 5]], [True, False], [True, False], [True, False], [True, False]):
        env = envs.MazeEnv(relative_rew=relative_rew, output_format=output_format, planning_steps=planning_steps,
                           working_memory=working_memory, dynamic_rew=dynamic_rew, changing_trial_rew=changing_trial_rew,
                           rew_landscape=rew_landscape)
        _one_step(env)

    for side_length, max_steps, batch_size, sample_wall_num, inp_noise, inp_noise_planning in itertools.product(
            [4, 5], [6, 7], [1, 5], [None, 8], [0.0, 1e-1], [None, 1e-1]):
        env = envs.MazeEnv(side_length=side_length, max_steps=max_steps, inp_noise=inp_noise, inp_noise_planning=inp_noise_planning,
                           batch_size=batch_size, sample_wall_num=sample_wall_num)
        _one_step(env)


def test_cumulative_value():
    """Following optimal actions collects exactly the computed value."""
    env = envs.MazeEnv(rew_landscape=True, batch_size=11)
    loc0s = env.loc
    while not torch.all(env.finished):
        acts = torch.multinomial(env.optimal_actions(), 1)[:, 0]
        env.step(acts)
    assert torch.all(torch.isclose(env.sample_rews.sum(-1), env.vs[env.batch_inds, 0, loc0s]))


def test_reward_input_by_condition():
    """Working-memory: reward channels carry the landscape during planning and are zero (+noise) during execution.
    Continual: reward channels are present during execution, shifted to be relative to the current step."""
    for working_memory in [True, False]:
        env = envs.MazeEnv(working_memory=working_memory, planning_steps=[2], batch_size=4, inp_noise=0.0, inp_noise_planning=0.0)
        rew_inds = env.obs_inds()["goal"]
        assert env.step_num < 0
        assert env.observation()[:, rew_inds].abs().sum() > 0  # planning: reward visible in both conditions
        while env.step_num < 1:
            env.step(torch.multinomial(env.optimal_actions(), 1)[:, 0])
        obs = env.observation()[:, rew_inds].reshape(4, env.max_steps + 1, env.num_locs)
        if working_memory:
            assert obs.abs().sum() == 0
        else:
            assert torch.allclose(obs[:, :env.max_steps, :], env.rews[:, 1:, :])  # relative in time


def test_input_noise_is_small_uniform_mixture():
    env = envs.MazeEnv(working_memory=True, planning_steps=[2], batch_size=50, inp_noise=1e-3, inp_noise_planning=1e-3)
    clean = envs.MazeEnv.observation.__get__(env)
    torch.manual_seed(0)
    noisy = env.observation()
    env.inp_noise_planning = 0.0
    exact = clean()
    diff = (noisy - (1 - 1e-3) * exact)
    assert diff.min() >= 0 and diff.max() <= 1e-3 + 1e-7
