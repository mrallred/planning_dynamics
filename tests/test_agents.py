"""Agent tests (ported from pysta tests/test_agents.py; SR/TD tests dropped with those agents)."""
import itertools

import pytest
import torch

from plandyn import agents, envs, utils


def test_rnn_agent_runs():
    env = envs.MazeEnv(batch_size=5)
    for force_optimal, nonlin_output, iters_per_action, tau in itertools.product([True, False], [True, False], [1, 5, [4, 5, 6]], [1, 5]):
        agent = agents.VanillaRNN(env, Nrec=20, force_optimal=force_optimal, nonlin_output=nonlin_output,
                                  iters_per_action=iters_per_action, tau=tau)
        loss = agent.forward()
        assert torch.isfinite(loss)


def test_trial_plot(tmp_path):
    for iout, output_format in enumerate(["egocentric", "allocentric"]):
        for ienv, env in enumerate([envs.MazeEnv(output_format=output_format),
                                    envs.MazeEnv(rew_landscape=False, output_format=output_format),
                                    envs.MazeEnv(rew_landscape=False, dynamic_rew=False, output_format=output_format)]):
            rnn = agents.VanillaRNN(env, Nrec=20, force_optimal=True)
            rnn.plot_trial(run_trial=True, filename=tmp_path / f"trial{ienv}{iout}.png")
            rnn.plot_trial(run_trial=False, values=False, filename=tmp_path / f"trial{ienv}{iout}_r.png")
    assert len(list(tmp_path.glob("*.png"))) == 12


@pytest.mark.slow
def test_sta(tmp_path):
    """The handcrafted spacetime attractor plans near-optimally (continual reward input)."""
    torch.manual_seed(0)
    for output_format in ["allocentric", "egocentric"]:
        for ienv, env in enumerate([
                envs.MazeEnv(rew_landscape=False, output_format=output_format, batch_size=101, dynamic_rew=False),
                envs.MazeEnv(rew_landscape=False, output_format=output_format, batch_size=101, dynamic_rew=True),
                envs.MazeEnv(rew_landscape=True, output_format=output_format, batch_size=101, dynamic_rew=True)]):
            sta = agents.SpaceTimeAttractor(env, greedy=True)
            frac_opt = utils.optimal_initial_action_freq(sta, reset_after=False)
            sta.plot_representation(filename=tmp_path / f"sta{ienv}_{output_format}.png", trial_num=0)
            assert frac_opt > (0.85 if ienv == 2 else 0.95), (output_format, ienv, frac_opt)


def test_dp_agent_is_optimal():
    env = envs.MazeEnv(batch_size=50)
    dp = agents.DPAgent(env, greedy=True)
    assert utils.optimal_initial_action_freq(dp) > 0.99
