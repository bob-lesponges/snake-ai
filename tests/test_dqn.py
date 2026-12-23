import csv

import numpy as np
import pytest
import torch

from dqn import DQNAgent, QNetwork, ReplayBuffer, load_model, save_model
from train import epsilon_at, train

STATE = np.zeros(11, dtype=np.float32)


def constant_network(network, values):
    """Force le réseau à répondre toujours les mêmes valeurs Q."""
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
        network.layers[-1].bias.copy_(torch.tensor(values))


def test_network_gives_one_value_per_action():
    assert QNetwork()(torch.zeros(5, 11)).shape == (5, 3)


def test_best_action_has_the_highest_value():
    network = QNetwork()
    constant_network(network, [1.0, 5.0, 2.0])
    assert network.best_action(STATE) == 1


def test_buffer_replaces_the_oldest_steps():
    buffer = ReplayBuffer(capacity=3, seed=0)
    for reward in range(5):
        buffer.add(STATE, 0, reward, STATE, False)
    assert len(buffer) == 3
    _, _, rewards, _, _ = buffer.sample(200)
    assert set(rewards.tolist()) == {2, 3, 4}


def test_sample_keeps_each_step_together():
    buffer = ReplayBuffer(capacity=10, seed=0)
    for i in range(10):
        buffer.add(STATE + i, i % 3, i, STATE + i + 1, i % 2)
    states, actions, rewards, next_states, terminated = buffer.sample(50)
    assert torch.equal(states[:, 0], rewards)
    assert torch.equal(next_states[:, 0], rewards + 1)
    assert torch.equal(actions, rewards.long() % 3)
    assert torch.equal(terminated, rewards % 2)


def test_targets_use_the_target_network_and_stop_at_death():
    agent = DQNAgent(gamma=0.9, seed=0)
    constant_network(agent.network, [100.0, 100.0, 100.0])
    constant_network(agent.target, [1.0, 4.0, 2.0])
    wanted = agent.targets(
        torch.tensor([10.0, -10.0]), torch.zeros(2, 11), torch.tensor([0.0, 1.0])
    )
    assert wanted.tolist() == pytest.approx([10 + 0.9 * 4, -10])


def test_target_network_is_copied_only_from_time_to_time():
    agent = DQNAgent(target_every=3, seed=0)
    agent.buffer.add(STATE, 0, 10, STATE, True)

    def same():
        pairs = zip(agent.network.parameters(), agent.target.parameters())
        return all(torch.equal(a, b) for a, b in pairs)

    copied = []
    for _ in range(3):
        agent.learn()
        copied.append(same())
    assert copied == [False, False, True]


def test_learning_reaches_the_reward():
    agent = DQNAgent(seed=0)
    agent.buffer.add(STATE, 2, -10, STATE, True)
    for _ in range(1_000):
        agent.learn()
    assert agent.network.q_values(STATE)[2] == pytest.approx(-10, abs=0.1)


def test_epsilon_is_the_share_of_random_actions():
    agent = DQNAgent(seed=0)
    constant_network(agent.network, [0.0, 1.0, 0.0])
    assert {agent.act(STATE, epsilon=0.0) for _ in range(50)} == {1}
    assert {agent.act(STATE, epsilon=1.0) for _ in range(50)} == {0, 1, 2}


def test_epsilon_goes_down_then_stays():
    assert epsilon_at(0, 100) == 1
    assert epsilon_at(50, 100) == pytest.approx(0.51)
    assert epsilon_at(100, 100) == epsilon_at(500, 100) == pytest.approx(0.02)


def test_saved_model_plays_the_same(tmp_path):
    network = QNetwork()
    save_model(network, tmp_path / "essai" / "dqn.pt")
    loaded = load_model(tmp_path / "essai" / "dqn.pt")
    assert loaded.q_values(STATE) == network.q_values(STATE)


def test_short_training_beats_the_random_agent(tmp_path):
    path = tmp_path / "dqn.pt"
    best = train(steps=5_000, seed=0, path=path, eval_every=5_000)
    assert best > 5  # l'agent aléatoire fait 0,17
    assert path.exists()
    with path.with_suffix(".csv").open() as file:
        assert [row["pas"] for row in csv.DictReader(file)] == ["5000"]
