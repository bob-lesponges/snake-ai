import warnings
from collections import deque

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from env import STATE_NAMES, STRAIGHT, TURN_LEFT, TURN_RIGHT, SnakeEnv
from game import Direction


@pytest.fixture
def env():
    env = SnakeEnv()
    env.reset(seed=0)
    env.game.food = (0, 0)  # en haut à gauche, loin du trajet des tests
    return env


def seen(state):
    return {name for name, value in zip(STATE_NAMES, state) if value}


def test_gymnasium_check():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # un simple avertissement fait échouer
        check_env(SnakeEnv(), skip_render_check=True)  # l'affichage est dans play.py


@pytest.mark.parametrize("start", list(Direction))
def test_actions_are_relative_to_the_snake(env, start):
    left = {
        Direction.UP: Direction.LEFT,
        Direction.LEFT: Direction.DOWN,
        Direction.DOWN: Direction.RIGHT,
        Direction.RIGHT: Direction.UP,
    }[start]
    for action, expected in (
        (STRAIGHT, start),
        (TURN_LEFT, left),
        (TURN_RIGHT, left.opposite),
    ):
        env.game.snake = deque([(5, 5)])
        env.game.direction = start
        env.step(action)
        assert env.game.direction is expected


def test_state_at_start(env):
    state, *_ = env.step(STRAIGHT)
    assert state.shape == (11,)
    assert seen(state) == {
        "va vers la droite",
        "pomme plus haut",
        "pomme plus à gauche",
    }


def test_state_sees_dangers_in_a_corner(env):
    env.game.snake = deque([(8, 0), (7, 0), (6, 0)])
    env.game.food = (9, 5)
    state, *_ = env.step(STRAIGHT)  # tête en (9, 0), coin en haut à droite
    assert seen(state) == {
        "danger devant",
        "danger à gauche",
        "va vers la droite",
        "pomme plus bas",
    }


def test_state_sees_its_own_body(env):
    env.game.snake = deque([(5, 5), (4, 5), (4, 6), (5, 6), (6, 6), (7, 6)])
    assert "danger à droite" in seen(env._state())


def test_rewards(env):
    env.game.food = (6, 5)
    _, reward, terminated, _, info = env.step(STRAIGHT)
    assert (reward, terminated, info["score"]) == (10, False, 1)

    env.game.food = (0, 0)
    rewards = [env.step(STRAIGHT)[1] for _ in range(4)]
    assert rewards == [0, 0, 0, -10]
    assert env.game.game_over


def test_going_in_circles_is_truncated(env):
    for _ in range(299):  # serpent de 3 cases : limite à 300 pas
        _, _, terminated, truncated, _ = env.step(TURN_LEFT)
        assert not terminated and not truncated
    _, reward, terminated, truncated, _ = env.step(TURN_LEFT)
    assert truncated and not terminated
    assert reward == 0


def test_eating_resets_the_limit(env):
    env.steps_without_food = 299
    env.game.food = (6, 5)
    *_, truncated, _ = env.step(STRAIGHT)
    assert not truncated
    assert env.steps_without_food == 0


def test_filling_the_grid_is_a_rewarded_end():
    env = SnakeEnv(size=5)
    path = [(x if y % 2 == 0 else 4 - x, y) for y in range(5) for x in range(5)]
    env.game.snake = deque(reversed(path[:-1]))
    env.game.direction = Direction.RIGHT
    env.game.food = path[-1]
    state, reward, terminated, truncated, _ = env.step(STRAIGHT)
    assert (reward, terminated, truncated) == (10, True, False)
    assert not np.any(state[7:])


def test_seed_replays_the_same_apples():
    env = SnakeEnv()
    env.reset(seed=3)
    first = [env.game._place_food() for _ in range(5)]
    env.reset(seed=3)
    assert [env.game._place_food() for _ in range(5)] == first
