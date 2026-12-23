from collections import deque

import pytest

from game import Direction, SnakeGame

UP, RIGHT, DOWN, LEFT = Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT


@pytest.fixture
def game():
    game = SnakeGame(seed=0)
    game.food = (0, 0)  # loin du trajet des tests
    return game


def test_initial_state(game):
    assert list(game.snake) == [(5, 5), (4, 5), (3, 5)]
    assert game.score == 0
    assert not game.game_over


def test_moves_without_growing(game):
    assert game.step() is False
    assert list(game.snake) == [(6, 5), (5, 5), (4, 5)]
    game.step(UP)
    assert game.head == (6, 4)
    assert len(game.snake) == 3


def test_reversal_is_ignored(game):
    game.step(LEFT)
    assert game.head == (6, 5)
    assert game.direction is RIGHT


def test_eating_grows_and_moves_food(game):
    game.food = (6, 5)
    assert game.step() is True
    assert game.score == 1
    assert len(game.snake) == 4
    assert game.food not in game.snake


@pytest.mark.parametrize("direction, steps", [(UP, 5), (RIGHT, 4), (DOWN, 4)])
def test_walls_kill(game, direction, steps):
    for _ in range(steps):
        game.step(direction)
    assert not game.game_over
    game.step(direction)
    assert game.game_over
    assert not game.won


def test_body_kills(game):
    game.snake = deque([(5, 5), (4, 5), (3, 5), (2, 5), (1, 5)])
    game.step(UP)
    game.step(LEFT)
    game.step(DOWN)
    assert game.game_over


def test_following_the_tail_is_allowed(game):
    game.snake = deque([(5, 5), (5, 6), (4, 6), (4, 5)])
    game.direction = UP
    game.step(LEFT)
    assert not game.game_over
    assert game.head == (4, 5)


def test_filling_the_grid_wins():
    game = SnakeGame(size=5)
    path = [
        (x if y % 2 == 0 else 4 - x, y) for y in range(5) for x in range(5)
    ]
    game.snake = deque(reversed(path[:-1]))
    game.direction = RIGHT
    game.food = path[-1]
    assert game.step() is True
    assert game.won and game.game_over
    assert game.food is None


def test_step_after_game_over_raises(game):
    game.game_over = True
    with pytest.raises(RuntimeError):
        game.step()


def test_same_seed_gives_same_food():
    assert [SnakeGame(seed=7).food for _ in range(3)] == [SnakeGame(seed=7).food] * 3
