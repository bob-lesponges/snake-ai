import os

os.environ["SDL_VIDEODRIVER"] = "dummy"  # pas de fenêtre pendant les tests

import pygame
import pytest

from game import Direction
from play import App


@pytest.fixture
def app():
    pygame.init()
    app = App(speed=10)  # un pas toutes les 100 ms
    app.game.food = (0, 0)
    yield app
    pygame.quit()


def test_waits_for_first_key(app):
    app.update(1000)
    assert app.game.head == (5, 5)
    app.handle_key(pygame.K_RIGHT)
    app.update(100)
    assert app.game.head == (6, 5)


def test_two_quick_turns_are_both_played(app):
    app.handle_key(pygame.K_UP)
    app.handle_key(pygame.K_LEFT)
    app.update(200)
    assert app.game.head == (4, 4)
    assert app.game.direction is Direction.LEFT


def test_pause_stops_the_snake(app):
    app.handle_key(pygame.K_UP)
    app.handle_key(pygame.K_SPACE)
    app.update(1000)
    assert app.game.head == (5, 5)
    app.handle_key(pygame.K_SPACE)
    app.update(100)
    assert app.game.head == (5, 4)


def test_replay_keeps_best_score(app):
    app.game.food = (5, 4)
    app.handle_key(pygame.K_UP)
    app.update(100)
    app.game.food = (0, 0)
    app.update(1000)
    assert app.game.game_over
    app.draw()
    app.handle_key(pygame.K_RETURN)
    assert not app.game.game_over
    assert app.game.score == 0
    assert app.best == 1


def test_escape_quits(app):
    assert app.handle_key(pygame.K_ESCAPE) is False
