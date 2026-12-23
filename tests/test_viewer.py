import os

os.environ["SDL_VIDEODRIVER"] = "dummy"  # pas de fenêtre pendant les tests

import pygame

import viewer
from env import STRAIGHT, SnakeEnv


def test_watch_shows_values_and_quits(monkeypatch, capsys):
    escape = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)
    # Tout droit depuis le centre : le mur est touché au 5e pas.
    frames = iter([[]] * 60 + [[escape]])
    monkeypatch.setattr(viewer.pygame.event, "get", lambda: next(frames))
    viewer.watch(SnakeEnv(), lambda state: STRAIGHT, speed=1000, seed=0,
                 q_values=lambda state: [3.0, -1.5, 0.0])
    output = capsys.readouterr().out
    assert "tout droit +3.0, gauche -1.5, droite +0.0" in output
    assert "Partie finie" in output
