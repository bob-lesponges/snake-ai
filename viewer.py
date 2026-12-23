"""Regarder un agent jouer : la fenêtre du jeu, et le détail de chaque pas au Terminal."""

from collections.abc import Callable

import numpy as np
import pygame

from env import ACTION_NAMES, STATE_NAMES, SnakeEnv
from play import App


def watch(
    env: SnakeEnv,
    choose: Callable[[np.ndarray], int],
    speed: float,
    seed: int | None = None,
    q_values: Callable[[np.ndarray], list[float]] | None = None,
) -> None:
    """Joue des parties avec les actions de choose. Entrée relance, Échap quitte.

    q_values, si l'agent en a, donne les notes des 3 actions à afficher.
    """
    state, _ = env.reset(seed=seed)

    pygame.init()
    try:
        app = App(speed)
        app.game = env.game
        app.started = True
        clock = pygame.time.Clock()
        elapsed, step, total, done = 0.0, 0, 0.0, False
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return
                    if event.key == pygame.K_RETURN and done:
                        state, _ = env.reset()
                        elapsed, step, total, done = 0.0, 0, 0.0, False
            elapsed += clock.tick(60)
            if not done and elapsed >= app.step_ms:
                elapsed = 0.0
                step += 1
                seen = [name for name, value in zip(STATE_NAMES, state) if value]
                action = choose(state)
                print(f"Pas {step}")
                print(f"  état       : {', '.join(seen)}")
                if q_values is not None:
                    notes = zip(ACTION_NAMES, q_values(state))
                    print("  valeurs Q  : "
                          + ", ".join(f"{name} {q:+.1f}" for name, q in notes))
                state, reward, terminated, truncated, info = env.step(action)
                total += reward
                app.best = max(app.best, info["score"])
                done = terminated or truncated
                print(f"  action     : {ACTION_NAMES[action]}")
                print(f"  récompense : {reward:+.0f}")
                if done:
                    if truncated:
                        print("Arrêtée : trop de pas sans manger")
                    print(f"Partie finie : score {info['score']}, "
                          f"total des récompenses {total:+.0f}")
            app.draw()
    finally:
        pygame.quit()
