"""Faire jouer un agent au hasard, pour avoir un score à battre.

uv run random_agent.py          mesure le score moyen
uv run random_agent.py --voir   montre une partie, pas à pas
"""

import argparse
import statistics

from env import ACTION_NAMES, STATE_NAMES, SnakeEnv


def play_episode(env: SnakeEnv, seed: int | None = None) -> tuple[int, int, bool]:
    """Joue une partie au hasard. Renvoie (score, nombre de pas, arrêtée par la limite)."""
    _, info = env.reset(seed=seed)
    steps = 0
    while True:
        action = env.action_space.sample()
        _, _, terminated, truncated, info = env.step(action)
        steps += 1
        if terminated or truncated:
            return info["score"], steps, truncated


def measure(episodes: int, seed: int) -> None:
    env = SnakeEnv()
    env.action_space.seed(seed)
    # La graine n'est donnée qu'une fois : les parties suivantes restent différentes.
    results = [play_episode(env, seed if i == 0 else None) for i in range(episodes)]
    scores = [score for score, _, _ in results]

    print(f"Parties jouées         : {episodes}")
    print(f"Score moyen            : {statistics.mean(scores):.2f}")
    print(f"Meilleur score         : {max(scores)}")
    print(f"Parties sans pomme     : {scores.count(0) / episodes:.0%}")
    print(f"Durée moyenne          : {statistics.mean(r[1] for r in results):.1f} pas")
    print(f"Arrêtées par la limite : {sum(r[2] for r in results)}")


def watch(speed: float, seed: int | None) -> None:
    """Montre une partie dans la fenêtre du jeu et la détaille dans le Terminal."""
    import pygame

    from play import App

    env = SnakeEnv()
    state, _ = env.reset(seed=seed)
    env.action_space.seed(seed)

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
                action = env.action_space.sample()
                state, reward, terminated, truncated, info = env.step(action)
                total += reward
                app.best = max(app.best, info["score"])
                done = terminated or truncated
                print(f"Pas {step}")
                print(f"  état       : {', '.join(seen)}")
                print(f"  action     : {ACTION_NAMES[action]}")
                print(f"  récompense : {reward:+.0f}")
                if done:
                    print(f"Partie finie : score {info['score']}, "
                          f"total des récompenses {total:+.0f}")
            app.draw()
    finally:
        pygame.quit()


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent aléatoire pour Snake")
    parser.add_argument("--parties", type=int, default=1000)
    parser.add_argument("--graine", type=int, help="pour refaire le même tirage")
    parser.add_argument("--voir", action="store_true", help="montrer une partie")
    parser.add_argument("--vitesse", type=float, default=2, help="pas par seconde")
    args = parser.parse_args()
    if args.parties < 1:
        parser.error("--parties doit être au moins 1")
    if args.vitesse <= 0:
        parser.error("--vitesse doit être supérieure à 0")

    if args.voir:
        watch(args.vitesse, args.graine)
    else:
        measure(args.parties, 0 if args.graine is None else args.graine)


if __name__ == "__main__":
    main()
