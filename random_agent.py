"""Faire jouer un agent au hasard, pour avoir un score à battre.

uv run random_agent.py          mesure le score moyen
uv run random_agent.py --voir   montre une partie, pas à pas
"""

import argparse
import statistics

from env import SnakeEnv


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
        from viewer import watch

        env = SnakeEnv()
        env.action_space.seed(args.graine)
        watch(env, lambda state: env.action_space.sample(), args.vitesse, args.graine)
    else:
        measure(args.parties, 0 if args.graine is None else args.graine)


if __name__ == "__main__":
    main()
