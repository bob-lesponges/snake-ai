"""Faire jouer l'IA entraînée par train.py, sans exploration.

uv run dqn_agent.py          mesure le score moyen sur 100 parties
uv run dqn_agent.py --voir   montre une partie, avec les valeurs Q de chaque pas
"""

import argparse
import statistics
from pathlib import Path

from dqn import MODEL_PATH, QNetwork, evaluate, load_model
from env import SnakeEnv

GOAL = 15


def measure(network: QNetwork, episodes: int, seed: int) -> None:
    scores = evaluate(network, episodes, seed)
    average = statistics.mean(scores)
    print(f"Parties jouées : {episodes}")
    print(f"Score moyen    : {average:.2f}")
    print(f"Score médian   : {statistics.median(scores):.0f}")
    print(f"Meilleur score : {max(scores)}")
    print(f"Pire score     : {min(scores)}")
    print(f"Objectif ({GOAL})  : {'atteint' if average >= GOAL else 'pas encore atteint'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Faire jouer l'IA entraînée")
    parser.add_argument("--parties", type=int, default=100)
    parser.add_argument("--graine", type=int, help="pour refaire le même tirage")
    parser.add_argument("--voir", action="store_true", help="montrer une partie")
    parser.add_argument("--vitesse", type=float, default=6, help="pas par seconde")
    parser.add_argument("--modele", type=Path, default=MODEL_PATH, help="réseau à charger")
    args = parser.parse_args()
    if args.parties < 1:
        parser.error("--parties doit être au moins 1")
    if args.vitesse <= 0:
        parser.error("--vitesse doit être supérieure à 0")
    if not args.modele.exists():
        parser.error(f"{args.modele} n'existe pas : lancer d'abord uv run train.py")

    network = load_model(args.modele)
    if args.voir:
        from viewer import watch

        watch(SnakeEnv(), network.best_action, args.vitesse, args.graine, network.q_values)
    else:
        # Graine différente de celle des examens de train.py : le réseau a été choisi
        # sur ces parties-là, il faut donc le juger sur des parties nouvelles.
        measure(network, args.parties, 0 if args.graine is None else args.graine)


if __name__ == "__main__":
    main()
