"""Entraîner l'IA : uv run train.py

Ctrl+C arrête avant la fin sans perdre le meilleur réseau trouvé.
"""

import argparse
import csv
import statistics
import time
from collections import deque
from pathlib import Path

from dqn import MODEL_PATH, DQNAgent, evaluate, save_model
from env import SnakeEnv

WARMUP = 1_000  # pas joués avant de commencer à apprendre, pour remplir le buffer
EPSILON_START = 1.0
EPSILON_END = 0.02
EVAL_GAMES = 100
EVAL_SEED = 10_000  # les mêmes tirages à chaque examen, pour comparer à égalité


def epsilon_at(step: int, decay_steps: int) -> float:
    """Part de hasard : descend en ligne droite, puis reste à EPSILON_END."""
    progress = min(step / decay_steps, 1.0)
    return EPSILON_START + progress * (EPSILON_END - EPSILON_START)


def exam_score(agent: DQNAgent) -> float:
    return statistics.mean(evaluate(agent.network, EVAL_GAMES, EVAL_SEED))


def train(steps: int, seed: int, path: Path, eval_every: int = 2_500) -> float:
    """Entraîne un agent et garde le meilleur réseau dans path. Renvoie son score."""
    env = SnakeEnv()
    agent = DQNAgent(seed=seed)
    decay_steps = max(1, steps // 5)
    recent_scores = deque(maxlen=100)
    recent_losses = deque(maxlen=1_000)
    games, best = 0, -1.0
    start = time.perf_counter()

    path.parent.mkdir(parents=True, exist_ok=True)
    print("    pas  parties  hasard  erreur  entraînement  examen")
    with path.with_suffix(".csv").open("w", newline="") as file:
        log = csv.writer(file)
        log.writerow(["pas", "parties", "hasard", "erreur", "entrainement", "examen"])
        state, _ = env.reset(seed=seed)
        try:
            print(f"      0        0    100%       -             -"
                  f"  {exam_score(agent):>6.2f}  (réseau neuf, poids au hasard)", flush=True)
            for step in range(1, steps + 1):
                epsilon = epsilon_at(step, decay_steps)
                action = agent.act(state, epsilon)
                next_state, reward, terminated, truncated, info = env.step(action)
                # On retient terminated, pas truncated : une partie arrêtée par la
                # limite n'est pas une mort, le serpent aurait pu continuer.
                agent.buffer.add(state, action, reward, next_state, terminated)
                state = next_state

                if terminated or truncated:
                    games += 1
                    recent_scores.append(info["score"])
                    state, _ = env.reset()

                if step >= WARMUP:
                    recent_losses.append(agent.learn())

                if step % eval_every == 0 or step == steps:
                    exam = exam_score(agent)
                    training = statistics.mean(recent_scores or [0])
                    loss = statistics.mean(recent_losses or [0])
                    log.writerow([step, games, f"{epsilon:.3f}", f"{loss:.4f}",
                                  f"{training:.2f}", f"{exam:.2f}"])
                    file.flush()
                    mark = ""
                    if exam > best:
                        best = exam
                        save_model(agent.network, path)
                        mark = "  <- meilleur, enregistré"
                    print(f"{step:>7}  {games:>7}  {epsilon:>6.0%}  {loss:>6.3f}"
                          f"  {training:>12.2f}  {exam:>6.2f}{mark}", flush=True)
        except KeyboardInterrupt:
            print("\nEntraînement arrêté.")

    print(f"\nDurée : {time.perf_counter() - start:.0f} s")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîner l'IA à jouer à Snake")
    parser.add_argument("--pas", type=int, default=50_000, help="durée, en pas de jeu")
    parser.add_argument("--graine", type=int, default=0, help="pour refaire le même tirage")
    parser.add_argument("--modele", type=Path, default=MODEL_PATH, help="fichier à créer")
    args = parser.parse_args()
    if args.pas < 1:
        parser.error("--pas doit être au moins 1")

    best = train(args.pas, args.graine, args.modele)
    if best < 0:
        print("Arrêté avant le premier examen : aucun réseau enregistré.")
        return
    print(f"Meilleur examen : {best:.2f} pommes par partie")
    print(f"Réseau enregistré dans {args.modele}")


if __name__ == "__main__":
    main()
