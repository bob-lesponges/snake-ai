"""Vérifications des exercices. Pas besoin de lire ce fichier pour faire le notebook.

Chaque fonction dit si la réponse est juste, sinon ce qu'il faut regarder.
"""

import contextlib
import io
import statistics
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN

from dqn import DQNAgent, QNetwork
from env import STATE_NAMES
from train import EPSILON_END, EVAL_GAMES, EVAL_SEED, WARMUP


def _result(problems: list[str], success: str) -> bool:
    if problems:
        print("❌ Pas encore :")
        for problem in problems:
            print("  -", problem)
        return False
    print("✅", success)
    return True


def _call(function, *args):
    """Appelle le code de l'exercice. Renvoie (résultat, problème)."""
    try:
        return function(*args), None
    except Exception as error:
        return None, f"ton code s'arrête sur une erreur : {type(error).__name__}: {error}"


def exercice_1(reglages: dict) -> bool:
    ours = DQNAgent()
    expected = {
        "learning_rate": (ours.optimizer.param_groups[0]["lr"], "DQNAgent, dans dqn.py"),
        "gamma": (ours.gamma, "DQNAgent, dans dqn.py"),
        "batch_size": (ours.batch_size, "DQNAgent, dans dqn.py"),
        "buffer_size": (ours.buffer.capacity, "DQNAgent, dans dqn.py"),
        "target_update_interval": (ours.target_every, "DQNAgent, dans dqn.py"),
        "learning_starts": (WARMUP, "le haut de train.py"),
        "exploration_final_eps": (EPSILON_END, "le haut de train.py"),
        "exploration_fraction": (0.2, "decay_steps, dans train.py : c'est une part, entre 0 et 1"),
    }
    problems = []
    for name, (value, where) in expected.items():
        if name not in reglages:
            problems.append(f"{name} a disparu du dictionnaire")
        elif reglages[name] is ...:
            problems.append(f"{name} est encore à remplir")
        elif reglages[name] != value:
            problems.append(f"{name} = {reglages[name]} n'est pas notre valeur. Regarde {where}")
    return _result(problems, "Les 8 réglages sont ceux de ton DQN.")


def exercice_2(modele, reglages: dict) -> bool:
    if not isinstance(modele, DQN):
        return _result(["modele doit être créé avec DQN(...)"], "")
    problems = [
        f"{name} n'a pas été transmis au modèle : as-tu mis les deux étoiles devant reglages ?"
        for name in ("learning_rate", "gamma", "batch_size")
        if getattr(modele, name) != reglages[name]
    ]
    count = sum(p.numel() for p in modele.q_net.parameters())
    ours = sum(p.numel() for p in QNetwork().parameters())
    if count != ours:
        problems.append(f"le réseau a {count} poids au lieu de {ours}")
    if modele.observation_space.shape != (len(STATE_NAMES),):
        problems.append("l'environnement donné au modèle n'est pas SnakeEnv()")
    return _result(problems, f"Modèle créé, avec {count} poids : autant que ton QNetwork.")


def exercice_3(joueur_class, modele: DQN) -> bool:
    player = joueur_class(modele)
    rng = np.random.default_rng(0)
    states = rng.integers(0, 2, size=(200, len(STATE_NAMES))).astype(np.float32)
    # Avec 100 % de hasard, seul deterministic=True donne toujours la meilleure action.
    before, modele.exploration_rate = modele.exploration_rate, 1.0
    try:
        for state in states:
            action, problem = _call(player.best_action, state)
            if problem:
                return _result([problem], "")
            if action is None or action is ...:
                return _result(["best_action ne renvoie rien : il reste des ... à remplir"], "")
            if isinstance(action, tuple):
                return _result(["predict renvoie deux choses : garde seulement l'action"], "")
            if not isinstance(action, int):
                return _result([f"l'action doit être un int, pas {type(action).__name__} : "
                                "utilise int(...)"], "")
            best = int(modele.predict(state, deterministic=True)[0])
            if action != best:
                return _result(["l'action n'est pas toujours la mieux notée. "
                                "As-tu mis deterministic=True ?"], "")
    finally:
        modele.exploration_rate = before
    return _result([], "Le joueur choisit toujours l'action la mieux notée.")


class _FakeModel:
    """Note les sauvegardes sans rien écrire sur le disque."""

    exploration_rate = 0.5

    def __init__(self):
        self.saved = []

    def save(self, path):
        self.saved.append(Path(path))


def exercice_4(examen_class) -> bool:
    """Rejoue cinq examens aux scores choisis, sans vrai entraînement."""
    path = Path("runs/exercice4.zip")
    exams = [3, 8, 5, 8, 9]
    exam = examen_class(path, eval_every=10)
    model = _FakeModel()
    exam.model = model
    calls = []

    def fake_evaluate(player, episodes, seed):
        calls.append((player, episodes, seed))
        average = exams[len(calls) - 1]
        return [average - 1, average - 1, average + 2]  # moyenne et médiane différentes

    names = examen_class._on_step.__globals__
    real = names["evaluate"]
    names["evaluate"] = fake_evaluate
    saves = []
    try:
        for step in range(1, 51):
            exam.num_timesteps = step
            before = len(calls)
            with contextlib.redirect_stdout(io.StringIO()):  # ces pas sont inventés
                answer, problem = _call(exam._on_step)
            if problem:
                return _result([problem], "")
            if answer is not True:
                return _result(["_on_step doit finir par return True, "
                                "sinon l'entraînement s'arrête"], "")
            if step % 10 == 0:
                if len(calls) != before + 1:
                    return _result([f"au pas {step}, il faut appeler evaluate une fois"], "")
                saves.append(len(model.saved))
    finally:
        names["evaluate"] = real

    problems = []
    player, episodes, seed = calls[0]
    if not hasattr(player, "best_action"):
        problems.append("evaluate a besoin d'un JoueurSB3, pas du modèle seul")
    if (episodes, seed) != (EVAL_GAMES, EVAL_SEED):
        problems.append("l'examen doit utiliser EVAL_GAMES et EVAL_SEED, comme train.py")
    if exam.meilleur != max(exams):
        problems.append(f"examens de 3, 8, 5, 8 puis 9 : meilleur vaut {exam.meilleur} au lieu de 9")
    if saves != [1, 2, 2, 2, 3]:
        problems.append("examens de 3, 8, 5, 8 puis 9 : il faut enregistrer après le 1er, "
                        f"le 2e et le 5e. Total d'enregistrements après chacun : {saves} "
                        "au lieu de [1, 2, 2, 2, 3]")
    elif any(saved != path for saved in model.saved):
        problems.append("le modèle doit être enregistré dans self.chemin")
    return _result(problems, "L'examen garde bien le meilleur réseau, pas le dernier.")


def exercice_5(modele: DQN, examen, pas: int) -> bool:
    problems = []
    if modele.num_timesteps < pas:
        problems.append(f"le modèle a joué {modele.num_timesteps} pas au lieu de {pas} : "
                        "relance la cellule d'entraînement")
    if examen.meilleur < 0:
        problems.append("aucun examen n'a eu lieu : as-tu donné callback=examen à learn ?")
    elif not examen.chemin.exists():
        problems.append(f"{examen.chemin} n'existe pas")
    return _result(problems, f"Entraînement fini. Meilleur examen : {examen.meilleur:.2f}")


def exercice_6(moyenne, marge) -> bool:
    scores = [12, 20, 25, 31, 18, 22, 9, 27]
    average, problem = _call(moyenne, scores)
    if problem:
        return _result([f"moyenne : {problem}"], "")
    spread, problem = _call(marge, scores)
    if problem:
        return _result([f"marge : {problem}"], "")
    problems = []
    if average is None or average is ...:
        problems.append("moyenne ne renvoie rien")
    elif abs(average - statistics.mean(scores)) > 1e-6:
        problems.append(f"moyenne de {scores} : {average} au lieu de {statistics.mean(scores)}")
    expected = 1.96 * statistics.stdev(scores) / len(scores) ** 0.5
    if spread is None or spread is ...:
        problems.append("marge ne renvoie rien")
    elif abs(spread - expected) > 0.01:
        problems.append(f"marge de {scores} : {spread:.2f} au lieu de {expected:.2f}")
    return _result(problems, "Moyenne et marge sont justes.")


def exercice_7(modele_defaut) -> bool:
    if not isinstance(modele_defaut, DQN):
        return _result(["modele_defaut doit être créé avec DQN(...)"], "")
    problems = []
    if modele_defaut.gamma != 0.99 or modele_defaut.learning_rate != 1e-4:
        problems.append("ce modèle a encore nos réglages : ne lui donne pas reglages")
    return _result(problems, "Modèle créé avec les réglages d'origine de la bibliothèque.")
