import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "notebooks"))

import verif  # noqa: E402

# Seule la solution est testée : le notebook à remplir change quand on fait les exercices.
SOLUTION = ROOT / "notebooks" / "solutions" / "1.5_stable_baselines3.ipynb"


@pytest.fixture
def solved():
    """Exécute la solution jusqu'à l'entraînement, trop long pour un test."""
    names = {"__name__": "notebook"}
    notebook = json.loads(SOLUTION.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        text = "".join(cell["source"])
        if text.startswith("## Exercice 5"):
            return names
        if cell["cell_type"] == "code":
            exec(text, names)


def test_checks_accept_the_solution(solved):
    assert verif.exercice_1(solved["reglages"])
    assert verif.exercice_2(solved["modele"], solved["reglages"])
    assert verif.exercice_3(solved["JoueurSB3"], solved["modele"])
    assert verif.exercice_4(solved["Examen"])


def test_checks_refuse_wrong_answers(solved):
    Joueur = solved["JoueurSB3"]

    class AuHasard(Joueur):
        def best_action(self, etat):
            return int(self.modele.predict(etat)[0])

    # Défini avec exec, comme dans le notebook, pour trouver son evaluate.
    exec(
        "class GardeTout(Examen):\n"
        "    def _on_step(self):\n"
        "        self.meilleur = -1.0\n"
        "        return super()._on_step()\n",
        solved,
    )

    assert not verif.exercice_1({**solved["reglages"], "gamma": 0.99})
    assert not verif.exercice_1({**solved["reglages"], "gamma": ...})
    assert not verif.exercice_3(AuHasard, solved["modele"])
    assert not verif.exercice_4(solved["GardeTout"])
    assert not verif.exercice_6(sum, len)
    assert not verif.exercice_7(solved["modele"])


def test_checks_explain_unfilled_exercises(solved, capsys):
    class Vide(solved["JoueurSB3"]):
        def best_action(self, etat):
            action, _ = ...
            return ...

    assert not verif.exercice_1(dict.fromkeys(solved["reglages"], ...))
    assert not verif.exercice_3(Vide, solved["modele"])
    assert not verif.exercice_6(lambda scores: ..., lambda scores: ...)
    output = capsys.readouterr().out
    assert "encore à remplir" in output
    assert "TypeError" in output
