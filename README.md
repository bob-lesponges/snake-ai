# snake-ai

Un Snake jouable au clavier, puis une IA qui apprend à y jouer.

## Installation (Mac)

Installer uv, une seule fois, puis **ouvrir un nouveau Terminal** :

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Télécharger le jeu et le lancer :

```bash
git clone https://github.com/bob-lesponges/snake-ai.git
cd snake-ai
uv run play.py
```

Au premier lancement, uv installe Python 3.13 s'il manque et crée `.venv` dans ce dossier.

## Jouer

| Touche | Effet |
|---|---|
| Flèches ou ZQSD | Diriger le serpent |
| Espace | Pause |
| Entrée | Rejouer après une partie |
| Échap | Quitter |

Pour aller plus vite (6 cases par seconde par défaut) : `uv run play.py --vitesse 10`

## Agent aléatoire

Il joue au hasard et donne le score à battre : environ 0,17 pomme par partie.

```bash
uv run random_agent.py          # score moyen sur 1000 parties
uv run random_agent.py --voir   # une partie, détaillée pas à pas dans le Terminal
```

## IA qui apprend (DQN)

```bash
uv run train.py              # entraîne l'IA, environ une minute, et garde le meilleur réseau
uv run dqn_agent.py          # score moyen sur 100 parties
uv run dqn_agent.py --voir   # regarder l'IA jouer, avec ses notes pour chaque action
```

Elle atteint environ 20 pommes par partie. Le réseau est enregistré dans `runs/`, qui reste sur ce Mac.
Relancer `train.py` le remplace ; pour garder les deux : `uv run train.py --graine 1 --modele runs/essai1.pt`

Comment ça marche, avec des exemples : [DQN.md](DQN.md)

## Notebooks : apprendre en complétant le code

Un notebook mélange des explications et du code à exécuter. Dans chaque exercice, tu remplaces les `...`, puis une vérification te dit si c'est bon.

```bash
uv run jupyter lab notebooks/1.5_stable_baselines3.ipynb
```

La page s'ouvre dans le navigateur, mais tout tourne sur ce Mac. Pour arrêter : enregistrer avec Cmd + S, puis Ctrl + C deux fois dans le Terminal.

| Notebook | Sujet |
|---|---|
| `1.5_stable_baselines3.ipynb` | Refaire l'IA avec la bibliothèque Stable-Baselines3 et la comparer à `dqn.py`. Demande d'abord `uv run train.py` |

Les solutions, avec leurs résultats, sont dans `notebooks/solutions/`.

## Fichiers

- `game.py` : les règles du jeu, sans affichage
- `play.py` : la fenêtre et le clavier
- `env.py` : le jeu vu par l'IA (état, actions, récompenses), au format Gymnasium
- `random_agent.py` : l'agent qui joue au hasard
- `dqn.py` : le réseau de neurones, le replay buffer et la règle d'apprentissage
- `train.py` : la boucle d'entraînement
- `dqn_agent.py` : l'IA entraînée, à mesurer ou à regarder
- `viewer.py` : la fenêtre pour regarder un agent jouer
- `notebooks/` : les exercices, leurs vérifications (`verif.py`) et les solutions
- `tests/` : à lancer avec `uv run pytest`

## Supprimer le jeu du Mac

1. Vérifier que tout est sur GitHub. `git status` ne doit montrer aucun changement, et ces deux commandes ne doivent rien afficher :

   ```bash
   git log --branches --not --remotes
   git stash list
   ```

2. Supprimer le dossier `snake-ai` : `.venv` part avec.
3. Vider le cache d'uv : `uv cache clean`
4. Quand plus aucun projet n'en a besoin : `uv python uninstall 3.13`
