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

## Fichiers

- `game.py` : les règles du jeu, sans affichage
- `play.py` : la fenêtre et le clavier
- `env.py` : le jeu vu par l'IA (état, actions, récompenses), au format Gymnasium
- `random_agent.py` : l'agent qui joue au hasard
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
