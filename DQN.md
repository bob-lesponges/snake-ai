# Comment l'IA apprend à jouer

DQN veut dire *Deep Q-Network* : un réseau de neurones (*deep network*) qui calcule des valeurs Q.
Les nombres de cette page viennent d'un vrai entraînement (`uv run train.py`). Les tiens seront proches, pas forcément identiques.

## 1. La valeur Q : une note pour chaque action

À chaque pas, l'IA voit 11 valeurs (dangers, direction, position de la pomme) et choisit entre tout droit, gauche et droite.
Pour choisir, elle donne une note à chaque action, sa **valeur Q** : le total des récompenses qu'elle espère recevoir ensuite.
Puis elle joue l'action la mieux notée.

Exemple : le serpent va vers la droite, un mur est juste devant, la pomme est plus haut.

| Action | Valeur Q | Ce que ça veut dire |
|---|---|---|
| tout droit | -9,9 | mort immédiate (-10) |
| gauche | +3,2 | monte vers la pomme : choisie |
| droite | +2,2 | pas de danger, mais s'éloigne |

Personne n'a écrit « évite les murs » dans le code. L'IA l'a déduit des récompenses : +10 pour une pomme, -10 pour une mort, 0 sinon.

### Pourquoi +3,2 et pas +10 ?

Une pomme tout de suite vaut plus qu'une pomme dans longtemps. À chaque pas d'attente, la récompense est multipliée par **gamma** = 0,9 :

- pomme au prochain pas : 10
- un pas plus tard : 10 x 0,9 = 9
- cinq pas plus tard : 10 x 0,9⁵ = 5,9

C'est ce qui pousse le serpent à aller vers la pomme : dans tous les autres cas, il ne reçoit rien.

## 2. Le réseau de neurones : la machine à notes

Le réseau est une fonction : 11 nombres entrent, 3 notes sortent.

```
11 valeurs  ->  128 neurones  ->  3 valeurs Q
```

Un neurone multiplie chaque entrée par un **poids**, additionne le tout, et transmet le résultat s'il est positif, sinon 0 (c'est `ReLU`).
Un neurone peut ainsi finir par réagir à « danger devant ET pomme à gauche ».

Il y a 1 923 poids au total. Au départ ils sont tirés au hasard, donc les notes n'ont aucun sens. **Apprendre, c'est ajuster ces poids.**

Dans le code : `QNetwork`, dans `dqn.py`.

## 3. La correction : apprendre de chaque pas

Après chaque pas joué, on connaît la récompense et l'état suivant. On calcule la note que le réseau *aurait dû* donner :

```
note visée = récompense + 0,9 x meilleure valeur Q de l'état suivant
```

- Le serpent avance, rien ne se passe, et la meilleure note ensuite est 5 : note visée = 0 + 0,9 x 5 = 4,5.
- Le serpent meurt : il n'y a pas de suite, note visée = -10.

L'écart entre la note donnée et la note visée est l'**erreur**. PyTorch calcule dans quel sens bouger chaque poids pour la réduire, et on les bouge un tout petit peu. Puis on recommence, des dizaines de milliers de fois.

C'est aussi comme ça que l'information remonte le temps : la case avant la pomme prend une bonne note, puis la case d'avant, et ainsi de suite.

Dans le code : `DQNAgent.targets` et `DQNAgent.learn`.

## 4. L'exploration : essayer au hasard pour découvrir

Un réseau neuf qui joue toujours sa meilleure note peut répéter la même chose sans jamais trouver de pomme. Il faut donc essayer des actions au hasard.
La part de hasard s'appelle **epsilon** :

- au début, 100 % : l'IA essaie tout ;
- elle descend régulièrement jusqu'à 2 % pendant le premier cinquième de l'entraînement ;
- elle reste ensuite à 2 %, pour continuer à découvrir un peu.

Pendant l'examen et avec `dqn_agent.py`, il n'y a plus aucun hasard.

Dans le code : `epsilon_at`, dans `train.py`, et `DQNAgent.act`.

## 5. Le replay buffer : la mémoire

Deux pas qui se suivent se ressemblent beaucoup. Si le serpent longe le mur du haut pendant 8 pas et qu'on apprend seulement de ces 8 pas, le réseau s'adapte à ce mur et abîme ce qu'il savait du reste.

Le **replay buffer** garde les 50 000 derniers pas : (état, action, récompense, état suivant, mort ou non).
À chaque correction, on en tire 64 au hasard, venus de parties différentes. Autre avantage : un même pas sert plusieurs fois. C'est utile pour les pommes, rares au début.

Dans le code : `ReplayBuffer`.

## 6. Le réseau cible : une règle qui ne bouge pas

La note visée est calculée... par le réseau qu'on est en train de corriger. À chaque correction, l'objectif se déplacerait aussi, comme une pomme qui change de case à chaque pas.

On garde donc une copie figée, le **réseau cible**. C'est elle qui donne « la meilleure valeur Q de l'état suivant ». Elle est remise à jour toutes les 1 000 corrections seulement, et l'objectif reste fixe entre deux copies.

Dans le code : `self.target`.

## Lire la progression

```
    pas  parties  hasard  erreur  entraînement  examen
      0        0    100%       -             -    0.06  (réseau neuf, poids au hasard)
   2500      127     76%   0.123          0.29    4.02  <- meilleur, enregistré
   5000      218     51%   0.206          0.92   19.91  <- meilleur, enregistré
  20000      425      2%   0.843         14.57   19.40
  22500      445      2%   0.873         15.81   21.00  <- meilleur, enregistré
  50000      679      2%   1.014         13.69   18.83
```

| Colonne | Sens |
|---|---|
| pas | nombre de cases parcourues depuis le début |
| parties | nombre de parties terminées |
| hasard | epsilon, la part d'actions au hasard |
| erreur | écart moyen entre notes données et notes visées |
| entraînement | score moyen des 100 dernières parties, hasard compris |
| examen | score moyen sur 100 parties sans hasard : **la colonne à regarder** |

Trois choses surprenantes, mais normales :

- **L'entraînement est plus bas que l'examen.** Le hasard fait mourir le serpent, et la moyenne contient encore d'anciennes parties.
- **L'erreur monte.** Au début, presque toutes les notes sont proches de 0, donc faciles à prévoir. Quand l'IA mange, il y a plus de choses à prévoir. L'erreur ne mesure pas la qualité du jeu.
- **L'examen monte et descend.** Le réseau change sans cesse, et 100 parties laissent une part de chance. C'est pour ça que `train.py` garde le meilleur réseau, pas le dernier.

Les mêmes chiffres sont enregistrés dans `runs/dqn.csv`.

`dqn_agent.py` mesure ensuite le réseau sur des parties nouvelles. Le meilleur examen est un peu flatteur, puisqu'on a justement gardé le plus haut.

## Pourquoi ça bloque vers 20

L'IA voit seulement les 3 cases qui touchent sa tête. Elle ne sait ni où est son corps, ni si elle entre dans un cul-de-sac.
Sur 1000 parties jouées après l'entraînement, les 1000 se sont terminées de la même façon : serpent enfermé, danger devant, à gauche et à droite.

S'entraîner plus longtemps n'y change rien : 100 000 pas donnent le même niveau que 50 000. Il faut lui montrer plus de choses, et c'est le but de l'étape 1.6, où elle verra toute la grille.

## Essais à faire

```bash
uv run train.py --pas 5000 --modele runs/court.pt     # un entraînement très court
uv run dqn_agent.py --voir --modele runs/court.pt     # le regarder jouer
uv run dqn_agent.py --voir --vitesse 1                # lire les notes tranquillement
```

Dans `dqn.py`, change `gamma` de 0,9 à 0,5 et relance : l'IA pense à moins long terme. Compare les scores avec `dqn_agent.py`. Pour revenir en arrière : `git restore dqn.py`
