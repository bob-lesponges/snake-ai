"""Snake sous une forme qu'un programme peut piloter (interface Gymnasium)."""

import random

import gymnasium as gym
import numpy as np

from game import Direction, SnakeGame

# Dans le sens des aiguilles d'une montre : tourner à droite, c'est prendre la suivante.
CLOCKWISE = (Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT)

STRAIGHT, TURN_LEFT, TURN_RIGHT = 0, 1, 2
ACTION_NAMES = ("tout droit", "gauche", "droite")
TURNS = {STRAIGHT: 0, TURN_LEFT: -1, TURN_RIGHT: 1}

STATE_NAMES = (
    "danger devant",
    "danger à gauche",
    "danger à droite",
    "va vers le haut",
    "va vers la droite",
    "va vers le bas",
    "va vers la gauche",
    "pomme plus haut",
    "pomme plus à droite",
    "pomme plus bas",
    "pomme plus à gauche",
)

REWARD_FOOD = 10.0
REWARD_DEATH = -10.0
REWARD_STEP = 0.0


class SnakeEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, size: int = 10):
        self.game = SnakeGame(size)
        self.action_space = gym.spaces.Discrete(len(ACTION_NAMES))
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(len(STATE_NAMES),), dtype=np.float32
        )
        self.steps_without_food = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """Commence une partie. Renvoie (état, infos)."""
        super().reset(seed=seed)
        if seed is not None:
            self.game.rng = random.Random(seed)
        self.game.reset()
        self.steps_without_food = 0
        return self._state(), self._info()

    def step(self, action: int):
        """Joue une action. Renvoie (état, récompense, terminated, truncated, infos)."""
        ate = self.game.step(self._direction_after(action))
        self.steps_without_food = 0 if ate else self.steps_without_food + 1

        if ate:
            reward = REWARD_FOOD
        elif self.game.game_over:
            reward = REWARD_DEATH
        else:
            reward = REWARD_STEP

        # terminated : la partie est finie selon les règles (mort ou victoire).
        # truncated : on l'arrête de l'extérieur, car le serpent tourne en rond.
        terminated = self.game.game_over
        truncated = (
            not terminated and self.steps_without_food >= 100 * len(self.game.snake)
        )
        return self._state(), reward, terminated, truncated, self._info()

    def _direction_after(self, action: int) -> Direction:
        """Convertit une action relative (gauche...) en direction absolue (haut...)."""
        index = CLOCKWISE.index(self.game.direction) + TURNS[int(action)]
        return CLOCKWISE[index % 4]

    def _state(self) -> np.ndarray:
        """Les 11 valeurs vues par l'agent, dans l'ordre de STATE_NAMES (1 = oui)."""
        game = self.game
        x, y = game.head

        dangers = []
        for action in (STRAIGHT, TURN_LEFT, TURN_RIGHT):
            dx, dy = self._direction_after(action).value
            dangers.append(game.is_collision((x + dx, y + dy)))

        directions = [game.direction is direction for direction in CLOCKWISE]

        # Grille pleine : plus de pomme, donc les quatre valeurs restent à 0.
        food_x, food_y = game.food if game.food is not None else (x, y)
        food = [food_y < y, food_x > x, food_y > y, food_x < x]

        return np.array(dangers + directions + food, dtype=np.float32)

    def _info(self) -> dict:
        return {"score": self.game.score}
