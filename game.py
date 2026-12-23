"""Moteur de Snake, sans affichage : il servira aussi à entraîner l'IA."""

import random
from collections import deque
from enum import Enum

Cell = tuple[int, int]  # (x, y), avec (0, 0) en haut à gauche


class Direction(Enum):
    UP = (0, -1)
    RIGHT = (1, 0)
    DOWN = (0, 1)
    LEFT = (-1, 0)

    @property
    def opposite(self) -> "Direction":
        dx, dy = self.value
        return Direction((-dx, -dy))


class SnakeGame:
    def __init__(self, size: int = 10, seed: int | None = None):
        if size < 5:
            raise ValueError("La grille doit faire au moins 5 cases de côté")
        self.size = size
        self.rng = random.Random(seed)
        self.reset()

    def reset(self) -> None:
        """Commence une partie : serpent de 3 cases au centre, tourné vers la droite."""
        x = y = self.size // 2
        self.snake: deque[Cell] = deque([(x, y), (x - 1, y), (x - 2, y)])
        self.direction = Direction.RIGHT
        self.score = 0
        self.game_over = False
        self.won = False
        self.food: Cell | None = self._place_food()

    @property
    def head(self) -> Cell:
        return self.snake[0]

    def step(self, direction: Direction | None = None) -> bool:
        """Avance d'une case. Renvoie True si une pomme est mangée.

        Sans direction, ou si c'est un demi-tour, le serpent continue tout droit.
        """
        if self.game_over:
            raise RuntimeError("Partie terminée : appeler reset()")

        if direction is not None and direction is not self.direction.opposite:
            self.direction = direction

        dx, dy = self.direction.value
        new_head = (self.head[0] + dx, self.head[1] + dy)

        if self.is_collision(new_head):
            self.game_over = True
            return False

        self.snake.appendleft(new_head)
        if new_head != self.food:
            self.snake.pop()
            return False

        self.score += 1
        self.food = self._place_food()
        if self.food is None:  # le serpent remplit la grille
            self.won = True
            self.game_over = True
        return True

    def is_collision(self, cell: Cell) -> bool:
        """Indique si la tête mourrait en allant sur cette case au prochain pas."""
        x, y = cell
        if not (0 <= x < self.size and 0 <= y < self.size):
            return True
        # La queue avance en même temps que la tête : sa case se libère.
        # Elle ne porte jamais de pomme, donc le serpent n'y grandit pas.
        return cell in self.snake and cell != self.snake[-1]

    def _place_food(self) -> Cell | None:
        occupied = set(self.snake)
        free = [
            (x, y)
            for y in range(self.size)
            for x in range(self.size)
            if (x, y) not in occupied
        ]
        return self.rng.choice(free) if free else None
