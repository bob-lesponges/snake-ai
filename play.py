"""Jouer à Snake au clavier : uv run play.py"""

import argparse
from collections import deque

import pygame

from game import Direction, SnakeGame

CELL = 56
MARGIN = 20
HEADER = 64

BACKGROUND = (24, 27, 33)
GRID_DARK = (34, 39, 47)
GRID_LIGHT = (39, 45, 54)
BODY = (76, 175, 110)
HEAD = (134, 226, 160)
DEAD = (224, 108, 96)
FOOD = (235, 87, 87)
TEXT = (236, 239, 244)
MUTED = (150, 158, 172)

KEYS = {
    pygame.K_UP: Direction.UP,
    pygame.K_RIGHT: Direction.RIGHT,
    pygame.K_DOWN: Direction.DOWN,
    pygame.K_LEFT: Direction.LEFT,
    pygame.K_z: Direction.UP,
    pygame.K_d: Direction.RIGHT,
    pygame.K_s: Direction.DOWN,
    pygame.K_q: Direction.LEFT,
}


class App:
    def __init__(self, speed: float):
        self.game = SnakeGame()
        self.step_ms = 1000 / speed
        self.best = 0
        side = self.game.size * CELL + 2 * MARGIN
        self.screen = pygame.display.set_mode((side, side + HEADER))
        pygame.display.set_caption("Snake")
        self.font = pygame.font.Font(None, 34)
        self.big_font = pygame.font.Font(None, 64)
        self.new_game()

    def new_game(self) -> None:
        self.game.reset()
        self.turns: deque[Direction] = deque()
        self.elapsed = 0.0
        self.started = False
        self.paused = False

    def handle_key(self, key: int) -> bool:
        """Traite une touche. Renvoie False pour quitter."""
        if key == pygame.K_ESCAPE:
            return False
        if self.game.game_over:
            if key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                self.new_game()
        elif key == pygame.K_SPACE:
            if self.started:
                self.paused = not self.paused
        elif key in KEYS and not self.paused:
            self.queue_turn(KEYS[key])
        return True

    def queue_turn(self, direction: Direction) -> None:
        """Retient jusqu'à deux virages, pour ne perdre aucun appui rapide."""
        previous = self.turns[-1] if self.turns else self.game.direction
        if direction is previous.opposite:
            return
        self.started = True
        if direction is not previous and len(self.turns) < 2:
            self.turns.append(direction)

    def update(self, dt_ms: float) -> None:
        if not self.started or self.paused or self.game.game_over:
            return
        self.elapsed += dt_ms
        while self.elapsed >= self.step_ms and not self.game.game_over:
            self.elapsed -= self.step_ms
            self.game.step(self.turns.popleft() if self.turns else None)
            self.best = max(self.best, self.game.score)

    def draw(self) -> None:
        self.screen.fill(BACKGROUND)
        width = self.screen.get_width()
        score = self.font.render(f"Score : {self.game.score}", True, TEXT)
        best = self.font.render(f"Record : {self.best}", True, MUTED)
        self.screen.blit(score, (MARGIN, 28))
        self.screen.blit(best, (width - MARGIN - best.get_width(), 28))

        for y in range(self.game.size):
            for x in range(self.game.size):
                color = GRID_LIGHT if (x + y) % 2 else GRID_DARK
                pygame.draw.rect(self.screen, color, self.cell_rect((x, y)))

        if self.game.food is not None:
            center = self.cell_rect(self.game.food).center
            pygame.draw.circle(self.screen, FOOD, center, CELL // 3)
        self.draw_snake()

        if self.game.game_over:
            title = "Gagné !" if self.game.won else "Perdu"
            self.draw_message(title, "Entrée pour rejouer, Échap pour quitter")
        elif self.paused:
            self.draw_message("Pause", "Espace pour reprendre")
        elif not self.started:
            self.draw_message("Snake", "Flèches ou ZQSD pour commencer")
        pygame.display.flip()

    def draw_snake(self) -> None:
        cells = list(self.game.snake)
        # Relier les cases voisines rend le trajet du serpent lisible.
        for a, b in zip(cells, cells[1:]):
            link = self.cell_rect(a).union(self.cell_rect(b)).inflate(-12, -12)
            pygame.draw.rect(self.screen, BODY, link, border_radius=12)

        lost = self.game.game_over and not self.game.won
        head = self.cell_rect(cells[0]).inflate(-8, -8)
        pygame.draw.rect(self.screen, DEAD if lost else HEAD, head, border_radius=14)
        dx, dy = self.game.direction.value
        for side in (-1, 1):
            eye = (
                head.centerx + dx * 9 - dy * side * 10,
                head.centery + dy * 9 + dx * side * 10,
            )
            pygame.draw.circle(self.screen, BACKGROUND, eye, 4)

    def draw_message(self, title: str, hint: str) -> None:
        width = self.screen.get_width()
        band = pygame.Surface((width, 130), pygame.SRCALPHA)
        band.fill((*BACKGROUND, 225))
        for font, text, color, y in (
            (self.big_font, title, TEXT, 46),
            (self.font, hint, MUTED, 96),
        ):
            image = font.render(text, True, color)
            band.blit(image, image.get_rect(center=(width // 2, y)))
        # Dans la moitié où la tête n'est pas, pour ne pas la cacher.
        row = 1 if self.game.head[1] >= self.game.size // 2 else self.game.size - 4
        self.screen.blit(band, (0, HEADER + MARGIN + row * CELL))

    @staticmethod
    def cell_rect(cell: tuple[int, int]) -> pygame.Rect:
        x, y = cell
        return pygame.Rect(MARGIN + x * CELL, HEADER + MARGIN + y * CELL, CELL, CELL)

    def run(self) -> None:
        clock = pygame.time.Clock()
        running = True
        while running:
            dt = clock.tick(60)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    running = self.handle_key(event.key) and running
            self.update(dt)
            self.draw()


def main() -> None:
    parser = argparse.ArgumentParser(description="Jouer à Snake au clavier")
    parser.add_argument("--vitesse", type=float, default=6, help="cases par seconde")
    args = parser.parse_args()
    if args.vitesse <= 0:
        parser.error("--vitesse doit être supérieure à 0")

    pygame.init()
    try:
        App(args.vitesse).run()
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
