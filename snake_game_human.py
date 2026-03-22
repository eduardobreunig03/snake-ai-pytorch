import pygame
import random

from constants import (
    Direction, Point,
    BLOCK_SIZE, FONT_PATH, FONT_SIZE,
    GAME_WIDTH, GAME_HEIGHT, HUMAN_SPEED,
    BEIGE, BLACK, WHITE, RED, SNAKE_BRIGHT, SNAKE_DARK, OBSTACLE_COLOR,
)
from obstacles import generate_obstacles

INNER   = BLOCK_SIZE - 6
BTN_RED = (180, 50, 50)


class SnakeGame:

    def __init__(self, w=GAME_WIDTH, h=GAME_HEIGHT, level=1):
        self.w = w
        self.h = h
        self.level = level
        pygame.init()
        self._font     = pygame.font.Font(FONT_PATH, FONT_SIZE)
        self._hud_font = pygame.font.Font(FONT_PATH, 15)
        self._exit_btn = pygame.Rect(self.w - 115, 8, 105, 30)
        self.display   = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption(f'Snake — Level {level}')
        self.clock = pygame.time.Clock()
        self.reset()

    def reset(self):
        self.exit_requested = False
        self.direction = Direction.RIGHT
        self.head = Point(
            (self.w // 2 // BLOCK_SIZE) * BLOCK_SIZE,
            (self.h // 2 // BLOCK_SIZE) * BLOCK_SIZE,
        )
        self.snake = [
            self.head,
            Point(self.head.x - BLOCK_SIZE, self.head.y),
            Point(self.head.x - 2 * BLOCK_SIZE, self.head.y),
        ]
        self.score = 0
        self.food  = None
        self._place_food()
        self.obstacles = generate_obstacles(self.w, self.h, self.level, self.snake, self.food)

    def _place_food(self):
        while True:
            x = random.randint(0, (self.w - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
            y = random.randint(0, (self.h - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
            candidate = Point(x, y)
            if candidate not in self.snake:
                self.food = candidate
                break

    def play_step(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); quit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.exit_requested = True
                elif event.key == pygame.K_LEFT  and self.direction != Direction.RIGHT:
                    self.direction = Direction.LEFT
                elif event.key == pygame.K_RIGHT and self.direction != Direction.LEFT:
                    self.direction = Direction.RIGHT
                elif event.key == pygame.K_UP    and self.direction != Direction.DOWN:
                    self.direction = Direction.UP
                elif event.key == pygame.K_DOWN  and self.direction != Direction.UP:
                    self.direction = Direction.DOWN
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self._exit_btn.collidepoint(event.pos):
                    self.exit_requested = True

        self._move(self.direction)
        self.snake.insert(0, self.head)

        if self._is_collision():
            return True, self.score

        if self.head == self.food:
            self.score += 1
            self._place_food()
        else:
            self.snake.pop()

        self._update_ui()
        self.clock.tick(HUMAN_SPEED)
        return False, self.score

    def _is_collision(self):
        if self.head.x > self.w - BLOCK_SIZE or self.head.x < 0 or self.head.y > self.h - BLOCK_SIZE or self.head.y < 0:
            return True
        if self.head in self.snake[1:]:
            return True
        if self.head in self.obstacles:
            return True
        return False

    def _update_ui(self):
        self.display.fill(BEIGE)

        grid_color = (238, 229, 205)
        for x in range(0, self.w, BLOCK_SIZE):
            pygame.draw.line(self.display, grid_color, (x, 0), (x, self.h))
        for y in range(0, self.h, BLOCK_SIZE):
            pygame.draw.line(self.display, grid_color, (0, y), (self.w, y))

        for pt in self.obstacles:
            pygame.draw.rect(self.display, OBSTACLE_COLOR, pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            pygame.draw.rect(self.display, BLACK,          pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE), 2)

        for pt in self.snake:
            pygame.draw.rect(self.display, SNAKE_DARK,   pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            pygame.draw.rect(self.display, SNAKE_BRIGHT, pygame.Rect(pt.x + 3, pt.y + 3, INNER, INNER))

        pygame.draw.rect(self.display, RED, pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE))

        self.display.blit(self._font.render('Score: ' + str(self.score), True, BLACK), (0, 0))

        pygame.draw.rect(self.display, BTN_RED, self._exit_btn, border_radius=6)
        pygame.draw.rect(self.display, BLACK,   self._exit_btn, 1, border_radius=6)
        t = self._hud_font.render('✕  Menu', True, WHITE)
        self.display.blit(t, t.get_rect(center=self._exit_btn.center))

        pygame.display.flip()

    def _move(self, direction):
        x = self.head.x
        y = self.head.y
        if direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif direction == Direction.UP:
            y -= BLOCK_SIZE
        self.head = Point(x, y)


if __name__ == '__main__':
    game = SnakeGame()
    while True:
        game_over, score = game.play_step()
        if game_over: break
    print('Final Score', score)
    pygame.quit()
