import pygame
import numpy as np

from constants import (
    Direction, Point,
    BLOCK_SIZE, FONT_PATH, FONT_SIZE,
    GAME_WIDTH, GAME_HEIGHT, AI_SPEED,
    BEIGE, BLACK, WHITE, RED, SNAKE_BRIGHT, SNAKE_DARK, OBSTACLE_COLOR,
    REWARD_EAT, REWARD_COLLISION,
)
from obstacles import generate_obstacles

INNER   = BLOCK_SIZE - 6
BTN_RED = (180, 50, 50)


class SnakeGameAI:

    def __init__(self, w=GAME_WIDTH, h=GAME_HEIGHT, level=1, reward_eat=REWARD_EAT, reward_collision=REWARD_COLLISION):
        self.w = w
        self.h = h
        self.level = level
        self.reward_eat = reward_eat
        self.reward_collision = reward_collision
        pygame.init()
        self._font     = pygame.font.Font(FONT_PATH, FONT_SIZE)
        self._hud_font = pygame.font.Font(FONT_PATH, 15)
        self._exit_btn = pygame.Rect(self.w - 115, 8, 105, 30)
        self.display   = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption(f'Snake AI — Level {level}')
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
        self.obstacles     = generate_obstacles(self.w, self.h, self.level, self.snake, self.food)
        self.frame_iteration = 0

    def _place_food(self):
        import random
        while True:
            x = random.randint(0, (self.w - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
            y = random.randint(0, (self.h - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
            candidate = Point(x, y)
            if candidate not in self.snake:
                self.food = candidate
                break

    def play_step(self, action):
        self.frame_iteration += 1

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); quit()
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self.exit_requested = True
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self._exit_btn.collidepoint(event.pos):
                    self.exit_requested = True

        self._move(action)
        self.snake.insert(0, self.head)

        reward    = 0
        game_over = False
        if self.is_collision() or self.frame_iteration > 100 * len(self.snake):
            game_over = True
            reward    = REWARD_COLLISION
            return reward, game_over, self.score

        if self.head == self.food:
            self.score += 1
            reward = self.reward_eat
            self._place_food()
        else:
            self.snake.pop()

        self._update_ui()
        self.clock.tick(AI_SPEED)
        return reward, game_over, self.score

    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        if pt.x > self.w - BLOCK_SIZE or pt.x < 0 or pt.y > self.h - BLOCK_SIZE or pt.y < 0:
            return True
        if pt in self.snake[1:]:
            return True
        if pt in self.obstacles:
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

    def _move(self, action):
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = clock_wise.index(self.direction)

        if np.array_equal(action, [1, 0, 0]):
            new_dir = clock_wise[idx]
        elif np.array_equal(action, [0, 1, 0]):
            new_dir = clock_wise[(idx + 1) % 4]
        else:
            new_dir = clock_wise[(idx - 1) % 4]

        self.direction = new_dir

        x = self.head.x
        y = self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE

        self.head = Point(x, y)
