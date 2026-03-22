from enum import Enum
from collections import namedtuple


class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4


Point = namedtuple('Point', 'x y')

GRID_COLS = 42
GRID_ROWS = 26
BLOCK_SIZE = 30                         # fraction of window: width / GRID_COLS
GAME_WIDTH = BLOCK_SIZE * GRID_COLS     # 1440
GAME_HEIGHT = BLOCK_SIZE * GRID_ROWS    # 960

FONT_SIZE = max(18, BLOCK_SIZE)
FONT_PATH = 'arial.ttf'

AI_SPEED = 40
HUMAN_SPEED = 10
N_OBSTACLES = 12

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (200, 0, 0)
BEIGE = (245, 235, 210)
SNAKE_BRIGHT = (57, 220, 57)
SNAKE_DARK = (20, 110, 20)
OBSTACLE_COLOR = (139, 90, 43)
BLUE1 = (0, 0, 255)
BLUE2 = (0, 100, 255)

REWARD_EAT = 10
REWARD_COLLISION = -10

MAX_MEMORY = 100_000
BATCH_SIZE = 1_000
LEARNING_RATE = 0.001
GAMMA = 0.9
EPSILON_START = 80
EPSILON_CEILING = 200

STATE_SIZE = 11
HIDDEN_SIZE = 256
ACTION_SIZE = 3

MODEL_DIR = './model'
MODEL_FILE = 'model.pth'
