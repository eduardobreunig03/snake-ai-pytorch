import random
import numpy as np
import torch
from collections import deque

from constants import (
    Direction, Point, BLOCK_SIZE,
    MAX_MEMORY, BATCH_SIZE, LEARNING_RATE, GAMMA,
    EPSILON_START, EPSILON_CEILING,
    STATE_SIZE, HIDDEN_SIZE, ACTION_SIZE,
)
from model import LinearQNet, QTrainer


class Agent:

    def __init__(
        self,
        lr=LEARNING_RATE,
        gamma=GAMMA,
        epsilon_start=EPSILON_START,
        epsilon_ceiling=EPSILON_CEILING,
        batch_size=BATCH_SIZE,
        hidden_size=HIDDEN_SIZE,
        max_memory=MAX_MEMORY,
    ):
        self.n_games = 0
        self.epsilon_start = epsilon_start
        self.epsilon_ceiling = epsilon_ceiling
        self.batch_size = batch_size
        self.gamma = gamma
        self.memory = deque(maxlen=max_memory)
        self.model = LinearQNet(STATE_SIZE, hidden_size, ACTION_SIZE)
        self.trainer = QTrainer(self.model, lr=lr, gamma=gamma)

    def get_state(self, game):
        head = game.snake[0]
        point_l = Point(head.x - BLOCK_SIZE, head.y)
        point_r = Point(head.x + BLOCK_SIZE, head.y)
        point_u = Point(head.x, head.y - BLOCK_SIZE)
        point_d = Point(head.x, head.y + BLOCK_SIZE)

        dir_l = game.direction == Direction.LEFT
        dir_r = game.direction == Direction.RIGHT
        dir_u = game.direction == Direction.UP
        dir_d = game.direction == Direction.DOWN

        state = [
            # Danger straight
            (dir_r and game.is_collision(point_r)) or
            (dir_l and game.is_collision(point_l)) or
            (dir_u and game.is_collision(point_u)) or
            (dir_d and game.is_collision(point_d)),

            # Danger right
            (dir_u and game.is_collision(point_r)) or
            (dir_d and game.is_collision(point_l)) or
            (dir_l and game.is_collision(point_u)) or
            (dir_r and game.is_collision(point_d)),

            # Danger left
            (dir_d and game.is_collision(point_r)) or
            (dir_u and game.is_collision(point_l)) or
            (dir_r and game.is_collision(point_u)) or
            (dir_l and game.is_collision(point_d)),

            # Move direction
            dir_l,
            dir_r,
            dir_u,
            dir_d,

            # Food location
            game.food.x < game.head.x,
            game.food.x > game.head.x,
            game.food.y < game.head.y,
            game.food.y > game.head.y,
        ]

        return np.array(state, dtype=int)

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        sample = random.sample(self.memory, self.batch_size) if len(self.memory) > self.batch_size else self.memory
        states, actions, rewards, next_states, dones = zip(*sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def train_short_memory(self, state, action, reward, next_state, done):
        self.trainer.train_step(state, action, reward, next_state, done)

    def get_action(self, state):
        self.epsilon = self.epsilon_start - self.n_games
        action = [0, 0, 0]
        if random.randint(0, self.epsilon_ceiling) < self.epsilon:
            action[random.randint(0, 2)] = 1
        else:
            state_tensor = torch.tensor(state, dtype=torch.float)
            action[torch.argmax(self.model(state_tensor)).item()] = 1
        return action
