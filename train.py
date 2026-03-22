import pygame

from agent import Agent
from game import SnakeGameAI
from helper import plot
from model_repo import save_slot, best_record_for_level, slot_name
from constants import (
    LEARNING_RATE, GAMMA, EPSILON_START, EPSILON_CEILING,
    BATCH_SIZE, HIDDEN_SIZE, MAX_MEMORY,
    REWARD_EAT, REWARD_COLLISION,
)


def train(
    level=1,
    lr=LEARNING_RATE,
    gamma=GAMMA,
    epsilon_start=EPSILON_START,
    epsilon_ceiling=EPSILON_CEILING,
    batch_size=BATCH_SIZE,
    hidden_size=HIDDEN_SIZE,
    max_memory=MAX_MEMORY,
    reward_eat=REWARD_EAT,
    reward_collision=REWARD_COLLISION,
):
    config = dict(
        level=level, lr=lr, gamma=gamma,
        epsilon_start=epsilon_start, epsilon_ceiling=epsilon_ceiling,
        batch_size=batch_size, hidden_size=hidden_size,
        reward_eat=reward_eat, reward_collision=reward_collision,
    )

    plot_scores, plot_mean_scores = [], []
    total_score = 0
    record = 0
    agent = Agent(
        lr=lr, gamma=gamma,
        epsilon_start=epsilon_start, epsilon_ceiling=epsilon_ceiling,
        batch_size=batch_size, hidden_size=hidden_size, max_memory=max_memory,
    )
    game = SnakeGameAI(level=level, reward_eat=reward_eat, reward_collision=reward_collision)

    while True:
        state_old = agent.get_state(game)
        action    = agent.get_action(state_old)
        reward, done, score = game.play_step(action)
        state_new = agent.get_state(game)

        agent.train_short_memory(state_old, action, reward, state_new, done)
        agent.remember(state_old, action, reward, state_new, done)

        if game.exit_requested:
            meta = {**config, 'record': record, 'n_games': agent.n_games}
            save_slot(slot_name(level, 'last'), agent.model, meta)
            pygame.quit()
            return

        if done:
            game.reset()
            agent.n_games += 1
            agent.train_long_memory()

            if score > record:
                record = score
                meta = {**config, 'record': record, 'n_games': agent.n_games}

                save_slot(slot_name(level, 'last'), agent.model, meta)

                if record > best_record_for_level(level):
                    save_slot(slot_name(level, 'best'), agent.model, meta)

            print(f'Game {agent.n_games}  Score {score}  Record {record}')

            plot_scores.append(score)
            total_score += score
            plot_mean_scores.append(total_score / agent.n_games)
            plot(plot_scores, plot_mean_scores)


if __name__ == '__main__':
    train()
