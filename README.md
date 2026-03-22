# OutSlithered — Snake Reinforcement Learning

A Snake game where an AI agent learns to play through **Deep Q-Learning (DQN)**, built with PyTorch and Pygame. You can train the AI, watch it improve over time, play the game yourself, and manage saved models through a visual interface.

---

This project uses **Deep Q-Learning (DQN)**, where a neural network approximates the Q-function, the expected future reward for each action given a state. Over thousands of games the network learns which moves lead to survival and higher scores.

### State Representation

The agent observes 11 binary features per frame:

| Feature | Description |
|---|---|
| Danger straight / right / left | Is there a wall, obstacle, or snake body in that direction? |
| Direction (L / R / U / D) | Current heading of the snake |
| Food left / right / up / down | Relative position of food |

### Neural Network

```
Input (11)  →  Hidden (256, ReLU)  →  Output (3)
```

The three outputs correspond to: **go straight**, **turn right**, **turn left**.

### Exploration vs Exploitation

Early in training the agent explores randomly (controlled by **Epsilon**). As it plays more games, it relies increasingly on what the network has learned. The `Epsilon Start` and `Epsilon Ceiling` hyperparameters control this schedule.

---

## Requirements

- Python 3.9+
- PyTorch
- Pygame
- NumPy
- Matplotlib

### Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate          # Windows

pip install torch pygame numpy matplotlib
```

---

## How to Run

```bash
python menu.py
```

This opens the main menu. Everything is driven from there.

---

## Menu Overview

### Main Menu

The main screen shows a **live background snake** driven by the best saved AI model. It gets smarter as you train. Three buttons lead to the main modes:

| Button | Description |
|---|---|
| **Train** | Configure hyperparameters and train the AI |
| **Play** | Play Snake yourself with keyboard controls |
| **Model Repository** | Browse, watch, and manage saved models |

A **Scoreboard** at the bottom shows your personal best and the AI's best score for each level side by side. Clicking an AI score opens its full configuration.

> **ⓘ icon** (bottom-left) — hover for a description of the background snake feature.

---

## Game Modes

### Train AI

1. Select **Train** → choose a difficulty level
2. Adjust **hyperparameters** with the sliders (or leave defaults)
3. Click **Start Training →**

The game window opens and the AI starts playing. A **live plot** tracks score and rolling average. Hit **✕ Menu** at any time to stop — the current model is saved automatically and you return to the menu.

**Models are saved automatically:**
- `level_N_last` — saved whenever a new record is set during training
- `level_N_best` — saved when the record exceeds all previous runs for that level

### Play Yourself

Use the **arrow keys** to control the snake. Colliding with a wall, obstacle, or your own tail ends the game. Your personal best per level is saved automatically and shown in the scoreboard.

| Key | Action |
|---|---|
| ↑ ↓ ← → | Move |
| ESC / ✕ Menu | Return to menu |

---

## Difficulty Levels

| Level | Obstacles |
|---|---|
| **Level 1** | Open field — no obstacles |
| **Level 2** | Random scattered blocks |
| **Level 3** | Walls and L-shaped structures |

Each level has its own independent model repository and scoreboard entries.

---

## Hyperparameters

Adjustable from the training screen before each session:

| Parameter | Default | Description |
|---|---|---|
| Learning Rate | 0.001 | How fast the network weights update |
| Gamma (γ) | 0.9 | Discount factor for future rewards |
| Epsilon Start | 80 | Games of pure exploration at the start |
| Epsilon Ceiling | 200 | Games until exploration fully phases out |
| Batch Size | 1000 | Samples drawn from memory per training step |
| Hidden Layer Size | 256 | Width of the neural network hidden layer |
| Food Reward | 10 | Reward given when the snake eats food |
| Crash Penalty | -10 | Penalty given when the snake crashes |

---

## Model Repository

Access via **Model Repository** from the main menu. For each level, the **best** and **last** saved models are displayed as cards showing score, games played, hyperparameters, and reward settings.

Each card has three buttons:

| Button | Action |
|---|---|
| **▶ Watch** | Run the model i -game until it crashes |
| **⚙ Config** | View full configuration and watch from there |
| **★ BG** | Pin this model as the menu background snake |

The **★ BG** button (orange when active) sets a dedicated background model that is independent of ongoing training — it will not be overwritten unless you pin a new one.

---

## Project Structure

```
.
├── menu.py              # Main menu, all screens, background snake
├── train.py             # AI training loop
├── agent.py             # DQN agent — state, action, memory, training
├── model.py             # Neural network (LinearQNet) and QTrainer
├── game.py              # Snake environment for AI (SnakeGameAI)
├── snake_game_human.py  # Snake environment for human play
├── obstacles.py         # Obstacle generation per level
├── model_repo.py        # Save / load / copy model slots
├── constants.py         # All shared constants and hyperparameter defaults
├── helper.py            # Live training plot
├── model_repo/          # Saved model weights and configs
│   ├── level_1_best/
│   ├── level_1_last/
│   ├── level_2_best/
│   └── background/      # Pinned background model
└── human_scores.json    # Personal best scores per level
```

---

## Tips for Training a Good Model

- **Start with Level 1** and train until the snake consistently scores 20+
- A larger **Hidden Layer Size** (e.g. 512) can improve performance but trains slower
- Increasing **Food Reward** relative to **Crash Penalty** encourages more aggressive food-seeking
- Once you have a strong Level 1 model, pin it as the background via **★ BG** — it will not be overwritten by future training sessions
- Level 2 and 3 benefit from training from scratch since obstacle avoidance requires different strategies
