import random
from constants import Point, BLOCK_SIZE, N_OBSTACLES


def generate_obstacles(w, h, level, snake, food):
    if level == 1:
        return []
    elif level == 2:
        return _random_blocks(w, h, snake, food)
    else:
        return _wall_obstacles(w, h, snake, food)


def _random_blocks(w, h, snake, food):
    obstacles = []
    taken = set(snake) | {food}
    while len(obstacles) < N_OBSTACLES:
        x = random.randint(0, (w - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        y = random.randint(0, (h - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        pt = Point(x, y)
        if pt not in taken and pt not in obstacles:
            obstacles.append(pt)
    return obstacles


def _wall_obstacles(w, h, snake, food):
    obstacles = []
    taken = set(snake) | {food}
    cols = w // BLOCK_SIZE
    rows = h // BLOCK_SIZE
    walls_placed = 0
    attempts = 0

    while walls_placed < 5 and attempts < 300:
        attempts += 1
        wall_type = random.choice(['horizontal', 'vertical', 'L'])
        length = random.randint(4, 7)
        cx = random.randint(3, cols - length - 3)
        cy = random.randint(3, rows - length - 3)
        x = cx * BLOCK_SIZE
        y = cy * BLOCK_SIZE

        if wall_type == 'horizontal':
            pts = [Point(x + i * BLOCK_SIZE, y) for i in range(length)]
        elif wall_type == 'vertical':
            pts = [Point(x, y + i * BLOCK_SIZE) for i in range(length)]
        else:  # L-shape
            h_len = random.randint(3, 5)
            v_len = random.randint(2, 4)
            if cx + h_len > cols - 3 or cy + v_len > rows - 3:
                continue
            pts = [Point(x + i * BLOCK_SIZE, y) for i in range(h_len)]
            pts += [Point(x, y + i * BLOCK_SIZE) for i in range(1, v_len)]

        if not set(pts) & (taken | set(obstacles)):
            obstacles.extend(pts)
            walls_placed += 1

    return obstacles
