import json
import os
import pygame
import sys
import torch

from constants import (
    FONT_PATH, BEIGE, BLACK, WHITE,
    SNAKE_DARK, SNAKE_BRIGHT, OBSTACLE_COLOR,
    BLOCK_SIZE, Direction, Point,
    LEARNING_RATE, GAMMA, EPSILON_START, EPSILON_CEILING,
    BATCH_SIZE, HIDDEN_SIZE, STATE_SIZE, ACTION_SIZE,
    REWARD_EAT, REWARD_COLLISION,
)
from model_repo import load_slot, slot_name, copy_slot, BG_SLOT

W,    H    = 940, 800
HP_W, HP_H = 940, 800
RW,   RH   = 940, 800
RADIUS     = 12
BTN_W, BTN_H = 220, 58
LVL_W, LVL_H = 460, 70

BLUE   = (70,  90,  200)
GREY   = (120, 120, 120)
GOLD   = (190, 145,  20)
TEAL   = (30,  140, 130)
BG_CLR = (210,  90,  20)   # orange — active ★ BG highlight

LEVEL_ACCENTS = {1: SNAKE_DARK, 2: TEAL, 3: GOLD}
LEVEL_NAMES   = {1: 'Level 1',
                 2: 'Level 2',
                 3: 'Level 3 '}

LEVELS = [
    (1, 'Level 1', 'No obstacles — open field'),
    (2, 'Level 2', 'Random scattered blocks'),
    (3, 'Level 3', 'Walls & L-shaped structures'),
]

SCORES_FILE = './human_scores.json'

def _load_scores():
    if os.path.exists(SCORES_FILE):
        try:
            with open(SCORES_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return {}

def _save_score(level, score):
    scores = _load_scores()
    key = str(level)
    if score > scores.get(key, 0):
        scores[key] = score
        with open(SCORES_FILE, 'w') as f:
            json.dump(scores, f, indent=2)

# ── Slider ────────────────────────────────────────────────────────────────────
class Slider:
    HANDLE_R = 10
    TRACK_H  = 6

    def __init__(self, label, x, y, w, mn, mx, default, integer=False, fmt=None):
        self.label   = label
        self.x, self.y, self.w = x, y, w
        self.mn, self.mx       = mn, mx
        self.default = self._raw = float(default)
        self.integer = integer
        self.fmt     = fmt or ('{:.0f}' if integer else '{:.4f}')
        self.dragging = False
        self._track  = pygame.Rect(x, y + 22, w, self.TRACK_H)

    @property
    def value(self):
        return int(round(self._raw)) if self.integer else round(self._raw, 6)

    def _hx(self):
        r = (self._raw - self.mn) / (self.mx - self.mn)
        return int(self._track.x + r * self.w)

    def reset(self):
        self._raw = self.default

    def handle_event(self, e):
        hx, hy = self._hx(), self._track.centery
        if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            if abs(e.pos[0]-hx) <= self.HANDLE_R+4 and abs(e.pos[1]-hy) <= self.HANDLE_R+4:
                self.dragging = True
        if e.type == pygame.MOUSEBUTTONUP:
            self.dragging = False
        if e.type == pygame.MOUSEMOTION and self.dragging:
            r = (e.pos[0] - self._track.x) / self.w
            self._raw = self.mn + max(0.0, min(1.0, r)) * (self.mx - self.mn)

    def draw(self, surf, lf, accent):
        pygame.draw.rect(surf, (200, 195, 185), self._track, border_radius=3)
        filled = pygame.Rect(self._track.x, self._track.y, self._hx()-self._track.x, self.TRACK_H)
        pygame.draw.rect(surf, accent, filled, border_radius=3)
        pygame.draw.circle(surf, accent, (self._hx(), self._track.centery), self.HANDLE_R)
        pygame.draw.circle(surf, BLACK,  (self._hx(), self._track.centery), self.HANDLE_R, 2)
        surf.blit(lf.render(self.label, True, BLACK), (self.x, self.y))
        vs = lf.render(self.fmt.format(self.value), True, accent)
        surf.blit(vs, (self._track.right+14, self._track.centery - vs.get_height()//2))

# ── shared draw helpers ───────────────────────────────────────────────────────
def _btn(surf, rect, color, label, font, hover=False):
    shade = tuple(min(255, c+25) for c in color) if hover else color
    pygame.draw.rect(surf, shade, rect, border_radius=RADIUS)
    pygame.draw.rect(surf, BLACK, rect, 2,  border_radius=RADIUS)
    surf.blit(font.render(label, True, WHITE),
              font.render(label, True, WHITE).get_rect(center=rect.center))

def _btn2(surf, rect, color, title, subtitle, tf, sf, hover=False):
    """Button with title + subtitle text."""
    shade = tuple(min(255, c+25) for c in color) if hover else color
    pygame.draw.rect(surf, shade, rect, border_radius=RADIUS)
    pygame.draw.rect(surf, BLACK, rect, 2,  border_radius=RADIUS)
    surf.blit(tf.render(title,    True, WHITE),
              tf.render(title,    True, WHITE).get_rect(centerx=rect.centerx, y=rect.y+10))
    surf.blit(sf.render(subtitle, True, (220,220,220)),
              sf.render(subtitle, True, (220,220,220)).get_rect(centerx=rect.centerx, y=rect.y+38))

def _mini_card(surf, rect, accent, kind, data, tf, sf):
    """Small card showing Best/Last info for one slot."""
    pygame.draw.rect(surf, (238, 232, 215), rect, border_radius=10)
    pygame.draw.rect(surf, accent, rect, 2, border_radius=10)

    if data is None:
        msg = sf.render('No model saved yet', True, GREY)
        surf.blit(msg, msg.get_rect(center=rect.center))
        return

    _, cfg = data
    title_surf = tf.render(kind, True, accent)
    surf.blit(title_surf, title_surf.get_rect(centerx=rect.centerx, y=rect.y+8))

    rows = [
        (f"Score: {cfg.get('record','—')}",          f"Games: {cfg.get('n_games','—')}"),
        (f"LR: {cfg.get('lr','—')}",                 f"γ: {cfg.get('gamma','—')}"),
        (f"Batch: {cfg.get('batch_size','—')}",       f"Hidden: {cfg.get('hidden_size','—')}"),
        (f"Food: {cfg.get('reward_eat','—')}",        f"Crash: {cfg.get('reward_collision','—')}"),
        (f"Saved: {cfg.get('saved_at','—')}",        ''),
    ]
    for i, (left, right) in enumerate(rows):
        y = rect.y + 34 + i * 22
        surf.blit(sf.render(left,  True, BLACK), (rect.x+10, y))
        if right:
            rs = sf.render(right, True, BLACK)
            surf.blit(rs, rs.get_rect(right=rect.right-10, y=y))

# ── background snake ──────────────────────────────────────────────────────────
class BgSnake:
    """AI-driven snake drawn translucently behind the main menu."""

    def __init__(self, w, h):
        self.w = w
        self.h = h
        self._model = self._load_model()
        self.reset()

    def _load_model(self):
        from model import LinearQNet
        result = load_slot(BG_SLOT) or load_slot(slot_name(1, 'best'))
        if result is None:
            return None
        state_dict, cfg = result
        m = LinearQNet(STATE_SIZE, cfg.get('hidden_size', HIDDEN_SIZE), ACTION_SIZE)
        m.load_state_dict(state_dict)
        m.eval()
        return m

    def reset(self):
        import random
        self.direction = Direction.RIGHT
        cx = (self.w // 2 // BLOCK_SIZE) * BLOCK_SIZE
        cy = (self.h // 2 // BLOCK_SIZE) * BLOCK_SIZE
        self.head = Point(cx, cy)
        self.snake = [
            self.head,
            Point(cx - BLOCK_SIZE, cy),
            Point(cx - 2 * BLOCK_SIZE, cy),
        ]
        self.frame_iter = 0
        self._place_food()

    def _place_food(self):
        import random
        while True:
            x = random.randint(0, (self.w - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
            y = random.randint(0, (self.h - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
            p = Point(x, y)
            if p not in self.snake:
                self.food = p
                break

    def _is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        if pt.x >= self.w or pt.x < 0 or pt.y >= self.h or pt.y < 0:
            return True
        return pt in self.snake[1:]

    def _get_state(self):
        import numpy as np
        h = self.snake[0]
        pl = Point(h.x - BLOCK_SIZE, h.y)
        pr = Point(h.x + BLOCK_SIZE, h.y)
        pu = Point(h.x, h.y - BLOCK_SIZE)
        pd = Point(h.x, h.y + BLOCK_SIZE)
        dl = self.direction == Direction.LEFT
        dr = self.direction == Direction.RIGHT
        du = self.direction == Direction.UP
        dd = self.direction == Direction.DOWN
        return np.array([
            (dr and self._is_collision(pr)) or (dl and self._is_collision(pl)) or
            (du and self._is_collision(pu)) or (dd and self._is_collision(pd)),
            (du and self._is_collision(pr)) or (dd and self._is_collision(pl)) or
            (dl and self._is_collision(pu)) or (dr and self._is_collision(pd)),
            (dd and self._is_collision(pr)) or (du and self._is_collision(pl)) or
            (dr and self._is_collision(pu)) or (dl and self._is_collision(pd)),
            dl, dr, du, dd,
            self.food.x < h.x, self.food.x > h.x,
            self.food.y < h.y, self.food.y > h.y,
        ], dtype=int)

    def step(self):
        import numpy as np
        self.frame_iter += 1
        if self._model is None:
            import random
            action = [0, 0, 0]
            action[random.randint(0, 2)] = 1
        else:
            state = self._get_state()
            with torch.no_grad():
                pred = self._model(torch.tensor(state, dtype=torch.float))
            action = [0, 0, 0]
            action[torch.argmax(pred).item()] = 1

        cw = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP]
        idx = cw.index(self.direction)
        if np.array_equal(action, [1, 0, 0]):
            self.direction = cw[idx]
        elif np.array_equal(action, [0, 1, 0]):
            self.direction = cw[(idx + 1) % 4]
        else:
            self.direction = cw[(idx - 1) % 4]

        x, y = self.head.x, self.head.y
        if self.direction == Direction.RIGHT: x += BLOCK_SIZE
        elif self.direction == Direction.LEFT: x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN: y += BLOCK_SIZE
        elif self.direction == Direction.UP:   y -= BLOCK_SIZE
        self.head = Point(x, y)
        self.snake.insert(0, self.head)

        if self._is_collision() or self.frame_iter > 100 * len(self.snake):
            self.reset()
            return

        if self.head == self.food:
            self._place_food()
        else:
            self.snake.pop()

    def draw(self, surf):
        overlay = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        inner = BLOCK_SIZE - 6
        for pt in self.snake:
            pygame.draw.rect(overlay, (*SNAKE_DARK,   80), pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE))
            pygame.draw.rect(overlay, (*SNAKE_BRIGHT, 80), pygame.Rect(pt.x + 3, pt.y + 3, inner, inner))
        pygame.draw.rect(overlay, (200, 0, 0, 70), pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE))
        surf.blit(overlay, (0, 0))


# ── info tooltip ──────────────────────────────────────────────────────────────
_INFO_LINES = [
    ('Background Snake', True),
    ('', False),
    ('The snake playing behind the menu is', False),
    ('driven by the model saved as  ★ BG', False),
    ('in the Model Repository.', False),
    ('', False),
    ('It gets smarter as you train — lock', False),
    ('any model as background via', False),
    ('Repository  →  ★ BG button.', False),
]

def _draw_info_tooltip(surf, sf, anchor_rect):
    bf2 = pygame.font.Font(FONT_PATH, 15)
    PAD = 12
    LH  = 20
    TW  = 310
    TH  = PAD * 2 + len(_INFO_LINES) * LH

    tx = anchor_rect.left
    ty = anchor_rect.top - TH - 8
    tx = max(4, min(tx, surf.get_width() - TW - 4))

    panel = pygame.Surface((TW, TH))
    panel.fill((250, 245, 228))
    pygame.draw.rect(panel, GREY, panel.get_rect(), 1, border_radius=8)

    y = PAD
    for text, bold in _INFO_LINES:
        if not text:
            y += LH // 2
            continue
        font  = bf2 if bold else sf
        color = SNAKE_DARK if bold else BLACK
        panel.blit(font.render(text, True, color), (PAD, y))
        y += LH

    surf.blit(panel, (tx, ty))


# ── scoreboard ────────────────────────────────────────────────────────────────
def _draw_scoreboard(surf, bf, sf, cx, y, hover_pos=None):
    scores = _load_scores()
    SW  = 480
    x   = cx - SW // 2
    PCX = cx - 90   # personal col center x
    ACX = cx + 90   # AI col center x

    hdr = bf.render('Scoreboard', True, GREY)
    surf.blit(hdr, hdr.get_rect(centerx=cx, y=y))

    surf.blit(sf.render('Personal Best', True, GREY),
              sf.render('Personal Best', True, GREY).get_rect(centerx=PCX, y=y + 30))
    surf.blit(sf.render('AI Best',       True, GREY),
              sf.render('AI Best',       True, GREY).get_rect(centerx=ACX, y=y + 30))

    pygame.draw.line(surf, (200, 195, 185), (x, y + 52), (x + SW, y + 52), 1)

    ai_rects = {}
    for i, (lvl, name, _) in enumerate(LEVELS):
        ry     = y + 62 + i * 42
        accent = LEVEL_ACCENTS[lvl]
        surf.blit(sf.render(name, True, accent), (x + 12, ry))

        # personal
        sc  = scores.get(str(lvl), 0)
        ptxt = f'★  {sc}' if sc else '★  —'
        pv   = sf.render(ptxt, True, accent)
        surf.blit(pv, pv.get_rect(centerx=PCX, y=ry))

        # AI — clickable when data exists
        ai_data = load_slot(slot_name(lvl, 'best'))
        if ai_data:
            ai_sc  = ai_data[1].get('record', 0)
            atxt   = f'★  {ai_sc}  ›'
            acolor = accent
        else:
            atxt   = '★  —'
            acolor = GREY
        av    = sf.render(atxt, True, acolor)
        ai_r  = pygame.Rect(ACX - 60, ry - 4, 120, 26)
        if ai_data:
            ai_rects[lvl] = ai_r
            if hover_pos and ai_r.collidepoint(hover_pos):
                pygame.draw.rect(surf, accent, ai_r, 1, border_radius=4)
        surf.blit(av, av.get_rect(centerx=ACX, y=ry))

    return ai_rects


# ── screens ───────────────────────────────────────────────────────────────────
def screen_mode_select(clock, tf, bf, sf):
    pygame.display.set_mode((W, H))
    bx      = (W - BTN_W) // 2
    train_r = pygame.Rect(bx, 200, BTN_W, BTN_H)
    play_r  = pygame.Rect(bx, 200 + BTN_H + 14, BTN_W, BTN_H)
    repo_r  = pygame.Rect(bx, 200 + (BTN_H + 14) * 2, BTN_W, BTN_H)
    bg       = BgSnake(W, H)
    tick     = 0
    ai_rects = {}   # populated each frame, used next frame for hit-testing
    info_r   = pygame.Rect(14, H - 44, 28, 28)

    while True:
        m = pygame.mouse.get_pos()
        for e in pygame.event.get():
            if e.type == pygame.QUIT: pygame.quit(); sys.exit()
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if train_r.collidepoint(m): return 'train'
                if play_r.collidepoint(m):  return 'human'
                if repo_r.collidepoint(m):  return 'repo'
                for lvl, r in ai_rects.items():
                    if r.collidepoint(m):
                        screen_cfg_detail(clock, slot_name(lvl, 'best'),
                                          LEVEL_NAMES[lvl] + ' - AI Best',
                                          LEVEL_ACCENTS[lvl], tf, sf)
                        pygame.display.set_mode((W, H))

        tick += 1
        if tick % 2 == 0:   # step snake at ~30 fps
            bg.step()

        s = pygame.display.get_surface()
        s.fill(BEIGE)
        bg.draw(s)
        t = tf.render('OutSlithered', True, SNAKE_DARK)
        s.blit(t, t.get_rect(centerx=W//2, y=55))
        s.blit(sf.render('Choose your mode', True, GREY),
               sf.render('Choose your mode', True, GREY).get_rect(centerx=W//2, y=150))
        _btn(s, train_r, SNAKE_DARK, 'Train',         bf, hover=train_r.collidepoint(m))
        _btn(s, play_r,  BLUE,       'Play',    bf, hover=play_r.collidepoint(m))
        _btn(s, repo_r,  GOLD,       'Model Repository', bf, hover=repo_r.collidepoint(m))
        ai_rects = _draw_scoreboard(s, bf, sf, W//2, 480, m)

        # Info icon (bottom-left)
        pygame.draw.circle(s, GREY,  info_r.center, 14)
        pygame.draw.circle(s, BEIGE, info_r.center, 12)
        pygame.draw.circle(s, GREY,  info_r.center, 12, 2)
        s.blit(sf.render('i', True, GREY), sf.render('i', True, GREY).get_rect(center=info_r.center))
        if info_r.collidepoint(m):
            _draw_info_tooltip(s, sf, info_r)

        pygame.display.flip(); clock.tick(60)


def screen_level_select(clock, mode, tf, bf, sf):
    pygame.display.set_mode((W, H))
    label = 'Train' if mode == 'train' else 'Play'
    title_color = SNAKE_DARK if mode == 'train' else BLUE
    lvl_rects = [pygame.Rect((W-LVL_W)//2, 160+i*(LVL_H+16), LVL_W, LVL_H) for i in range(3)]
    back_r    = pygame.Rect(20, H-60, 110, 40)

    while True:
        m = pygame.mouse.get_pos()
        for e in pygame.event.get():
            if e.type == pygame.QUIT: pygame.quit(); sys.exit()
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                for i, r in enumerate(lvl_rects):
                    if r.collidepoint(m): return LEVELS[i][0]
                if back_r.collidepoint(m): return None

        s = pygame.display.get_surface()
        s.fill(BEIGE)
        t = tf.render(label, True, title_color)
        s.blit(t, t.get_rect(centerx=W//2, y=50))
        s.blit(sf.render('Select difficulty', True, GREY),
               sf.render('Select difficulty', True, GREY).get_rect(centerx=W//2, y=110))
        for i, (lvl_num, ln, ld) in enumerate(LEVELS):
            _btn2(s, lvl_rects[i], LEVEL_ACCENTS[lvl_num], ln, ld, bf, sf, hover=lvl_rects[i].collidepoint(m))
        _btn(s, back_r, GREY, '← Back', sf, hover=back_r.collidepoint(m))
        pygame.display.flip(); clock.tick(60)


def screen_hyperparams(clock, tf, sf):
    pygame.display.set_mode((HP_W, HP_H))
    TX, TW = 260, 420
    training_sliders = [
        Slider('Learning Rate',     TX,  80, TW, 0.0001, 0.01,  LEARNING_RATE,   fmt='{:.4f}'),
        Slider('Gamma',             TX, 150, TW, 0.5,    0.99,  GAMMA,           fmt='{:.2f}'),
        Slider('Epsilon Start',     TX, 220, TW, 10,     300,   EPSILON_START,   integer=True),
        Slider('Epsilon Ceiling',   TX, 290, TW, 50,     500,   EPSILON_CEILING, integer=True),
        Slider('Batch Size',        TX, 360, TW, 100,    5000,  BATCH_SIZE,      integer=True),
        Slider('Hidden Layer Size', TX, 430, TW, 64,     1024,  HIDDEN_SIZE,     integer=True),
    ]
    reward_sliders = [
        Slider('Food Reward',       TX, 530, TW, 1,    50,  REWARD_EAT,       integer=True),
        Slider('Crash Penalty',     TX, 600, TW, -100, -1,  REWARD_COLLISION, integer=True),
    ]
    all_sliders = training_sliders + reward_sliders
    start_r = pygame.Rect(HP_W-200, HP_H-55, 180, 42)
    reset_r = pygame.Rect(20,       HP_H-55, 200, 42)
    back_r  = pygame.Rect(HP_W//2-55, HP_H-55, 110, 42)
    lf = pygame.font.Font(FONT_PATH, 17)
    sf2 = pygame.font.Font(FONT_PATH, 14)

    while True:
        m = pygame.mouse.get_pos()
        for e in pygame.event.get():
            if e.type == pygame.QUIT: pygame.quit(); sys.exit()
            for sl in all_sliders: sl.handle_event(e)
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if reset_r.collidepoint(m):
                    for sl in all_sliders: sl.reset()
                if back_r.collidepoint(m):  return None
                if start_r.collidepoint(m): return {sl.label: sl.value for sl in all_sliders}

        s = pygame.display.get_surface()
        s.fill(BEIGE)
        t = tf.render('Hyperparameters', True, SNAKE_DARK)
        s.blit(t, t.get_rect(centerx=HP_W//2, y=16))
        for sl in training_sliders: sl.draw(s, lf, SNAKE_DARK)


        pygame.draw.line(s, (180, 175, 160), (20, 495), (HP_W-20, 495), 1)
        lbl = sf2.render('Reward System', True, OBSTACLE_COLOR)
        s.blit(lbl, lbl.get_rect(centerx=HP_W//2, y=500))

        for sl in reward_sliders: sl.draw(s, lf, OBSTACLE_COLOR)
        _btn(s, reset_r, OBSTACLE_COLOR, '↺  Reset Defaults', lf, hover=reset_r.collidepoint(m))
        _btn(s, back_r,  GREY,           '← Back',            lf, hover=back_r.collidepoint(m))
        _btn(s, start_r, SNAKE_DARK,     'Start Training →',  lf, hover=start_r.collidepoint(m))
        pygame.display.flip(); clock.tick(60)


def screen_repository(clock, tf, bf, sf):
    pygame.display.set_mode((RW, RH))

    # Card geometry
    CARD_W, CARD_H = 330, 150
    CARD_GAP       = 20
    CARD_X_BEST    = (RW - 2 * CARD_W - CARD_GAP) // 2
    CARD_X_LAST    = CARD_X_BEST + CARD_W + CARD_GAP
    BTN_W2, BTN_H2 = 148, 30
    back_r = pygame.Rect(20, RH-50, 110, 36)

    # Pre-load all 6 slots
    def _data(level, kind):
        return load_slot(slot_name(level, kind))

    small_font = pygame.font.Font(FONT_PATH, 13)
    label_font = pygame.font.Font(FONT_PATH, 15)

    SECTION_H  = CARD_H + 40
    BTN_W3     = 96
    BTN_GAP    = 5
    BTN_PAIR_W = BTN_W3 * 3 + BTN_GAP * 2
    BTN_OFF    = (CARD_W - BTN_PAIR_W) // 2
    sections = {}
    for i, lvl in enumerate([1, 2, 3]):
        y0 = 105 + i * (SECTION_H + 22)
        card_y = y0 + 28
        btn_y  = card_y + CARD_H + 6
        def _bx(cx, n, _gap=BTN_GAP, _w=BTN_W3, _off=BTN_OFF):
            return cx + _off + n * (_w + _gap)
        sections[lvl] = {
            'label_y':    y0,
            'best_card':  pygame.Rect(CARD_X_BEST, card_y, CARD_W, CARD_H),
            'last_card':  pygame.Rect(CARD_X_LAST, card_y, CARD_W, CARD_H),
            'best_watch': pygame.Rect(_bx(CARD_X_BEST, 0), btn_y, BTN_W3, BTN_H2),
            'best_cfg':   pygame.Rect(_bx(CARD_X_BEST, 1), btn_y, BTN_W3, BTN_H2),
            'best_bg':    pygame.Rect(_bx(CARD_X_BEST, 2), btn_y, BTN_W3, BTN_H2),
            'last_watch': pygame.Rect(_bx(CARD_X_LAST, 0), btn_y, BTN_W3, BTN_H2),
            'last_cfg':   pygame.Rect(_bx(CARD_X_LAST, 1), btn_y, BTN_W3, BTN_H2),
            'last_bg':    pygame.Rect(_bx(CARD_X_LAST, 2), btn_y, BTN_W3, BTN_H2),
        }

    while True:
        data      = {(lvl, k): _data(lvl, k) for lvl in [1,2,3] for k in ['best','last']}
        bg_data   = load_slot(BG_SLOT)
        bg_source = bg_data[1].get('source_slot') if bg_data else None
        m = pygame.mouse.get_pos()

        for e in pygame.event.get():
            if e.type == pygame.QUIT: pygame.quit(); sys.exit()
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if back_r.collidepoint(m): return
                for lvl, sec in sections.items():
                    if data[(lvl,'best')] and sec['best_watch'].collidepoint(m):
                        pygame.quit(); _watch(slot_name(lvl,'best')); return
                    if data[(lvl,'best')] and sec['best_cfg'].collidepoint(m):
                        screen_cfg_detail(clock, slot_name(lvl,'best'), LEVEL_NAMES[lvl]+' — Best', LEVEL_ACCENTS[lvl], tf, sf)
                        pygame.display.set_mode((RW, RH))
                    if data[(lvl,'best')] and sec['best_bg'].collidepoint(m):
                        copy_slot(slot_name(lvl,'best'), BG_SLOT, {'source_slot': slot_name(lvl,'best')})
                    if data[(lvl,'last')] and sec['last_watch'].collidepoint(m):
                        pygame.quit(); _watch(slot_name(lvl,'last')); return
                    if data[(lvl,'last')] and sec['last_cfg'].collidepoint(m):
                        screen_cfg_detail(clock, slot_name(lvl,'last'), LEVEL_NAMES[lvl]+' — Last', LEVEL_ACCENTS[lvl], tf, sf)
                        pygame.display.set_mode((RW, RH))
                    if data[(lvl,'last')] and sec['last_bg'].collidepoint(m):
                        copy_slot(slot_name(lvl,'last'), BG_SLOT, {'source_slot': slot_name(lvl,'last')})

        s = pygame.display.get_surface()
        s.fill(BEIGE)

        title = tf.render('Model Repository', True, GOLD)
        s.blit(title, title.get_rect(centerx=RW//2, y=18))

        bh = bf.render('BEST', True, GREY)
        lh = bf.render('LAST', True, GREY)
        s.blit(bh, bh.get_rect(centerx=CARD_X_BEST + CARD_W//2, y=78))
        s.blit(lh, lh.get_rect(centerx=CARD_X_LAST + CARD_W//2, y=78))

        for lvl, sec in sections.items():
            accent = LEVEL_ACCENTS[lvl]
            lbl = label_font.render(LEVEL_NAMES[lvl], True, accent)
            s.blit(lbl, (10, sec['label_y']))
            pygame.draw.line(s, accent, (10, sec['label_y']+20), (RW-10, sec['label_y']+20), 1)

            _mini_card(s, sec['best_card'], accent, 'BEST', data[(lvl,'best')], label_font, small_font)
            _mini_card(s, sec['last_card'], accent, 'LAST', data[(lvl,'last')], label_font, small_font)

            # BG badge on the active background card
            for d_key, card_r in [('best', sec['best_card']), ('last', sec['last_card'])]:
                if slot_name(lvl, d_key) == bg_source:
                    badge = small_font.render('★ BG', True, BG_CLR)
                    s.blit(badge, badge.get_rect(right=card_r.right - 6, y=card_r.y + 4))

            for d_key, watch_r, cfg_r, bg_r in [
                ('best', sec['best_watch'], sec['best_cfg'], sec['best_bg']),
                ('last', sec['last_watch'], sec['last_cfg'], sec['last_bg']),
            ]:
                has    = data[(lvl, d_key)] is not None
                is_bg  = has and (slot_name(lvl, d_key) == bg_source)
                bc     = accent if has else GREY
                bgc    = BG_CLR if is_bg else (bc if has else GREY)
                _btn(s, watch_r, bc,  '▶  Watch',  small_font, hover=has and watch_r.collidepoint(m))
                _btn(s, cfg_r,   bc,  '⚙  Config', small_font, hover=has and cfg_r.collidepoint(m))
                _btn(s, bg_r,    bgc, '★  BG',     small_font, hover=has and bg_r.collidepoint(m))

        _btn(s, back_r, GREY, '← Back', sf, hover=back_r.collidepoint(m))
        pygame.display.flip()
        clock.tick(60)


def screen_cfg_detail(clock, slot, title_label, accent, tf, sf):
    CW, CH = W, H
    pygame.display.set_mode((CW, CH))
    result = load_slot(slot)
    if result is None:
        return
    _, cfg = result

    rows = [
        ('Record Score',    str(cfg.get('record', '—'))),
        ('Games Played',    str(cfg.get('n_games', '—'))),
        ('Level',           str(cfg.get('level', '—'))),
        ('Saved',           cfg.get('saved_at', '—')),
        None,
        ('Learning Rate',   str(cfg.get('lr', '—'))),
        ('Gamma',           str(cfg.get('gamma', '—'))),
        ('Epsilon Start',   str(cfg.get('epsilon_start', '—'))),
        ('Epsilon Ceiling', str(cfg.get('epsilon_ceiling', '—'))),
        ('Batch Size',      str(cfg.get('batch_size', '—'))),
        ('Hidden Size',     str(cfg.get('hidden_size', '—'))),
        None,
        ('Food Reward',     str(cfg.get('reward_eat', '—'))),
        ('Crash Penalty',   str(cfg.get('reward_collision', '—'))),
    ]

    # 500-px panel centred in the window
    PW  = 500
    PX  = (CW - PW) // 2
    PRX = PX + PW

    back_r  = pygame.Rect(20,       CH - 52, 110, 38)
    watch_r = pygame.Rect(CW - 200, CH - 52, 180, 38)
    rf = pygame.font.Font(FONT_PATH, 17)

    while True:
        m = pygame.mouse.get_pos()
        for e in pygame.event.get():
            if e.type == pygame.QUIT: pygame.quit(); sys.exit()
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if back_r.collidepoint(m): return
                if watch_r.collidepoint(m):
                    pygame.quit(); _watch(slot); return

        s = pygame.display.get_surface()
        s.fill(BEIGE)
        t = tf.render(title_label, True, accent)
        s.blit(t, t.get_rect(centerx=CW // 2, y=28))

        y = 100
        for row in rows:
            if row is None:
                pygame.draw.line(s, (200, 195, 185), (PX, y + 8), (PRX, y + 8), 1)
                y += 22
                continue
            lbl, val = row
            s.blit(rf.render(lbl, True, GREY), (PX, y))
            vs = rf.render(val, True, BLACK)
            s.blit(vs, vs.get_rect(right=PRX, y=y))
            y += 36

        _btn(s, back_r,  GREY,  '← Back',  sf, hover=back_r.collidepoint(m))
        _btn(s, watch_r, accent, '▶  Watch', sf, hover=watch_r.collidepoint(m))
        pygame.display.flip()
        clock.tick(60)


# ── watch mode (one game, stops on crash) ─────────────────────────────────────
def _watch(slot):
    from model import LinearQNet
    from game import SnakeGameAI
    from constants import BLOCK_SIZE, Direction, Point
    import numpy as np

    result = load_slot(slot)
    if result is None:
        run_menu(); return
    state_dict, cfg = result

    level       = cfg.get('level', 1)
    hidden_size = cfg.get('hidden_size', HIDDEN_SIZE)

    model = LinearQNet(STATE_SIZE, hidden_size, ACTION_SIZE)
    model.load_state_dict(state_dict)
    model.eval()

    pygame.init()
    game  = SnakeGameAI(level=level)
    label = slot.replace('_', ' ').title()
    pygame.display.set_caption(f'Watching: {label}  (record {cfg.get("record","?")})')

    score = 0
    while True:
        head = game.snake[0]
        pl = Point(head.x - BLOCK_SIZE, head.y)
        pr = Point(head.x + BLOCK_SIZE, head.y)
        pu = Point(head.x, head.y - BLOCK_SIZE)
        pd = Point(head.x, head.y + BLOCK_SIZE)
        dl = game.direction == Direction.LEFT
        dr = game.direction == Direction.RIGHT
        du = game.direction == Direction.UP
        dd = game.direction == Direction.DOWN
        state = numpy_state(game, pl, pr, pu, pd, dl, dr, du, dd)

        with torch.no_grad():
            pred = model(torch.tensor(state, dtype=torch.float))
        action = [0, 0, 0]
        action[torch.argmax(pred).item()] = 1

        _, done, score = game.play_step(action)

        if game.exit_requested:
            pygame.quit(); run_menu(); return

        if done:
            break

    # ── game-over overlay with buttons ───────────────────────────────────────
    gof  = pygame.font.Font(FONT_PATH, 40)
    smf  = pygame.font.Font(FONT_PATH, 22)
    btnf = pygame.font.Font(FONT_PATH, 18)
    surf = pygame.display.get_surface()
    cx, cy = game.w // 2, game.h // 2

    menu_r = pygame.Rect(cx - 175, cy + 55, 160, 46)
    quit_r = pygame.Rect(cx +  15, cy + 55, 160, 46)

    while True:
        m = pygame.mouse.get_pos()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); run_menu(); return
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if menu_r.collidepoint(m):
                    pygame.quit(); run_menu(); return
                if quit_r.collidepoint(m):
                    pygame.quit(); sys.exit()

        overlay = pygame.Surface((game.w, game.h), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 160))
        surf.blit(overlay, (0, 0))

        for text, y in [
            (gof.render('Game Over!',             True, (255, 80, 80)), cy - 50),
            (smf.render(f'Final Score: {score}',  True, WHITE),         cy + 5),
        ]:
            surf.blit(text, text.get_rect(center=(cx, y)))

        _btn(surf, menu_r, SNAKE_DARK,    '← Main Menu',  btnf, hover=menu_r.collidepoint(m))
        _btn(surf, quit_r, (160, 50, 50), 'Quit',         btnf, hover=quit_r.collidepoint(m))
        pygame.display.flip()


def numpy_state(game, pl, pr, pu, pd, dl, dr, du, dd):
    import numpy as np
    return np.array([
        (dr and game.is_collision(pr)) or (dl and game.is_collision(pl)) or
        (du and game.is_collision(pu)) or (dd and game.is_collision(pd)),
        (du and game.is_collision(pr)) or (dd and game.is_collision(pl)) or
        (dl and game.is_collision(pu)) or (dr and game.is_collision(pd)),
        (dd and game.is_collision(pr)) or (du and game.is_collision(pl)) or
        (dr and game.is_collision(pu)) or (dl and game.is_collision(pd)),
        dl, dr, du, dd,
        game.food.x < game.head.x, game.food.x > game.head.x,
        game.food.y < game.head.y, game.food.y > game.head.y,
    ], dtype=int)


# ── human game ────────────────────────────────────────────────────────────────
def run_human(level):
    from snake_game_human import SnakeGame
    pygame.init()
    game = SnakeGame(level=level)

    while True:
        game_over, score = game.play_step()

        if game.exit_requested:
            pygame.quit(); run_menu(); return

        if not game_over:
            continue

        _save_score(level, score)

        # ── game-over screen ─────────────────────────────────────────────────
        screen = pygame.display.get_surface()
        gof  = pygame.font.Font(FONT_PATH, 40)
        smf  = pygame.font.Font(FONT_PATH, 22)
        btnf = pygame.font.Font(FONT_PATH, 18)
        cx, cy = game.w // 2, game.h // 2

        restart_r = pygame.Rect(cx - 185, cy + 55, 160, 46)
        menu_r    = pygame.Rect(cx +  25, cy + 55, 160, 46)

        choosing = True
        while choosing:
            m = pygame.mouse.get_pos()
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    pygame.quit(); sys.exit()
                if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                    if restart_r.collidepoint(m):
                        game.reset(); choosing = False
                    if menu_r.collidepoint(m):
                        pygame.quit(); run_menu(); return

            screen.fill(BEIGE)
            for surf, y in [
                (gof.render('Game Over!',            True, (180, 0, 0)), cy - 50),
                (smf.render(f'Score: {score}',       True, BLACK),       cy + 5),
            ]:
                screen.blit(surf, surf.get_rect(center=(cx, y)))

            _btn(screen, restart_r, SNAKE_DARK,    '↺  Play Again', btnf, hover=restart_r.collidepoint(m))
            _btn(screen, menu_r,    (160, 50, 50), '← Main Menu',  btnf, hover=menu_r.collidepoint(m))
            pygame.display.flip()


# ── entry point ───────────────────────────────────────────────────────────────
def run_menu():
    pygame.init()
    pygame.display.set_mode((W, H))
    pygame.display.set_caption('OutSlithered')
    clock = pygame.time.Clock()
    tf = pygame.font.Font(FONT_PATH, 52)
    bf = pygame.font.Font(FONT_PATH, 24)
    sf = pygame.font.Font(FONT_PATH, 15)

    while True:
        mode = screen_mode_select(clock, tf, bf, sf)

        if mode == 'repo':
            screen_repository(clock, tf, bf, sf)
            continue

        level = screen_level_select(clock, mode, tf, bf, sf)
        if level is None:
            continue

        if mode == 'train':
            params = screen_hyperparams(clock, tf, sf)
            if params is None:
                continue
            pygame.quit()
            from train import train
            train(
                level=level,
                lr=params['Learning Rate'],
                gamma=params['Gamma'],
                epsilon_start=params['Epsilon Start'],
                epsilon_ceiling=params['Epsilon Ceiling'],
                batch_size=params['Batch Size'],
                hidden_size=params['Hidden Layer Size'],
                reward_eat=params['Food Reward'],
                reward_collision=params['Crash Penalty'],
            )
            run_menu()
            return
        else:
            pygame.quit()
            run_human(level=level)
            return


if __name__ == '__main__':
    run_menu()
