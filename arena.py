"""Spectator arena. Qwen thinks on one worker thread; the window stays at 30 fps."""

from concurrent.futures import ThreadPoolExecutor
import math
import random
import textwrap
import pygame as pg
from rooms import ROOMS, DIRS, ACTIONS
from lilbud2 import LANES, ABOUT

W, H = 1600, 900
INK = (12, 24, 22)
NIGHT = (18, 36, 32)
PANEL = (24, 46, 41)
MOSS = (64, 96, 74)
MOSS2 = (58, 88, 68)
WHITE = (246, 241, 220)
DIM = (150, 184, 170)
GOLD = (255, 204, 102)
RED = (255, 112, 98)
GREEN = (120, 230, 160)
LANE_COLORS = [(255, 204, 102), (128, 200, 255), (134, 235, 188), (232, 140, 255)]
CELL = 40
fonts = {}


def font(size):
    if size not in fonts:
        fonts[size] = pg.font.Font(None, size)
    return fonts[size]


def text(s, x, y, t, size=20, c=WHITE, anchor="topleft"):
    img = font(size).render(str(t), True, c)
    s.blit(img, img.get_rect(**{anchor: (x, y)}))
    return img.get_width()


def lighten(c, k):
    return tuple(min(255, int(v + (255 - v) * k)) for v in c)


def shade(c, k):
    return tuple(int(v * k) for v in c)


# ---------------------------------------------------------------- tiles
def tree(s, u, v, rng):
    r = CELL // 2
    pg.draw.circle(s, (14, 40, 30), (u + 2, v + 5), r)
    for dx, dy, rr, col in (
        (0, 0, r - 1, (32, 86, 60)),
        (-4, -4, r - 7, (44, 110, 74)),
        (-7, -8, r - 13, (70, 140, 92)),
    ):
        pg.draw.circle(s, col, (u + dx + rng.randint(-1, 1), v + dy + rng.randint(-1, 1)), max(3, rr))


def background(room):
    """Static layer: floor, trees, glass. Rendered once per room."""
    s = pg.Surface((9 * CELL, 9 * CELL), pg.SRCALPHA)
    rng = random.Random(room.index * 31 + len(room.walls))
    s.fill(NIGHT)
    for y in range(9):
        for x in range(9):
            u, v = x * CELL, y * CELL
            if (x, y) not in room.walls:
                pg.draw.rect(s, MOSS if (x + y) % 2 else MOSS2, (u + 1, v + 1, CELL - 2, CELL - 2), border_radius=6)
                for _ in range(3):
                    pg.draw.circle(s, (92, 124, 96), (u + rng.randint(6, 34), v + rng.randint(6, 34)), 1)
    for y in range(9):
        for x in range(9):
            if (x, y) in room.walls:
                tree(s, x * CELL + CELL // 2, y * CELL + CELL // 2, rng)
    for x, y in room.glass:
        u, v = x * CELL, y * CELL
        pane = pg.Surface((CELL - 4, CELL - 8), pg.SRCALPHA)
        pane.fill((150, 230, 240, 110))
        s.blit(pane, (u + 2, v + 4))
        pg.draw.rect(s, (200, 250, 255), (u + 2, v + 4, CELL - 4, CELL - 8), 2, border_radius=3)
        pg.draw.line(s, (240, 255, 255), (u + 8, v + 30), (u + 18, v + 10), 3)
    return s


def item(s, u, v, name, t, room=None):
    bob = math.sin(t / 300 + u * 0.1) * 2
    v = int(v + bob)
    if name == "apple":
        pg.draw.circle(s, (200, 40, 50), (u - 5, v + 2), 10)
        pg.draw.circle(s, (225, 55, 60), (u + 5, v + 2), 10)
        pg.draw.circle(s, (255, 190, 180), (u - 7, v - 2), 3)
        pg.draw.line(s, (90, 60, 30), (u, v - 7), (u + 2, v - 13), 3)
        pg.draw.ellipse(s, (110, 210, 120), (u + 2, v - 16, 11, 6))
    elif "mushroom" in name:
        cap = {"red": (230, 70, 70), "blue": (90, 150, 255)}.get(name.split()[0], (170, 80, 220))
        pg.draw.rect(s, (240, 232, 210), (u - 5, v - 1, 10, 13), border_radius=4)
        pg.draw.ellipse(s, cap, (u - 15, v - 13, 30, 18))
        for dx, dy in ((-7, -6), (1, -9), (7, -5), (-1, -3)):
            pg.draw.circle(s, WHITE, (u + dx, v + dy), 2)
    elif name == "key":
        pg.draw.circle(s, GOLD, (u - 7, v), 7, 3)
        pg.draw.rect(s, GOLD, (u - 1, v - 2, 15, 4))
        pg.draw.rect(s, GOLD, (u + 8, v, 3, 7))
        pg.draw.rect(s, GOLD, (u + 3, v, 3, 5))
    elif name == "gate":
        unlocked = room is not None and room.key
        pg.draw.rect(s, (110, 70, 40), (u - 16, v - 18, 32, 36), border_radius=5)
        for k in (-8, 0, 8):
            pg.draw.line(s, (80, 50, 28), (u + k, v - 16), (u + k, v + 16), 2)
        pg.draw.rect(s, GOLD if unlocked else (190, 190, 190), (u - 5, v - 3, 10, 9), border_radius=2)
        if not unlocked:
            pg.draw.arc(s, (190, 190, 190), (u - 5, v - 10, 10, 12), 0, math.pi, 2)
        else:
            pg.draw.rect(s, GOLD, (u - 18, v - 20, 36, 40), 2, border_radius=6)


def bud(s, u, v, angle, color, mood, t):
    """The creature. angle in radians, 0 = facing north."""
    fx, fy = math.sin(angle), -math.cos(angle)
    pg.draw.ellipse(s, (8, 20, 16), (u - 15, v + 10, 30, 9))
    for side in (-1, 1):
        px, py = -fy * side, fx * side
        pg.draw.circle(s, shade(color, 0.7), (int(u + px * 9 - fx * 2), int(v + py * 9 + 10)), 5)
    pg.draw.circle(s, shade(color, 0.75), (u, v + 2), 16)
    pg.draw.circle(s, color, (u, v), 16)
    pg.draw.circle(s, lighten(color, 0.45), (int(u - 5), int(v - 6)), 5)
    for side in (-1, 1):
        ex = u + fx * 7 + (-fy) * side * 6
        ey = v + fy * 7 + fx * side * 6
        if mood == "lose":
            for d in (-1, 1):
                pg.draw.line(s, INK, (ex - 3, ey - 3 * d), (ex + 3, ey + 3 * d), 2)
        else:
            pg.draw.circle(s, WHITE, (int(ex), int(ey)), 4)
            pg.draw.circle(s, INK, (int(ex + fx * 1.5), int(ey + fy * 1.5)), 2)
    if mood == "win":
        hx, hy = u, v - 18
        pg.draw.polygon(s, GOLD, [(hx - 7, hy + 4), (hx + 7, hy + 4), (hx, hy - 10)])
        pg.draw.circle(s, RED, (hx, hy - 11), 3)


def bolt(s, u, v, c, t):
    k = 1 + 0.15 * math.sin(t / 120)
    pts = [(0, -14), (6, -2), (1, -2), (5, 12), (-6, -1), (-1, -1), (-4, -14)]
    pg.draw.polygon(s, c, [(u + x * k, v + y * k) for x, y in pts])
    pg.draw.polygon(s, INK, [(u + x * k, v + y * k) for x, y in pts], 2)


# ---------------------------------------------------------------- spectator
class Arena:
    def __init__(self, game):
        self.game = game
        self.backs = {}
        self.prev = [None] * 4
        self.moved = 0
        self.popups = []
        self.sparks = []
        self.seen_events = [0] * 4
        self.shake = [0] * 4
        self.split_flash = 0
        self.card = None
        self.card_until = 0
        self.champion = None

    def board_xy(self, lane, p):
        x0 = 16 + lane * 396 + 12
        return x0 + p[0] * CELL + CELL // 2, 178 + p[1] * CELL + CELL // 2

    def snapshot(self):
        self.prev = [(r.pos, r.heading) for r in self.game.rooms]
        self.seen_events = [len(r.events) for r in self.game.rooms]

    def after_tick(self, now):
        self.moved = now
        for i, r in enumerate(self.game.rooms):
            for kind, label, points, pos in r.events[self.seen_events[i] :]:
                u, v = self.board_xy(i, pos)
                col = {"win": GREEN, "key": GOLD, "lose": RED, "bump": RED, "time": DIM}[kind]
                tag = label + (f"  {points:+d}" if points else "")
                self.popups.append(dict(x=u, y=v - 20, text=tag, c=col, born=now, big=kind in ("win", "lose")))
                if kind == "bump":
                    self.shake[i] = now
                if kind in ("win", "key", "lose"):
                    for _ in range(26 if kind == "win" else 14):
                        a = random.random() * math.tau
                        sp = random.uniform(1.5, 5)
                        self.sparks.append(
                            [u, v, math.cos(a) * sp, math.sin(a) * sp - 2, now, col if kind != "win" else random.choice((GOLD, GREEN, WHITE, LANE_COLORS[i]))]
                        )
        if self.game.split and self.game.split.get("flash") is None:
            self.game.split["flash"] = now
            self.split_flash = now

    # -------------------------------------------------- frame
    def draw(self, s, now, status):
        g = self.game
        s.fill(INK)
        text(s, 24, 14, "LilBud 2", 62, GREEN)
        text(s, 234, 22, "FOREST TRIALS", 30, WHITE)
        text(s, 234, 52, f"{g.minds.label}   /   frozen weights, no training", 20, DIM)
        text(s, 234, 74, status, 18, GOLD if "YOUR" in status else DIM)
        room = ROOMS[g.room]
        text(s, 800, 16, f"ROOM {g.room + 1} / {len(ROOMS)}   {room['name'].upper()}", 40, GOLD, "midtop")
        for k in range(len(ROOMS)):
            c = GOLD if k == g.room else GREEN if k < g.room else (60, 90, 80)
            pg.draw.circle(s, c, (800 - 60 + k * 30, 66), 8 if k == g.room else 6)
        text(s, 800, 80, f"MATCH {g.match + 1}", 18, DIM, "midtop")
        # live leaderboard of the match
        totals = self.match_totals(live=True)
        order = sorted(range(4), key=lambda i: -totals[i])
        x = 1080
        for rank, i in enumerate(order):
            pg.draw.rect(s, PANEL, (x, 14 + rank * 21, 500, 19), border_radius=6)
            text(s, x + 8, 15 + rank * 21, f"{rank + 1}.", 20, LANE_COLORS[i])
            text(s, x + 34, 15 + rank * 21, self.lane_name(i), 20, LANE_COLORS[i])
            text(s, x + 490, 15 + rank * 21, f"{totals[i]:+d}", 20, WHITE, "topright")
        for i in range(4):
            self.lane(s, i, now)
        # goal strip
        pg.draw.rect(s, PANEL, (16, 852, 1568, 40), border_radius=10)
        text(s, 30, 862, "GOAL", 22, GOLD)
        text(s, 96, 860, room["goal"], 26, WHITE)
        self.effects(s, now)
        if self.split_flash and now - self.split_flash < 2200:
            a, b = g.split["actions"]
            msg = f"THE IMAGINERS DISAGREE!   intact: {a.upper()}   relay off: {b.upper()}"
            self.banner(s, msg, (232, 140, 255), now - self.split_flash, 2200, y=420)
        if self.card and now < self.card_until:
            self.room_card(s, now)
        if self.champion and now < self.card_until:
            self.champion_card(s, now)

    def lane_name(self, i):
        return "YOU" if i == 0 and self.game.player else LANES[i]

    def match_totals(self, live=False):
        g = self.game
        t = [0] * 4
        for e in g.board:
            if e["match"] == g.match:
                for i, x in enumerate(e["lanes"]):
                    t[i] += x["score"]
        if live and not self.card:
            for i, r in enumerate(g.rooms):
                t[i] += r.score
        return t

    def lane(self, s, i, now):
        g = self.game
        r = g.rooms[i]
        col = LANE_COLORS[i]
        x0, y0 = 16 + i * 396, 108
        pg.draw.rect(s, PANEL, (x0, y0, 384, 738), border_radius=16)
        pg.draw.rect(s, shade(col, 0.6), (x0, y0, 384, 738), 2, border_radius=16)
        wide = text(s, x0 + 14, y0 + 10, self.lane_name(i), 31, col)
        if g.split and i in (2, 3):
            cx = x0 + 26 + wide
            pg.draw.rect(s, (60, 30, 70), (cx, y0 + 10, 118, 26), border_radius=8)
            bolt(s, cx + 14, y0 + 23, (232, 140, 255), now)
            text(s, cx + 30, y0 + 15, f"SPLIT @ {g.split['move']}", 19, WHITE)
        about = "arrow keys: up forward, left/right turn, down wait" if i == 0 and g.player else ABOUT[i]
        text(s, x0 + 14, y0 + 40, about, 17, DIM)
        text(s, x0 + 370, y0 + 8, f"{r.score:+d}", 36, WHITE, "topright")
        # board
        key = (g.match, g.room, i)
        if key not in self.backs:
            self.backs = {k: v for k, v in self.backs.items() if k[:2] == key[:2]}
            self.backs[key] = background(r)
        bx, by = x0 + 12, 178
        if now - self.shake[i] < 260:
            bx += int(math.sin((now - self.shake[i]) / 18) * 5)
        s.blit(self.backs[key], (bx, by))
        for k, p in enumerate(r.trail[-14:-1]):
            pg.draw.circle(s, shade(col, 0.55 + 0.03 * k), (bx + p[0] * CELL + 20, by + p[1] * CELL + 20), 3)
        for p, name in r.items.items():
            item(s, bx + p[0] * CELL + 20, by + p[1] * CELL + 22, name, now)
        if hasattr(r, "gate") and not (r.done and r.win):
            item(s, bx + r.gate[0] * CELL + 20, by + r.gate[1] * CELL + 20, "gate", now, r)
        if g.split and i in (2, 3):
            sp = g.split["pos"]
            bolt(s, bx + sp[0] * CELL + 30, by + sp[1] * CELL + 10, (232, 140, 255), now)
        # creature, animated between ticks
        t = min(1, (now - self.moved) / 280)
        t = 0.5 - 0.5 * math.cos(math.pi * t)
        pos, head = r.pos, r.heading
        if self.prev[i]:
            (px, py), ph = self.prev[i]
            if abs(px - pos[0]) + abs(py - pos[1]) > 1:
                px, py = pos
            pos = (px + (pos[0] - px) * t, py + (pos[1] - py) * t)
            turn = (head - ph + 2) % 4 - 2
            head = ph + turn * t
        mood = "win" if r.done and r.win else "lose" if r.done and not r.win else ""
        hop = abs(math.sin(now / 160)) * 6 if mood == "win" else math.sin(now / 280) * 1.5
        bud(s, int(bx + pos[0] * CELL + 20), int(by + pos[1] * CELL + 20 - hop), head * math.pi / 2, col, mood, now)
        # decision panel
        last = g.last[i]
        y = 548
        text(s, x0 + 14, y + 6, "MOVE", 20, col)
        act = last.get("action", "ready")
        text(s, x0 + 72, y - 2, act.upper(), 40, WHITE)
        if last.get("tie"):
            text(s, x0 + 250, y + 8, "TIE", 18, GOLD)
        text(s, x0 + 370, y + 6, f"{r.limit - r.steps} moves left", 19, DIM, "topright")
        self.prefs(s, i, x0, y + 42)
        y = 700
        seen = last.get("view") or r.observe()["scene"]
        for k, line in enumerate(textwrap.wrap("SEES  " + seen, 46)[:3]):
            text(s, x0 + 14, y + k * 18, line, 18, WHITE if k else DIM)
        fb = r.feedback
        text(s, x0 + 14, y + 60, "RESULT  " + fb, 18, GREEN if r.win else RED if "bump" in fb or "bad" in fb else DIM)
        if last.get("top") and last.get("kind") in ("say", "imagine"):
            text(s, x0 + 14, y + 80, f"first-token instinct  {last['top']!r}", 17, DIM)
        if r.index == 4:
            text(s, x0 + 14, y + 100, f"mushrooms  {r.good} good / {r.picks} eaten", 18, GOLD)
        elif r.index == 2:
            text(s, x0 + 14, y + 100, "carrying the key" if r.key else "no key yet", 18, GOLD if r.key else DIM)
        # moves-left bar
        frac = 1 - r.steps / r.limit
        pg.draw.rect(s, (40, 66, 58), (x0 + 14, 826, 356, 8), border_radius=4)
        pg.draw.rect(s, col, (x0 + 14, 826, int(356 * frac), 8), border_radius=4)

    def prefs(self, s, i, x0, y):
        last = self.game.last[i]
        scores = last.get("scores")
        if not scores:
            msg = {"reflex": "no doubts: follows the map", "player": "your call"}.get(last.get("kind"), "")
            if self.game.player and i == 0 and not last:
                msg = "your call"
            text(s, x0 + 14, y + 30, msg, 20, DIM)
            return
        if last["kind"] in ("say", "demo"):
            m = max(scores.values())
            ex = {a: math.exp(scores[a] - m) for a in ACTIONS}
            tot = sum(ex.values())
            vals = {a: ex[a] / tot for a in ACTIONS}
            label = "how much it wants each word"
        else:
            vals = scores
            label = "yes minus no: 'closer to my goal?'"
        text(s, x0 + 14, y, label, 16, DIM)
        span = max(1e-6, max(abs(v) for v in vals.values()))
        for k, a in enumerate(ACTIONS):
            yy = y + 20 + k * 21
            chosen = a == last["action"]
            text(s, x0 + 14, yy, a, 19, WHITE if chosen else DIM)
            if last["kind"] in ("say", "demo"):
                w = int(230 * vals[a])
                pg.draw.rect(s, (40, 66, 58), (x0 + 92, yy + 3, 230, 13), border_radius=4)
                pg.draw.rect(s, LANE_COLORS[i] if chosen else shade(LANE_COLORS[i], 0.5), (x0 + 92, yy + 3, max(2, w), 13), border_radius=4)
                text(s, x0 + 370, yy, f"{100 * vals[a]:.0f}%", 18, WHITE, "topright")
            else:
                mid = x0 + 207
                w = int(110 * vals[a] / span)
                pg.draw.rect(s, (40, 66, 58), (x0 + 92, yy + 3, 230, 13), border_radius=4)
                c = GREEN if vals[a] > 0 else RED
                if chosen:
                    c = lighten(c, 0.3)
                pg.draw.rect(s, c, (min(mid, mid + w), yy + 3, max(2, abs(w)), 13), border_radius=4)
                pg.draw.line(s, DIM, (mid, yy), (mid, yy + 18), 1)
                text(s, x0 + 370, yy, f"{vals[a]:+.1f}", 18, WHITE, "topright")

    def effects(self, s, now):
        keep = []
        for p in self.popups:
            age = now - p["born"]
            if age > 1400:
                continue
            keep.append(p)
            size = 40 if p["big"] else 30
            alpha = 255 if age < 900 else int(255 * (1400 - age) / 500)
            img = font(size).render(p["text"], True, p["c"])
            img.set_alpha(alpha)
            s.blit(img, img.get_rect(center=(p["x"], p["y"] - age / 25)))
        self.popups = keep
        sparks = []
        for sp in self.sparks:
            age = now - sp[4]
            if age > 900:
                continue
            sparks.append(sp)
            k = age / 16
            x, y = sp[0] + sp[2] * k, sp[1] + sp[3] * k + 0.06 * k * k
            pg.draw.circle(s, sp[5], (int(x), int(y)), max(1, int(4 - age / 300)))
        self.sparks = sparks

    def banner(self, s, msg, c, age, life, y):
        alpha = 255 if age < life - 400 else int(255 * (life - age) / 400)
        img = font(38).render(msg, True, c)
        plate = pg.Surface((img.get_width() + 60, 64), pg.SRCALPHA)
        plate.fill((10, 18, 16, int(alpha * 0.85)))
        plate.blit(img, (30, 16))
        plate.set_alpha(alpha)
        s.blit(plate, plate.get_rect(center=(W // 2, y)))

    def shade_all(self, s, alpha=170):
        veil = pg.Surface((W, H), pg.SRCALPHA)
        veil.fill((6, 12, 10, alpha))
        s.blit(veil, (0, 0))

    def room_card(self, s, now):
        e = self.card
        self.shade_all(s)
        pg.draw.rect(s, PANEL, (430, 210, 740, 480), border_radius=24)
        pg.draw.rect(s, GOLD, (430, 210, 740, 480), 3, border_radius=24)
        text(s, 800, 236, f"{e['room'].upper()}   RESULTS", 50, GOLD, "midtop")
        order = sorted(range(4), key=lambda i: -e["lanes"][i]["score"])
        medals = [(255, 210, 80), (200, 210, 220), (205, 140, 80), (90, 110, 100)]
        for rank, i in enumerate(order):
            x = e["lanes"][i]
            y = 316 + rank * 78
            pg.draw.circle(s, medals[rank], (500, y + 24), 22)
            text(s, 500, y + 12, str(rank + 1), 30, INK, "midtop")
            text(s, 540, y + 4, self.lane_name(i), 34, LANE_COLORS[i])
            if e["room"] == ROOMS[4]["name"]:
                how = f"{x['good']} good of {x['picks']} mushrooms"
            else:
                how = f"cleared in {x['steps']} moves" if x["win"] else "did not make it"
            text(s, 540, y + 36, how, 22, GREEN if x["win"] else DIM)
            text(s, 1130, y + 8, f"{x['score']:+d}", 44, WHITE, "topright")
        if e.get("split"):
            a, b = e["split"]["actions"]
            text(s, 800, 640, f"Imaginers split at move {e['split']['move']}: {a} vs {b} with relay heads off", 22, (232, 140, 255), "midtop")
        else:
            text(s, 800, 640, "The two imagining lanes never disagreed in this room", 22, DIM, "midtop")

    def champion_card(self, s, now):
        totals, m = self.champion
        self.shade_all(s, 200)
        best = max(range(4), key=lambda i: totals[i])
        pg.draw.rect(s, PANEL, (380, 150, 840, 600), border_radius=28)
        pg.draw.rect(s, LANE_COLORS[best], (380, 150, 840, 600), 4, border_radius=28)
        text(s, 800, 178, f"MATCH {m + 1} CHAMPION", 44, GOLD, "midtop")
        bud(s, 800, 290, math.sin(now / 400) * 0.6, LANE_COLORS[best], "win", now)
        text(s, 800, 330, self.lane_name(best), 64, LANE_COLORS[best], "midtop")
        top = max(1, max(abs(v) for v in totals))
        for k, i in enumerate(sorted(range(4), key=lambda i: -totals[i])):
            y = 430 + k * 72
            text(s, 440, y, self.lane_name(i), 30, LANE_COLORS[i])
            w = int(520 * max(0, totals[i]) / top)
            pg.draw.rect(s, (40, 66, 58), (440, y + 32, 520, 18), border_radius=6)
            pg.draw.rect(s, LANE_COLORS[i], (440, y + 32, max(3, w), 18), border_radius=6)
            text(s, 1160, y + 12, f"{totals[i]:+d}", 40, WHITE, "topright")
        for _ in range(3):
            self.sparks.append([random.randint(400, 1200), 160, random.uniform(-1, 1), random.uniform(0, 2), now, random.choice(LANE_COLORS + [WHITE])])


def show(game):
    pg.display.init()
    pg.font.init()
    pg.display.set_caption("LilBud 2  /  Forest Trials")
    ww, hh = (int(v) for v in game.args.window.lower().split("x"))
    screen = pg.display.set_mode((ww, hh), pg.RESIZABLE)
    canvas = pg.Surface((W, H))
    arena = Arena(game)
    clock = pg.time.Clock()
    delay = game.args.speed
    due = pg.time.get_ticks() + 1200
    paused = step = False
    phase = "play"
    work = None
    keys = {
        pg.K_UP: "forward", pg.K_w: "forward",
        pg.K_LEFT: "left", pg.K_a: "left",
        pg.K_RIGHT: "right", pg.K_d: "right",
        pg.K_DOWN: "wait", pg.K_s: "wait",
    }
    with ThreadPoolExecutor(max_workers=1) as pool:
        while True:
            now = pg.time.get_ticks()
            player_move = None
            for e in pg.event.get():
                if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                    return
                if e.type != pg.KEYDOWN:
                    continue
                if game.player and e.key in keys:
                    player_move = keys[e.key]
                    continue
                ch = e.unicode.lower()
                if ch == " " or ch == "p":
                    paused = not paused
                elif ch == "n":
                    paused = step = True
                elif ch in ("+", "="):
                    delay = max(80, delay - 100)
                elif ch == "-":
                    delay = min(4000, delay + 100)
                elif ch and ch in "12345r" and not work:
                    game.new_room(int(ch) - 1 if ch.isdigit() else game.room)
                    arena.prev, arena.card, arena.champion, phase = [None] * 4, None, None, "play"
                    due = now + 800
            if work and work.done():
                work.result()
                work = None
                arena.after_tick(now)
                due = now + delay
                if game.over:
                    phase = "card"
                    arena.card = game.finish_room()
                    arena.card_until = now + max(delay, 900) + 3200
            if phase == "card" and now >= arena.card_until:
                m = game.match
                totals = arena.match_totals()
                arena.card = None
                if game.next_room():
                    arena.champion = (totals, m)
                    arena.card_until = now + 6000
                    phase = "champ"
                else:
                    phase = "play"
                arena.prev = [None] * 4
                due = now + 700
            elif phase == "champ" and now >= arena.card_until:
                arena.champion = None
                phase = "play"
                due = now + 500
            if phase == "play" and not work and not game.over:
                ready = step or (not paused and now >= due)
                if game.player and not game.rooms[0].done:
                    ready = player_move is not None
                if ready:
                    step = False
                    arena.snapshot()
                    work = pool.submit(game.tick, player_move)
            status = "PAUSED" if paused else "THINKING" if work else ("YOUR MOVE" if game.player and not game.rooms[0].done and phase == "play" else f"{delay} ms per move")
            arena.draw(canvas, now, status + "   |   SPACE pause  N step  +/- speed  1-5 room  R retry  ESC")
            pg.transform.smoothscale(canvas, screen.get_size(), screen)
            pg.display.flip()
            clock.tick(30)
