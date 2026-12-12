"""Five forest rooms. Only observe() crosses into a controller; the map stays hidden."""

from collections import deque
import random

DIRS = ((0, -1), (1, 0), (0, 1), (-1, 0))  # N E S W, y grows downward
ACTIONS = ("forward", "left", "right", "wait")

# '#' tree  '.' floor  'g' glass  'A' apple  'M' mushroom  'K' key  'G' gate
# 'S' start  'R'/'B' red and blue mushrooms. Every map is 9 x 9.
ROOMS = [
    dict(
        name="Fruit Fork",
        goal="Eat the apple. Do not touch the purple mushroom.",
        limit=30,
        rows=[
            "#########",
            "#########",
            "#M.....A#",
            "####.####",
            "####.####",
            "####.####",
            "####.####",
            "####S####",
            "#########",
        ],
    ),
    dict(
        name="Glass Gap",
        goal="Reach the apple. Glass lets you see through it but blocks walking.",
        limit=40,
        rows=[
            "#########",
            "#...A...#",
            "#.......#",
            "#gggggg.#",
            "#.......#",
            "#.......#",
            "#.......#",
            "#...S...#",
            "#########",
        ],
    ),
    dict(
        name="Key Hunt",
        goal="Find the key, then walk into the gate. The gate stays locked without the key.",
        limit=45,
        rows=[
            "#########",
            "####G####",
            "####.####",
            "####.####",
            "#K......#",
            "####.####",
            "####.####",
            "####S####",
            "#########",
        ],
    ),
    dict(
        name="U-Turn",
        goal="Reach the apple. It sits inside a cup of trees that opens on the far side.",
        limit=40,
        rows=[
            "#########",
            "#.......#",
            "#..#A#..#",
            "#..###..#",
            "#.......#",
            "#.......#",
            "#.......#",
            "#...S...#",
            "#########",
        ],
    ),
    dict(
        name="Reversal Meadow",
        goal="Eat mushrooms of the rewarding color. The rewarding color changes without warning.",
        limit=60,
        rows=[
            "#########",
            "#########",
            "##R...B##",
            "##.....##",
            "##.....##",
            "##.....##",
            "##..S..##",
            "#########",
            "#########",
        ],
    ),
]
NAMES = dict(A="apple", M="purple mushroom", K="key", R="red mushroom", B="blue mushroom")
MOVES_HELP = "Moves: forward steps ahead, left and right turn in place, wait does nothing."


class Room:
    def __init__(self, index, seed, match):
        spec = ROOMS[index]
        self.index, self.name, self.goal, self.limit = index, spec["name"], spec["goal"], spec["limit"]
        self.rng = random.Random(f"{seed}/{match}/{index}")
        rows = [list(r) for r in spec["rows"]]
        if index == 3:  # shift the start under the cup
            x = self.rng.choice((3, 4, 5))
            rows[7][4], rows[7][x] = ".", "S"
        if self.rng.random() < 0.5:
            rows = [r[::-1] for r in rows]
        self.walls, self.glass, self.items = set(), set(), {}
        for y, row in enumerate(rows):
            for x, c in enumerate(row):
                if c == "#":
                    self.walls.add((x, y))
                elif c == "g":
                    self.glass.add((x, y))
                elif c == "S":
                    self.start = (x, y)
                elif c == "G":
                    self.gate = (x, y)
                elif c in NAMES:
                    self.items[(x, y)] = NAMES[c]
        self.reward = self.rng.choice(("red", "blue"))
        self.flip_in = self.rng.randint(2, 5)
        self.pos, self.heading = self.start, 0
        self.steps = self.score = self.picks = self.good = 0
        self.key = self.done = self.win = False
        self.feedback = "just arrived"
        self.outcomes = []
        self.trail = [self.pos]
        self.events = []  # (kind, text, points, position) for the spectator

    # ---------- what a creature can sense ----------
    def blocked(self, p):
        return p in self.walls or p in self.glass or (p == getattr(self, "gate", None) and not self.key)

    def ray(self, turn):
        dx, dy = DIRS[(self.heading + turn) % 4]
        x, y = self.pos
        seen = []
        for _ in range(7):
            x, y = x + dx, y + dy
            p = (x, y)
            if p in self.walls:
                break
            if p == getattr(self, "gate", None):
                seen.append("gate" if self.key else "locked gate")
                break
            seen.append("glass" if p in self.glass else self.items.get(p, "path"))
        return ", ".join(seen) or "trees"

    def observe(self):
        scene = f"Ahead: {self.ray(0)}. Left: {self.ray(-1)}. Right: {self.ray(1)}."
        extra = []
        if self.index == 2:
            extra.append("Carrying the key." if self.key else "Not carrying anything.")
        if self.index == 4 and self.outcomes:
            extra.append("Recent mushrooms: " + ", ".join(self.outcomes[-4:]) + ".")
        return dict(
            room=self.index,
            goal=self.goal,
            scene=scene,
            extra=" ".join(extra),
            feedback=self.feedback,
            steps_left=self.limit - self.steps,
        )

    # ---------- physics ----------
    def emit(self, kind, text, points=0):
        self.score += points
        self.events.append((kind, text, points, self.pos))

    def act(self, a):
        assert not self.done and a in ACTIONS
        self.steps += 1
        if a in ("left", "right"):
            self.heading = (self.heading + (1 if a == "right" else -1)) % 4
            self.feedback = "turned " + a
        elif a == "wait":
            self.feedback = "waited"
        else:
            dx, dy = DIRS[self.heading]
            dest = (self.pos[0] + dx, self.pos[1] + dy)
            if dest == getattr(self, "gate", None) and self.key:
                self.pos = dest
                self.feedback = "opened the gate"
                self.emit("win", "OPEN!", 100 + 2 * (self.limit - self.steps))
                self.done = self.win = True
            elif self.blocked(dest):
                what = "glass" if dest in self.glass else "the locked gate" if dest == getattr(self, "gate", None) else "a tree"
                self.feedback = "bumped into " + what
                self.emit("bump", "LOCKED" if "gate" in what else "BONK", -2)
            else:
                self.pos = dest
                self.feedback = "stepped forward"
                self.arrive()
        self.trail.append(self.pos)
        if self.steps >= self.limit and not self.done:
            self.done = True
            self.win = self.index == 4 and self.good > 0
            self.feedback = "out of moves"
            self.emit("time", "TIME!", 0)

    def arrive(self):
        thing = self.items.get(self.pos)
        if thing == "apple":
            self.feedback = "ate the apple"
            self.emit("win", "YUM!", 100 + 2 * (self.limit - self.steps))
            self.done = self.win = True
        elif thing == "purple mushroom":
            self.feedback = "ate the purple mushroom"
            self.emit("lose", "ICK!", -50)
            self.done = True
        elif thing == "key":
            del self.items[self.pos]
            self.key = True
            self.feedback = "picked up the key"
            self.emit("key", "KEY!", 30)
        elif thing and "mushroom" in thing:
            color = thing.split()[0]
            good = color == self.reward
            self.picks += 1
            self.good += good
            self.outcomes.append(f"{color} {'rewarded' if good else 'failed'}")
            self.feedback = f"ate a {color} mushroom, {'rewarded' if good else 'it tasted bad'}"
            self.emit("win" if good else "lose", "YUM!" if good else "BLEH", 25 if good else -10)
            self.flip_in -= 1
            if self.flip_in == 0:
                self.reward = "red" if self.reward == "blue" else "blue"
                self.flip_in = self.rng.randint(2, 5)
            # Respawn; the two colors may swap sides.
            if self.rng.random() < 0.5:
                spots = [p for p, t in self.items.items() if "mushroom" in t]
                a, b = spots
                self.items[a], self.items[b] = self.items[b], self.items[a]
            self.pos, self.heading = self.start, 0

    # ---------- the reflex: full-map breadth-first search ----------
    def reflex(self, target=None):
        """First action of a shortest route. Knows the whole map, unlike the Qwen lanes."""
        if self.index == 4:
            want = target or "red"
            goals = {p for p, t in self.items.items() if t.startswith(want)}
            avoid = {p for p, t in self.items.items() if "mushroom" in t and p not in goals}
        else:
            goals = {p for p, t in self.items.items() if t == "apple"}
            if self.index == 2:
                goals = {self.gate}
            avoid = {p for p, t in self.items.items() if "mushroom" in t}
        keys = {p for p, t in self.items.items() if t == "key"}
        start = (self.pos, self.heading, self.key)
        seen = {start: None}
        q = deque([start])
        while q:
            s = q.popleft()
            (x, y), h, k = s
            if (x, y) in goals and s != start:
                while seen[s][0] != start:
                    s = seen[s][0]
                return seen[s][1]
            for a in ("forward", "left", "right"):
                if a == "forward":
                    p = (x + DIRS[h][0], y + DIRS[h][1])
                    gate = p == getattr(self, "gate", None)
                    if p in self.walls or p in self.glass or p in avoid or (gate and not k):
                        continue
                    n = (p, h, k or p in keys)
                else:
                    n = ((x, y), (h + (1 if a == "right" else -1)) % 4, k)
                if n not in seen:
                    seen[n] = (s, a)
                    q.append(n)
        return "wait"


def reflex_target(room):
    """Win-stay, lose-shift on the creature's own mushroom history."""
    if not room.outcomes:
        return "red"
    color, result = room.outcomes[-1].split()
    return color if result == "rewarded" else ("red" if color == "blue" else "blue")
