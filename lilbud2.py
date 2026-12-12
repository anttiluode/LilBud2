"""LilBud 2 | Forest Trials

python lilbud2.py            watch Reflex race three Qwen lanes
python lilbud2.py --play     you take lane one with the arrow keys
python lilbud2.py --demo     graphics check with scripted stand-ins, no Qwen
python lilbud2.py --headless --matches 3
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import random
from rooms import ROOMS, Room, reflex_target

LANES = ("REFLEX", "QWEN SAYS", "QWEN IMAGINES", "RELAY OFF")
ABOUT = (
    "knows the whole map, shortest route",
    "one forward pass, picks the top action word",
    "asks itself 'closer to my goal?' for each move",
    "imagines too, but 8 NOW/LATER relay heads muted",
)


class Match:
    def __init__(self, args, minds, log):
        self.args, self.minds, self.log = args, minds, log
        self.match = 0
        self.player = bool(getattr(args, "play", False))
        self.totals = [0] * 4
        self.wins = [0] * 4
        self.board = []  # finished rooms
        self.new_room(0)

    def new_room(self, index):
        self.room = index
        self.rooms = [Room(index, self.args.seed, self.match) for _ in range(4)]
        self.last = [{} for _ in range(4)]
        self.split = None  # first move where the two imagining lanes chose differently
        self.ticks = 0
        self.log_event(event="room", room=ROOMS[index]["name"])

    def log_event(self, **kw):
        if self.log:
            self.log.write(json.dumps({"match": self.match, **kw}) + "\n")
            self.log.flush()

    @property
    def over(self):
        return all(r.done for r in self.rooms)

    def tick(self, player_action=None):
        """One move for every unfinished lane. Returns False while waiting for the player."""
        if self.over:
            return True
        rng = random.Random(f"{self.args.seed}/{self.match}/{self.room}/{self.ticks}")
        views = {i: r.observe() for i, r in enumerate(self.rooms) if not r.done}
        moves = {}
        if 0 in views:
            if self.player:
                if player_action is None:
                    return False
                moves[0] = dict(action=player_action, kind="player")
            else:
                r = self.rooms[0]
                moves[0] = dict(action=r.reflex(reflex_target(r)), kind="reflex")
        qwen = {i: v for i, v in views.items() if i}
        if qwen:
            if hasattr(self.minds, "noise"):
                moves.update(self.minds.decide(qwen, rng, self.rooms))
            else:
                moves.update(self.minds.decide(qwen, rng))
        a2, a3 = moves.get(2, {}).get("action"), moves.get(3, {}).get("action")
        if self.split is None and a2 and a3 and a2 != a3:
            self.split = dict(move=self.rooms[2].steps + 1, pos=self.rooms[2].pos, actions=(a2, a3))
        for i, m in moves.items():
            r = self.rooms[i]
            r.act(m["action"])
            self.last[i] = dict(m, view=views[i]["scene"], feedback=r.feedback)
            self.log_event(
                event="step",
                room=self.room,
                lane=LANES[i],
                step=r.steps,
                observation=views[i],
                decision=m,
                position=r.pos,
                heading=r.heading,
                score=r.score,
                done=r.done,
                win=r.win,
            )
        self.ticks += 1
        return True

    def finish_room(self):
        result = []
        for i, r in enumerate(self.rooms):
            self.totals[i] += r.score
            self.wins[i] += r.win
            result.append(dict(lane=LANES[i], score=r.score, win=r.win, steps=r.steps, good=r.good, picks=r.picks))
        entry = dict(match=self.match, room=ROOMS[self.room]["name"], lanes=result, split=self.split)
        self.board.append(entry)
        self.log_event(event="room_result", **entry)
        return entry

    def next_room(self):
        if self.room + 1 < len(ROOMS):
            self.new_room(self.room + 1)
            return False
        self.match += 1
        self.new_room(0)
        return True

    def summary(self):
        return dict(lanes=LANES, totals=self.totals, wins=self.wins, rooms=self.board)


def main():
    p = argparse.ArgumentParser(description="LilBud 2 forest trials")
    p.add_argument("--play", action="store_true", help="you replace the Reflex lane")
    p.add_argument("--demo", action="store_true", help="scripted stand-ins instead of Qwen")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--matches", type=int, default=1, help="headless matches of five rooms")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--speed", type=int, default=650, help="milliseconds between moves")
    p.add_argument("--window", default="1600x900")
    args = p.parse_args()
    if args.headless and args.play:
        p.error("--play needs the window")
    if args.demo:
        from minds import StandIns

        minds = StandIns()
    else:
        from minds import QwenMinds

        minds = QwenMinds()
    folder = Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    print("Saving to", folder, flush=True)
    with (folder / "steps.jsonl").open("w", encoding="utf8") as log:
        game = Match(args, minds, log)
        log.write(json.dumps(dict(event="start", config=vars(args), minds=minds.label)) + "\n")
        try:
            if args.headless:
                while game.match < args.matches:
                    game.tick()
                    if game.over:
                        e = game.finish_room()
                        print(e["room"], [(x["lane"], x["score"], x["win"]) for x in e["lanes"]], flush=True)
                        game.next_room()
            else:
                from arena import show

                show(game)
        finally:
            (folder / "summary.json").write_text(json.dumps(game.summary(), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
