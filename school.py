"""LilBud School | one command, every method, one JSON report.

python school.py            full term (roughly 10-15 minutes on an RTX 3060)
python school.py --quick    short term, roughly 5 minutes
python school.py --no-qwen  only the non-Qwen classes (tests the pipeline)

Writes runs/school-<time>/school_report.json. Upload that file.

Classes
  map_reflex        shortest route with the whole map (upper bound)
  eyes_reflex       hand-written rules that see only the three rays (fair rival)
  random            uniform over forward/left/right/wait (floor)
  text_probe        linear readout trained on the ray text itself, no Qwen (control)
  qwen_say          Qwen's top action word
  qwen_say_centered same, minus each word's average score on training scenes
  qwen_imagine      'If I choose X, closer to my goal?' yes minus no, per move
  qwen_relay_off    same, eight NOW/LATER relay heads muted
  qwen_probe_L<k>   linear readout trained on Qwen's block-k state of the scene

Training for the probes is imitation of map_reflex on separate seeds, then two
rounds of DAgger: the probe drives, the teacher labels the scenes it reaches.
Qwen's weights never change. Only the tiny readouts are fit.
"""

import argparse
from contextlib import ExitStack
from datetime import datetime
import json
import math
from pathlib import Path
import random
import time
from rooms import ROOMS, Room, ACTIONS, reflex_target
from minds import QwenMinds, say_prompt, imagine_prompt

TRAIN_SEEDS = range(1000, 1012)
DAGGER_SEEDS = (range(2000, 2008), range(2100, 2108))
EVAL_SEEDS = range(500, 506)
TARGET = {0: "apple", 1: "apple", 3: "apple"}


# ------------------------------------------------------------------ eyes
def rays(room):
    out = {}
    for turn in (0, -1, 1):
        r = room.ray(turn)
        out[turn] = [] if r == "trees" else r.split(", ")
    return out


def wanted(room):
    if room.index == 2:
        return "gate" if room.key else "key"
    if room.index == 4:
        return reflex_target(room) + " mushroom"
    return TARGET[room.index]


def bad(room, cell):
    if room.index == 0:
        return cell == "purple mushroom"
    if room.index == 4:
        return cell.endswith("mushroom") and cell != wanted(room)
    return cell in ("glass", "locked gate")


def eyes_reflex(room, rng):
    """Rules on the rays only. It can get lost; that is the point."""
    seen = rays(room)
    goal = wanted(room)
    for turn in (0, -1, 1):
        cells = seen[turn]
        if goal in cells:
            before = cells[: cells.index(goal)]
            if all(c == "path" for c in before):
                return {0: "forward", -1: "left", 1: "right"}[turn]
    ahead = seen[0]
    if ahead and not bad(room, ahead[0]) and ahead[0] != "glass":
        if not (room.feedback.startswith("turned") and rng.random() < 0.15):
            return "forward"

    def run(cells):
        n = 0
        for c in cells:
            if c != "path":
                break
            n += 1
        return n

    left, right = run(seen[-1]), run(seen[1])
    if left == right:
        return rng.choice(("left", "right"))
    return "left" if left > right else "right"


# ------------------------------------------------------------------ features
CELL_TYPES = ["path", "glass", "apple", "purple mushroom", "red mushroom", "blue mushroom", "key", "gate", "locked gate"]
FEEDBACK = ["just arrived", "turned", "waited", "stepped", "bumped", "picked", "ate", "opened", "out of"]


def text_features(room):
    """Everything the Qwen lanes are told, as one-hot numbers. No language model."""
    f = [0.0] * (len(ROOMS) + 3 * 7 * len(CELL_TYPES) + 3 * 8 + len(FEEDBACK) + 6)
    f[room.index] = 1
    base = len(ROOMS)
    for k, turn in enumerate((0, -1, 1)):
        cells = rays(room)[turn]
        f[base + 3 * 7 * len(CELL_TYPES) + k * 8 + min(len(cells), 7)] = 1
        for i, c in enumerate(cells[:7]):
            f[base + (k * 7 + i) * len(CELL_TYPES) + CELL_TYPES.index(c)] = 1
    base += 3 * 7 * len(CELL_TYPES) + 3 * 8
    for i, w in enumerate(FEEDBACK):
        if room.feedback.startswith(w):
            f[base + i] = 1
    base += len(FEEDBACK)
    f[base] = float(room.key)
    if room.outcomes:
        color, result = room.outcomes[-1].split()
        f[base + 1 + ("red", "blue").index(color) * 2 + (result == "rewarded")] = 1
    f[base + 5] = 1.0
    return f


# ------------------------------------------------------------------ Qwen with state capture
class Student(QwenMinds):
    def look(self, prompts, words, layers=(), silence=(), chunk=16):
        """Scores for words and last-token block outputs, in chunks of padded batches."""
        torch = self.t
        scores, states = [], {l: [] for l in layers}
        mods = self.model.model.layers
        by_layer = {}
        for l, h in silence:
            by_layer.setdefault(l, []).append(h)

        def mute(heads):
            def hook(module, args):
                z = args[0].clone()
                for h in heads:
                    z[..., h * self.width : (h + 1) * self.width] = 0
                return (z,) + tuple(args[1:])

            return hook

        for j in range(0, len(prompts), chunk):
            seqs = [self.ids(p) for p in prompts[j : j + chunk]]
            n = max(map(len, seqs))
            dev = self.model.device
            x = torch.tensor([[self.pad] * (n - len(s)) + s for s in seqs], device=dev)
            mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs], device=dev)
            grab = {}

            def keep(l):
                def hook(module, args, y):
                    grab[l] = (y[0] if isinstance(y, tuple) else y)[:, -1].float().cpu()

                return hook

            with torch.inference_mode(), ExitStack() as stack:
                for l, heads in by_layer.items():
                    stack.callback(mods[l].self_attn.o_proj.register_forward_pre_hook(mute(heads)).remove)
                for l in layers:
                    stack.callback(mods[l].register_forward_hook(keep(l)).remove)
                logits = self.model(
                    input_ids=x,
                    attention_mask=mask,
                    position_ids=(mask.cumsum(-1) - 1).clamp_min(0),
                    use_cache=False,
                    logits_to_keep=1,
                ).logits[:, -1].float()
            for row in logits:
                scores.append({w: torch.logsumexp(row[self.variants(w)], 0).item() for w in words})
            for l in layers:
                states[l].extend(grab[l])
        return scores, states


# ------------------------------------------------------------------ tiny readout
class Readout:
    """Multinomial logistic regression on standardized features."""

    def __init__(self, X, y, decay=1e-2, steps=300):
        import torch

        self.t = torch
        X = torch.as_tensor(X, dtype=torch.float32)
        y = torch.as_tensor(y)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-4
        Z = (X - self.mu) / self.sd
        self.W = torch.zeros(Z.shape[1], len(ACTIONS), requires_grad=True)
        self.b = torch.zeros(len(ACTIONS), requires_grad=True)
        counts = torch.bincount(y, minlength=len(ACTIONS)).float()
        weight = counts.sum() / (len(ACTIONS) * counts.clamp_min(1))  # balance rare moves
        opt = torch.optim.Adam([self.W, self.b], lr=0.05)
        for _ in range(steps):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(Z @ self.W + self.b, y, weight=weight)
            (loss + decay * (self.W**2).sum()).backward()
            opt.step()
        self.train_acc = self.accuracy(X, y)

    def logits(self, X):
        X = self.t.as_tensor(X, dtype=self.t.float32)
        with self.t.no_grad():
            return ((X - self.mu) / self.sd) @ self.W + self.b

    def accuracy(self, X, y):
        return float((self.logits(X).argmax(-1) == self.t.as_tensor(y)).float().mean())


# ------------------------------------------------------------------ school
class School:
    def __init__(self, student, layers, episodes, log):
        self.q, self.layers, self.episodes, self.log = student, layers, episodes, log
        self.data = {"text": [], "y": [], "say": []}
        self.data.update({l: [] for l in layers})
        self.probes = {}
        self.say_mean = None

    def note(self, *a):
        msg = " ".join(str(x) for x in a)
        print(msg, flush=True)
        self.log.append(msg)

    # ---- data
    def record(self, rooms):
        """Teacher labels for the current scene of each room, plus features."""
        prompts = [say_prompt(r.observe()) for r in rooms]
        scores, states = self.q.look(prompts, ACTIONS, self.layers) if self.q else ([], {})
        for i, r in enumerate(rooms):
            self.data["y"].append(ACTIONS.index(r.reflex(reflex_target(r))))
            self.data["text"].append(text_features(r))
            if self.q:
                self.data["say"].append([scores[i][a] for a in ACTIONS])
                for l in self.layers:
                    self.data[l].append(states[l][i])
        return scores, states

    def collect(self, seeds, driver=None, beta=1.0):
        rooms = [Room(k, s, 0) for s in seeds for k in range(len(ROOMS))]
        rng = random.Random(len(self.data["y"]))
        while True:
            live = [r for r in rooms if not r.done]
            if not live:
                break
            _, states = self.record(live)
            for i, r in enumerate(live):
                teacher = r.reflex(reflex_target(r))
                if driver is None or rng.random() < beta:
                    r.act(teacher)
                else:
                    r.act(driver(r, i, states))

    def fit(self):
        import torch

        y = self.data["y"]
        self.probes["text"] = Readout(self.data["text"], y)
        if self.q:
            for l in self.layers:
                self.probes[l] = Readout(torch.stack(self.data[l]).numpy(), y)
            S = torch.tensor(self.data["say"])
            self.say_mean = S.mean(0).tolist()

    def train(self):
        t0 = time.time()
        self.note("Lesson 1: copying the map reflex on", len(TRAIN_SEEDS) * len(ROOMS), "rooms")
        self.collect(TRAIN_SEEDS)
        self.fit()
        mid = self.layers[len(self.layers) // 2] if self.q else "text"
        for k, (seeds, beta) in enumerate(zip(DAGGER_SEEDS, (0.5, 0.0))):
            self.note(f"Lesson {k + 2}: probe {mid} drives (teacher share {beta}), teacher corrects")

            def driver(r, i, states):
                feats = states[mid][i : i + 1] if mid != "text" else [text_features(r)]
                if mid != "text":
                    import torch

                    feats = torch.stack(list(feats)).numpy()
                return ACTIONS[int(self.probes[mid].logits(feats).argmax())]

            self.collect(seeds, driver, beta)
            self.fit()
        self.train_seconds = time.time() - t0
        self.note("Training scenes:", len(self.data["y"]), f"in {self.train_seconds:.0f}s")

    def exam_accuracy(self):
        """Agreement with the teacher on fresh teacher-route scenes from the exam seeds."""
        keep = {k: self.data[k] for k in self.data}
        self.data = {"text": [], "y": [], "say": []}
        self.data.update({l: [] for l in self.layers})
        self.collect(EVAL_SEEDS)
        test = self.data
        self.data = keep
        import torch

        out = {"text_probe": self.probes["text"].accuracy(test["text"], test["y"]), "n": len(test["y"])}
        if self.q:
            for l in self.layers:
                out[f"qwen_probe_L{l}"] = self.probes[l].accuracy(torch.stack(test[l]).numpy(), test["y"])
            say = torch.tensor(test["say"])
            y = torch.tensor(test["y"])
            out["qwen_say"] = float((say.argmax(-1) == y).float().mean())
            out["qwen_say_centered"] = float(((say - torch.tensor(self.say_mean)).argmax(-1) == y).float().mean())
        chance = max(test["y"].count(a) for a in range(len(ACTIONS))) / len(test["y"])
        out["majority_move_baseline"] = chance
        return out

    # ---- exams
    def policy(self, name):
        q = self.q

        def batch(rooms, rng):
            if name == "map_reflex":
                return [r.reflex(reflex_target(r)) for r in rooms]
            if name == "eyes_reflex":
                return [eyes_reflex(r, rng) for r in rooms]
            if name == "random":
                return [rng.choice(ACTIONS) for _ in rooms]
            if name == "text_probe":
                return [ACTIONS[int(self.probes["text"].logits([text_features(r)]).argmax())] for r in rooms]
            views = [r.observe() for r in rooms]
            if name in ("qwen_say", "qwen_say_centered"):
                scores, _ = q.look([say_prompt(v) for v in views], ACTIONS)
                if name == "qwen_say_centered":
                    scores = [{a: s[a] - m for a, m in zip(ACTIONS, self.say_mean)} for s in scores]
                return [pick(s, rng) for s in scores]
            if name in ("qwen_imagine", "qwen_relay_off"):
                prompts = [imagine_prompt(v, a) for v in views for a in ACTIONS]
                silence = q.relay if name == "qwen_relay_off" else ()
                scores, _ = q.look(prompts, ("yes", "no"), silence=silence)
                out = []
                for i in range(len(rooms)):
                    vals = {a: scores[i * 4 + k]["yes"] - scores[i * 4 + k]["no"] for k, a in enumerate(ACTIONS)}
                    out.append(pick(vals, rng))
                return out
            if name.startswith("qwen_probe_L"):
                import torch

                l = int(name.split("L")[1])
                _, states = q.look([say_prompt(v) for v in views], ACTIONS, (l,))
                logits = self.probes[l].logits(torch.stack(states[l]).numpy())
                return [ACTIONS[int(i)] for i in logits.argmax(-1)]
            raise ValueError(name)

        return batch

    def exam(self, name):
        t0 = time.time()
        rng = random.Random(name)
        rooms = [Room(k, s, m) for k in range(len(ROOMS)) for s in EVAL_SEEDS for m in range(self.episodes)]
        stats = [dict(bumps=0, moves={a: 0 for a in ACTIONS}) for _ in rooms]
        act = self.policy(name)
        while True:
            live = [i for i, r in enumerate(rooms) if not r.done]
            if not live:
                break
            moves = act([rooms[i] for i in live], rng)
            for i, a in zip(live, moves):
                rooms[i].act(a)
                stats[i]["moves"][a] += 1
                stats[i]["bumps"] += rooms[i].feedback.startswith("bumped")
        per_room = {}
        for k, spec in enumerate(ROOMS):
            idx = [i for i, r in enumerate(rooms) if r.index == k]
            rs = [rooms[i] for i in idx]
            hist = {a: sum(stats[i]["moves"][a] for i in idx) for a in ACTIONS}
            total = sum(hist.values())
            entropy = -sum(c / total * math.log2(c / total) for c in hist.values() if c)
            per_room[spec["name"]] = dict(
                episodes=len(rs),
                wins=sum(r.win for r in rs),
                win_rate=round(sum(r.win for r in rs) / len(rs), 3),
                mean_score=round(sum(r.score for r in rs) / len(rs), 1),
                mean_moves=round(sum(r.steps for r in rs) / len(rs), 1),
                bumps_per_episode=round(sum(stats[i]["bumps"] for i in idx) / len(rs), 2),
                good_mushrooms=sum(r.good for r in rs) if k == 4 else None,
                move_share={a: round(c / total, 3) for a, c in hist.items()},
                move_entropy_bits=round(entropy, 3),
            )
        result = dict(
            rooms=per_room,
            overall=dict(
                win_rate=round(sum(r.win for r in rooms) / len(rooms), 3),
                mean_score=round(sum(r.score for r in rooms) / len(rooms), 1),
                bumps_per_episode=round(sum(s["bumps"] for s in stats) / len(rooms), 2),
            ),
            seconds=round(time.time() - t0, 1),
        )
        self.note(f"{name:18s} win {result['overall']['win_rate']:.2f}  score {result['overall']['mean_score']:7.1f}  bumps {result['overall']['bumps_per_episode']:5.1f}  ({result['seconds']}s)")
        return result


def pick(scores, rng):
    best = max(scores.values())
    return rng.choice([a for a in ACTIONS if scores[a] == best])


def main():
    p = argparse.ArgumentParser(description="LilBud School")
    p.add_argument("--quick", action="store_true", help="1 exam match per seed, fewer probe layers")
    p.add_argument("--no-qwen", action="store_true")
    p.add_argument("--episodes", type=int, default=None, help="exam matches per seed (default 2, quick 1)")
    p.add_argument("--layers", default="6,10,14,18,22")
    args = p.parse_args()
    episodes = args.episodes or (1 if args.quick else 2)
    student = None if args.no_qwen else Student()
    layers = () if student is None else tuple(int(x) for x in args.layers.split(","))
    if args.quick and student:
        layers = layers[1::2] or layers
    folder = Path("runs") / ("school-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    folder.mkdir(parents=True, exist_ok=True)
    log = []
    school = School(student, layers, episodes, log)
    t0 = time.time()
    school.train()
    report = dict(
        what="LilBud School: frozen Qwen3-1.7B creatures, every control method graded on the same held-out rooms",
        config=dict(
            quick=args.quick,
            exam_seeds=list(EVAL_SEEDS),
            episodes_per_seed=episodes,
            exam_rooms_per_class=len(ROOMS) * len(EVAL_SEEDS) * episodes,
            probe_layers=list(layers),
            train_seeds=list(TRAIN_SEEDS),
            dagger_seeds=[list(s) for s in DAGGER_SEEDS],
            model=None if student is None else dict(name=student.model.config._name_or_path, device=str(student.model.device), dtype=str(student.model.dtype)),
            relay_heads=None if student is None else [list(x) for x in student.relay],
        ),
        training=dict(
            scenes=len(school.data["y"]),
            teacher_move_share={a: round(school.data["y"].count(i) / len(school.data["y"]), 3) for i, a in enumerate(ACTIONS)},
            train_accuracy={("text_probe" if k == "text" else f"qwen_probe_L{k}"): round(v.train_acc, 3) for k, v in school.probes.items()},
            say_mean_scores=None if school.say_mean is None else dict(zip(ACTIONS, [round(x, 3) for x in school.say_mean])),
        ),
        exam_teacher_agreement={k: (round(v, 3) if isinstance(v, float) else v) for k, v in school.exam_accuracy().items()},
        classes={},
    )
    names = ["map_reflex", "eyes_reflex", "random", "text_probe"]
    if student:
        names += ["qwen_say", "qwen_say_centered", "qwen_imagine", "qwen_relay_off"] + [f"qwen_probe_L{l}" for l in layers]
    school.note("Exams:", report["config"]["exam_rooms_per_class"], "rooms per class")
    for n in names:
        report["classes"][n] = school.exam(n)
    ranking = sorted(names, key=lambda n: -report["classes"][n]["overall"]["mean_score"])
    report["ranking_by_mean_score"] = [
        dict(cls=n, **{k: report["classes"][n]["overall"][k] for k in ("win_rate", "mean_score")}) for n in ranking
    ]
    report["log"] = log
    report["total_seconds"] = round(time.time() - t0, 1)
    out = folder / "school_report.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf8")
    print("\nReport card:", out.resolve(), flush=True)


if __name__ == "__main__":
    main()
