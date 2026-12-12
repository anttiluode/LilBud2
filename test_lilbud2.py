import io, os, random, unittest
from types import SimpleNamespace
from rooms import ROOMS, Room, ACTIONS, reflex_target
from lilbud2 import Match


def args(**kw):
    return SimpleNamespace(**dict(dict(seed=7, play=False, speed=600, window="1600x900"), **kw))


class Rooms(unittest.TestCase):
    def test_solvable(self):
        # The reflex clears every layout within its move limit, 200 setups per room.
        for seed in range(40):
            for match in range(5):
                for k in range(len(ROOMS)):
                    r = Room(k, seed, match)
                    while not r.done:
                        r.act(r.reflex(reflex_target(r)))
                    self.assertTrue(r.win, (seed, match, k, r.feedback))
                    if k < 4:
                        self.assertLess(r.steps, r.limit // 2)

    def test_mirrors_and_reversal(self):
        flips = {tuple(sorted(Room(0, s, 0).items.items())) for s in range(20)}
        self.assertEqual(len(flips), 2)
        r = Room(4, 3, 0)
        colors = []
        for _ in range(200):
            if r.done:
                break
            r.act(r.reflex(reflex_target(r)))
            colors.append(r.reward)
        self.assertGreater(len(set(colors)), 1)

    def test_observation_has_no_map(self):
        for k in range(len(ROOMS)):
            v = Room(k, 1, 0).observe()
            self.assertFalse(any(ch.isdigit() for ch in v["scene"] + v["extra"]))

    def test_physics(self):
        r = Room(1, 0, 0)
        for _ in range(3):
            r.act("forward")
        before = r.pos
        r.act("forward")  # glass
        self.assertEqual(r.pos, before)
        self.assertIn("glass", r.feedback)
        r = Room(2, 0, 0)
        for _ in range(6):
            r.act("forward")
        self.assertIn("locked", r.feedback)
        self.assertFalse(r.done)


class Game(unittest.TestCase):
    def test_demo_match(self):
        from minds import StandIns

        g = Match(args(), StandIns(), io.StringIO())
        rooms = 0
        while g.match < 1:
            g.tick()
            if g.over:
                g.finish_room()
                g.next_room()
                rooms += 1
        self.assertEqual(rooms, 5)
        self.assertEqual(len(g.summary()["rooms"]), 5)

    def test_player_waits(self):
        from minds import StandIns

        g = Match(args(play=True), StandIns(), io.StringIO())
        self.assertFalse(g.tick())
        self.assertEqual(g.rooms[1].steps, 0)
        self.assertTrue(g.tick("forward"))
        self.assertEqual(g.rooms[0].steps, 1)

    def test_draw(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        import pygame as pg
        import arena
        from minds import StandIns

        pg.display.init()
        pg.font.init()
        g = Match(args(), StandIns(), io.StringIO())
        a = arena.Arena(g)
        s = pg.Surface((arena.W, arena.H))
        for k in range(len(ROOMS)):
            g.new_room(k)
            for t in range(4):
                a.snapshot()
                g.tick()
                a.after_tick(1000 * t)
                a.draw(s, 1000 * t + 100, "test")
            while not g.over:
                g.tick()
            a.card = g.finish_room()
            a.card_until = 10**9
            a.draw(s, 5000, "test")
            a.card, a.champion = None, ([10, 5, -3, 0], 0)
            a.draw(s, 5000, "test")
            a.champion = None


class Hooks(unittest.TestCase):
    def test_relay_hooks(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        from minds import QwenMinds

        torch.manual_seed(5)
        torch.set_num_threads(1)

        class Tokens:
            words = list(ACTIONS) + ["yes", "no"]
            eos_token_id = 0

            def encode(self, text, **kw):
                if text in self.words:
                    return [1 + self.words.index(text)]
                return [10 + (sum(map(ord, text)) + i) % 20 for i in range(2)]

            def decode(self, ids, **kw):
                i = int(ids[0])
                return self.words[i - 1] if 1 <= i <= len(self.words) else "?"

            def apply_chat_template(self, rows, **kw):
                text = rows[0]["content"]
                return [10 + (ord(c) % 20) for c in text[-12:]] + [3]

        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=32,
                hidden_size=64,
                num_hidden_layers=26,
                num_attention_heads=16,
                num_key_value_heads=4,
                intermediate_size=80,
                head_dim=4,
            )
        )
        q = QwenMinds(model, Tokens())
        self.assertEqual(len(q.relay), 8)
        prompts = ["short", "a much longer prompt"]
        clean = q.score(prompts, ("yes", "no"))
        muted = q.score(prompts, ("yes", "no"), q.relay)
        self.assertNotEqual(clean[0]["scores"], muted[0]["scores"])
        self.assertEqual(clean, q.score(prompts, ("yes", "no")))  # hooks gone
        self.assertEqual(sum(len(l.self_attn.o_proj._forward_pre_hooks) for l in model.model.layers), 0)
        # Left padding must not change a prompt's own scores.
        alone = q.score(prompts[:1], ("yes", "no"))[0]["scores"]
        for w in alone:
            self.assertAlmostEqual(alone[w], clean[0]["scores"][w], places=4)
        g = Match(args(), q, io.StringIO())
        for _ in range(3):
            g.tick()
        for lane in (1, 2, 3):
            self.assertIn(g.last[lane]["action"], ACTIONS)
            self.assertEqual(set(g.last[lane]["scores"]), set(ACTIONS))


class SchoolTest(unittest.TestCase):
    def test_school_with_tiny_qwen(self):
        import torch
        import school
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(1)
        torch.set_num_threads(1)
        words = list(ACTIONS) + ["yes", "no"]

        class Tokens:
            eos_token_id = 0

            def encode(self, text, **kw):
                return [1 + words.index(text)] if text in words else [10 + (sum(map(ord, text)) + i) % 20 for i in range(2)]

            def decode(self, ids, **kw):
                i = int(ids[0])
                return words[i - 1] if 1 <= i <= len(words) else "?"

            def apply_chat_template(self, rows, **kw):
                return [10 + (ord(c) % 20) for c in rows[0]["content"][-10:]] + [3]

        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=32, num_hidden_layers=26, num_attention_heads=16,
                                             num_key_value_heads=4, intermediate_size=40, head_dim=2))
        school.TRAIN_SEEDS, school.DAGGER_SEEDS, school.EVAL_SEEDS = range(2), (range(5, 6), range(6, 7)), range(9, 10)
        s = school.School(school.Student(model, Tokens()), (6, 14), 1, [])
        s.train()
        acc = s.exam_accuracy()
        self.assertIn("qwen_probe_L14", acc)
        for name in ("qwen_say_centered", "qwen_relay_off", "qwen_probe_L6", "eyes_reflex", "text_probe"):
            r = s.exam(name)
            self.assertEqual(r["rooms"]["Fruit Fork"]["episodes"], 1)
        self.assertEqual(sum(len(l.self_attn.o_proj._forward_pre_hooks) + len(l._forward_hooks) for l in model.model.layers), 0)


if __name__ == "__main__":
    unittest.main()
