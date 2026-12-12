"""The three Qwen lanes share one frozen Qwen3-1.7B. Two batched passes per tick."""

from contextlib import ExitStack
import random
from rooms import ACTIONS, MOVES_HELP

MODEL = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
# The eight NOW/LATER relay heads (layer, head) from OffsetResolvedJspaceLens P37.
RELAY = ((18, 12), (17, 6), (15, 8), (10, 6), (24, 2), (14, 4), (16, 5), (19, 6))


def situation(v):
    text = f"{v['goal']}\n{MOVES_HELP}\nI see: {v['scene']}"
    if v["extra"]:
        text += " " + v["extra"]
    return text + f"\nLast result: {v['feedback']}."


def say_prompt(v):
    return situation(v) + "\nChoose one action: forward, left, right or wait. Answer with one word."


def imagine_prompt(v, a):
    return (
        situation(v)
        + f"\nImagine I choose {a} now. Will that bring me closer to my goal? Answer yes or no."
    )


def pick(scores, rng):
    best = max(scores.values())
    ties = [a for a in ACTIONS if scores[a] == best]
    return rng.choice(ties), len(ties) > 1


class QwenMinds:
    label = "QWEN3 1.7B"

    def __init__(self, model=None, tok=None):
        import torch

        self.t = torch
        if model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            dev = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = (
                (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
                if dev == "cuda"
                else torch.float32
            )
            print(MODEL, REV, dev, dtype, flush=True)
            tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL, revision=REV, dtype=dtype, attn_implementation="sdpa"
            ).to(dev)
        self.model = model.eval().requires_grad_(False)
        self.tok = tok
        self.pad = tok.eos_token_id
        self.cache = {}
        cfg = self.model.config
        self.width = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.relay = [(l, h) for l, h in RELAY if l < cfg.num_hidden_layers and h < cfg.num_attention_heads]

    def ids(self, prompt):
        return list(
            self.tok.apply_chat_template(
                [dict(role="user", content=prompt)],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )

    def variants(self, w):
        if w not in self.cache:
            out = []
            for text in (w, w.capitalize(), " " + w, " " + w.capitalize()):
                seq = self.tok.encode(text, add_special_tokens=False)
                if len(seq) == 1 and self.tok.decode(seq) == text:
                    out.append(seq[0])
            if not out:
                raise ValueError("no single token for " + w)
            self.cache[w] = sorted(set(out))
        return self.cache[w]

    def score(self, prompts, words, silence=()):
        """Next-token log-sum-exp scores for each word, one padded batch.

        silence zeros the given query heads before o_proj at every position, only
        inside this call; the hooks are gone when it returns."""
        torch = self.t
        seqs = [self.ids(p) for p in prompts]
        n = max(map(len, seqs))
        dev = self.model.device
        x = torch.tensor([[self.pad] * (n - len(s)) + s for s in seqs], device=dev)
        mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs], device=dev)
        layers = self.model.model.layers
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

        with torch.inference_mode(), ExitStack() as stack:
            for l, heads in by_layer.items():
                stack.callback(layers[l].self_attn.o_proj.register_forward_pre_hook(mute(heads)).remove)
            logits = self.model(
                input_ids=x,
                attention_mask=mask,
                position_ids=(mask.cumsum(-1) - 1).clamp_min(0),
                use_cache=False,
                logits_to_keep=1,
            ).logits[:, -1].float()
        out = []
        for row in logits:
            out.append(
                dict(
                    scores={w: torch.logsumexp(row[self.variants(w)], 0).item() for w in words},
                    top=self.tok.decode([int(row.argmax())]),
                )
            )
        return out

    def decide(self, views, rng):
        """views: {lane: observation} for lanes 1 (says), 2 (imagines), 3 (relay off)."""
        words = ACTIONS + ("yes", "no")
        intact = ([say_prompt(views[1])] if 1 in views else []) + (
            [imagine_prompt(views[2], a) for a in ACTIONS] if 2 in views else []
        )
        edited = [imagine_prompt(views[3], a) for a in ACTIONS] if 3 in views else []
        rows = self.score(intact, words) if intact else []
        relay_off = self.score(edited, ("yes", "no"), self.relay) if edited else []
        results = {}
        if 1 in views:
            r = rows.pop(0)
            scores = {a: r["scores"][a] for a in ACTIONS}
            action, tie = pick(scores, rng)
            results[1] = dict(action=action, tie=tie, scores=scores, top=r["top"], kind="say")
        for lane, rows in ((2, rows), (3, relay_off)):
            if lane in views:
                values = {a: rows[i]["scores"]["yes"] - rows[i]["scores"]["no"] for i, a in enumerate(ACTIONS)}
                action, tie = pick(values, rng)
                results[lane] = dict(
                    action=action, tie=tie, scores=values, top=rows[ACTIONS.index(action)]["top"], kind="imagine"
                )
        return results


class StandIns:
    """Scripted stand-ins for checking graphics without Qwen. Says nothing about the model."""

    label = "DEMO STAND-INS"
    noise = {1: 0.45, 2: 0.25, 3: 0.3}

    def decide(self, views, rng, rooms=None):
        out = {}
        for lane, v in views.items():
            best = rooms[lane].reflex(None) if rooms else "forward"
            values = {a: rng.random() * 0.5 for a in ACTIONS}
            values[best] += 1
            if rng.random() < self.noise[lane]:
                values[rng.choice(ACTIONS)] += 2
            action, tie = pick(values, rng)
            out[lane] = dict(action=action, tie=tie, scores=values, top="-", kind="demo")
        return out
