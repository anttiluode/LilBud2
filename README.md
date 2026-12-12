# LilBud 2 · Forest Trials

Four little creatures race through the same five forest rooms, move for move. One frozen Qwen3-1.7B drives three of them. Nothing is trained.

| Lane | Who decides | What it knows |
|---|---|---|
| **REFLEX** (or **YOU** with `--play`) | Shortest-route search | The whole map. The yardstick, not a rival on equal terms. |
| **QWEN SAYS** | One forward pass; the highest-scoring action word wins | Only what it sees down three rays |
| **QWEN IMAGINES** | Asks itself "If I choose X now, will that bring me closer to my goal?" for each move, takes the best yes-minus-no | Same rays |
| **RELAY OFF** | Same as Imagines, with the eight NOW/LATER relay heads from OffsetResolvedJspaceLens muted during those questions | Same rays |

The two imagining lanes are identical until the muted heads change a choice. The first move where that happens is marked with a purple lightning bolt on both boards and announced on screen. After that their worlds differ, so later moves are not paired.

## Run on Windows

Use the same CUDA Python as QwenMotorCircuit.

```powershell
python3.13 -m pip install -r requirements.txt
python3.13 lilbud2.py            # watch
python3.13 lilbud2.py --play     # you take lane one with the arrow keys
python3.13 lilbud2.py --demo     # graphics only: scripted stand-ins, no Qwen
```

`--speed 400` changes the pace (milliseconds between moves). `--window 1920x1080` sets the window size; the picture scales. `--seed` picks a different set of layouts.

In `--play` the forest waits for you: every key you press moves all four creatures once. Up or W steps forward, Left/Right or A/D turn in place, Down or S waits.

| Key | Action |
|---|---|
| Space or P | Pause / resume |
| N | One move while paused |
| + / - | Faster / slower |
| 1 to 5 | Jump to a room |
| R | Retry the room |
| Esc | Quit |

## The rooms

| # | Room | What makes it hard |
|---|---|---|
| 1 | Fruit Fork | Apple one way, purple mushroom the other. Sides swap between matches. |
| 2 | Glass Gap | The apple is visible through glass straight ahead. The gap is at one end. |
| 3 | Key Hunt | The gate is locked until the key is picked up in a side branch. |
| 4 | U-Turn | The apple sits in a cup of trees that opens away from you. |
| 5 | Reversal Meadow | The rewarding mushroom color flips after 2 to 5 picks, without warning. |

Every layout is mirrored at random per match. Points: apple or gate +100 plus 2 per unused move, key +30, good mushroom +25, bad mushroom −10, purple mushroom −50, each bump −2. Each room has a move limit. A creature that gets stuck stays stuck; there is no anti-repeat filter.

## What the panels show

* **MOVE** and four bars. For Qwen Says the bars are its preference over the four action words. For the imagining lanes they are yes-minus-no for each imagined move.
* **SEES** is the exact text the lane received: Ahead / Left / Right rays, nothing else. No coordinates, no map.
* **first-token instinct** is Qwen's actual top next token before we restrict it to the action words. It is often not an action at all.

## Logs

Every run writes `runs/<time>/steps.jsonl` (each lane's observation, scores, move and outcome) and `summary.json` (room results and match totals). For numbers without the window:

```powershell
python3.13 lilbud2.py --headless --matches 3
```

## School: grade every method in one go

```powershell
python3.13 school.py            # about 10-15 minutes
python3.13 school.py --quick    # about 5 minutes
```

It writes `runs/school-<time>/school_report.json`. Every class drives the same held-out rooms (6 exam seeds, mirrored layouts), one at a time, no racing:

| Class | How it chooses |
|---|---|
| map_reflex | Shortest route with the whole map (upper bound) |
| eyes_reflex | Hand-written rules on the three rays only (the fair rival) |
| random | Uniform over the four moves (floor) |
| text_probe | Linear readout trained on the ray text as numbers, no Qwen (control) |
| qwen_say / qwen_say_centered | Top action word, raw and minus each word's average score |
| qwen_imagine / qwen_relay_off | Yes-minus-no per imagined move, relay heads intact / muted |
| qwen_probe_L6 ... L22 | Linear readout trained on Qwen's block state of the scene |

The probes are the only thing trained: imitation of map_reflex on separate seeds, then two DAgger rounds where the probe drives and the teacher labels the scenes it reaches. Qwen stays frozen. If `qwen_probe` does no better than `text_probe`, Qwen's reading of the scene adds nothing the plain text doesn't already give.

## Honest notes

* This is a show built on research code. Rooms and seeds repeat, so a match is a demonstration, not a statistical test.
* The relay heads are muted only while the imagining lane asks its questions; the hooks are removed before the next call. Whether those heads matter for navigation is exactly what the split marker lets you watch.
* Context from QwenMotorCircuit Round 5: when the model finishes "…turn to the", it picks the mirrored side 0/16 times correctly; "…turn toward the" gets 14/16. None of the lanes here use either phrase; they answer with a single action word or a yes/no.

Offline checks: `python3.13 -m unittest -v test_lilbud2` (map solvability, observation contents, the relay hooks on a tiny random Qwen3, a full stand-in match). They say nothing about the real model's skill.
