# Model weights

Every trained brain is in this repository as an ordinary file. Cloning the project gets you all of them: there is nothing extra to download.

| File | Brain | For | Network | Size |
|---|---|---|---|---|
| [`trained/policy.zip`](../trained/policy.zip) | Walker | Part 1: hurdles, blocks, stairs | 97 → 256 → 128 → 12 | 1.6 MB |
| [`trained/jump.zip`](../trained/jump.zip) | Jumper | Part 2: boxes and walls | 97 → 256 → 128 → 12 | 1.6 MB |
| [`trained/one_minute.zip`](../trained/one_minute.zip) | One-minute walker | Part 1 after about a minute, for comparison | 97 → 256 → 128 → 12 | 1.6 MB |
| [`trained/untrained.zip`](../trained/untrained.zip) | Untrained | Before any training | 97 → 256 → 128 → 12 | 0.5 MB |
| [`trained/skills/steer.zip`](../trained/skills/steer.zip) | Steering | Skill 1 | 105 → 256 → 128 → 12 | 1.6 MB |
| [`trained/skills/gaps.zip`](../trained/skills/gaps.zip) | Gap jumper | Skill 2 | 105 → 256 → 128 → 12 | 1.6 MB |
| [`trained/skills/slopes.zip`](../trained/skills/slopes.zip) | Slopes and ice | Skill 3 | 105 → 256 → 128 → 12 | 1.6 MB |
| [`trained/skills/run.zip`](../trained/skills/run.zip) | Runner | Skill 4 | 105 → 256 → 128 → 12 | 1.6 MB |
| [`trained/skills/getup.zip`](../trained/skills/getup.zip) | Getting up | Skill 5 | 105 → 256 → 128 → 12 | 1.6 MB |
| [`trained/skills/onebrain.zip`](../trained/skills/onebrain.zip) | One brain | Skill 6 | 105 → 256 → 128 → 12 | 1.6 MB |
| [`trained/skills/tricks.zip`](../trained/skills/tricks.zip) | Tricks | Skill 7: stand, spin, dance | 105 → 256 → 128 → 12 | 1.6 MB |
| [`trained/skills/carry.zip`](../trained/skills/carry.zip) | Load carrier | Skill 8 | 105 → 256 → 128 → 12 | 1.6 MB |
| [`trained/skills/crawl.zip`](../trained/skills/crawl.zip) | Crawler | Skill 9 | 105 → 256 → 128 → 12 | 1.6 MB |
| [`trained/skills/real.zip`](../trained/skills/real.zip) | Ready for reality | Skill 12 | 105 → 256 → 128 → 12 | 1.6 MB |
| [`trained/skills/backflip.zip`](../trained/skills/backflip.zip) | Backflip | Skill 13 | 105 → 256 → 128 → 12 | 1.6 MB |
| [`trained/skills/navigator.zip`](../trained/skills/navigator.zip) | Navigator | Skill 10, together with Steering | 105 → 128 → 128 → 3 | 0.6 MB |
| [`trained/skills/camera.pt`](../trained/skills/camera.pt) | Camera walker | Skill 11 | 192 pixels + 49 senses, GRU memory of 192 → 12 | 1.0 MB |
| [`trained/vision/detector.pt`](../trained/vision/detector.pt) | Object detector | Part 6 | 224 × 160 picture → 9 convolution layers → boxes, 441,000 numbers | 1.8 MB |
| [`trained/arm/act.pt`](../trained/arm/act.pt) | Picks up by sight (ACT) | Part 8 | Two 96 × 96 pictures + 9 senses → transformer → 20 × 6, 2.2 million numbers | 8.9 MB |
| [`trained/arm/laden.zip`](../trained/arm/laden.zip) | Legs under an arm | Part 8 | 105 → 256 → 128 → 12 | 1.6 MB |
| [`trained/skills/sensors.pt`](../trained/skills/sensors.pt) | Walker with real senses only | Part 7 | 45 senses + 24 × 16 depth picture, GRU memory of 224 → 12 | 1.4 MB |
| [`trained/robust/policy.zip`](../trained/robust/policy.zip) | Walker, practised with varied physics | Part 7 | 97 → 256 → 128 → 12 | 1.6 MB |
| [`trained/skills/dog.zip`](../trained/skills/dog.zip) | Moves like a real dog | Part 9 | 105 → 256 → 128 → 12 | 1.6 MB |
| [`trained/skills/all_in_one.pt`](../trained/skills/all_in_one.pt) | One brain for eleven skills | Part 9 | 116 → 384 → 256 → 128 → 12 | 0.7 MB |
| [`trained/humanoid/g1.zip`](../trained/humanoid/g1.zip) | Humanoid | Part 9 | 137 → 256 → 128 → 29 | 1.9 MB |

The walker, the jumper and nine of the Part 3 brains had extra practice against pushes in [Part 4](4_PUSHES.md). Their originals are in [`trained/before_push/`](../trained/before_push).

The `.zip` files are Stable-Baselines3 PPO models. They also hold the training state, so you can continue training from them. The `.pt` file is a PyTorch state dictionary.

The browser lab uses its own copies in [`docs/brains/`](../docs/brains), with the same weights in a format JavaScript can read. After retraining, `python -m robodog.tools.export_skills` refreshes them.

## Load one

```python
from stable_baselines3 import PPO

brain = PPO.load("trained/skills/gaps.zip", device="cpu")
action, _ = brain.predict(observation, deterministic=True)  # 105 numbers in, 12 out
```

```python
import torch
from robodog.skills import camera

net = camera.Student()
net.load_state_dict(torch.load("trained/skills/camera.pt"))
```

The 97 basic senses are described in [Walking guide](1_WALKING.md). Part 3 brains get 8 more, such as the steering order or the distance to the next bar. They are defined in [`skills.py`](../robodog/skills/skills.py) and [`skills_more.py`](../robodog/skills/skills_more.py).

## Where the training history is

| What | Where |
|---|---|
| Logs, one CSV per skill | [`trained/logs/`](../trained/logs) |
| Graphs | [`media/training/`](../media/training), drawn by [`plot_training.py`](../robodog/tools/plot_training.py) |
| Test results | [`trained/skills/results.json`](../trained/skills/results.json), `trained/jump_eval.json`, `trained/policy_eval.json`, `trained/push_after.json` |

Apart from the originals in `trained/before_push/`, only the final brains are kept, not every checkpoint along the way.
