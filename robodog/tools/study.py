"""Was it luck? Train the walking brain several times from nothing, with and without one ingredient.

  python -m robodog.tools.study [steps] [repeats]

One good training run proves little: another start can end differently. So every recipe is trained
with several random starts, and every result is kept,
the failures too. Output: trained/study.json and media/graphs/study.png."""

import json
import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from robodog.core.env import DogEnv

KINDS = ["flat"] + ["hurdles", "blocks", "stairs"] * 3
RECIPES = {"full recipe": {}, "no difficulty ladder": dict(ladder=False)}


def score(model, level, n=90):
    e = DogEnv(n, kinds=["hurdles", "blocks", "stairs"], level=level, seed=4242)
    o = e.reset()
    first = {}
    while len(first) < n:
        o, _, d, _ = e.step(model.predict(o, deterministic=True)[0])
        for i, s in zip(np.flatnonzero(d), e.stats[-int(d.sum()) :] if d.any() else []):
            first.setdefault(int(i), s)
    return round(100 * float(np.mean([s[2] for s in first.values()])))


def one(seed, steps, ladder=True):
    torch.manual_seed(seed)
    e = DogEnv(256, kinds=KINDS, seed=seed, level=None if ladder else 1.0)
    curve = []

    class Watch(BaseCallback):
        next = 0

        def _on_step(self):
            return True

        def _on_rollout_end(self):
            if self.num_timesteps >= self.next:
                self.next += steps / 6
                curve.append((self.num_timesteps, score(self.model, 0.4, 45)))

    m = PPO(
        "MlpPolicy",
        e,
        device="cpu",
        seed=seed,
        learning_rate=lambda f: 1e-4 + 4e-4 * f,
        n_steps=24,
        batch_size=1536,
        n_epochs=5,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.002,
        vf_coef=0.5,
        max_grad_norm=1.0,
        target_kl=0.03,
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 128], vf=[256, 128]),
            activation_fn=torch.nn.ELU,
            log_std_init=-0.3,
        ),
    )
    e.seed = lambda *a: None
    m.learn(steps, callback=Watch())
    curve.append((steps, score(m, 0.4)))
    return dict(seed=seed, curve=curve, at_40_percent=curve[-1][1], at_70_percent=score(m, 0.7))


if __name__ == "__main__":
    torch.set_num_threads(2)
    steps = int(float(sys.argv[1])) if len(sys.argv) > 1 else 3_000_000
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    out = {}
    for k in range(n):
        for name, kw in RECIPES.items():
            t = time.time()
            out.setdefault(name, []).append(one(k, steps, **kw))
            print(name, out[name][-1], f"{time.time() - t:.0f}s", flush=True)
            json.dump(dict(steps=steps, runs=out), open("trained/study.json", "w"), indent=1)
