"""How hard a push can each brain take?

  python -m robodog.pushes.push_test [walk steer ...] [--dir trained]
Each robot gets one sudden push while it is moving. It passes if it is still on its feet 3 seconds
later.
Push strength is the speed the push adds to the whole 15 kg body, in metres per second."""

import argparse
import json
import types

import numpy as np
import torch

torch.set_num_threads(1)
from stable_baselines3 import PPO

from robodog.core.env import DogEnv
from robodog.jumping import jump
from robodog.skills import skills, skills_more
from robodog.skills.skills import SKILLS

SIDES = {
    "left": (0, 1),
    "right": (0, -1),
    "front": (-1, 0),
    "back": (1, 0),
}  # "front" pushes it backwards
FILES = {"walk": "policy.zip", "jump": "jump.zip"}
WORLD = {
    "walk": (DogEnv, ["flat"]),
    "jump": (jump.JumpEnv, ["flat"]),
    "onebrain": (skills_more.OneBrain, ["flat"]),
    "slopes": (skills.Slopes, ["ice"]),
    "tricks": (skills_more.Tricks, ["spin", "dance"]),
    "carry": (skills_more.Carry, ["flat"]),
}

LEVEL = {
    "gaps": 0.6,
    "slopes": 0.6,
    "crawl": 0.6,
}  # course difficulty; the others are pushed on flat ground


def make(name, n, seed, **k):
    cls, kinds = WORLD.get(name, (SKILLS.get(name, (None,))[0], None))
    e = cls(
        n,
        kinds=kinds or list(cls.kinds_),
        level=k.pop("level", 0.0),
        seed=seed,
        max_seconds=99,
        **k,
    )
    if name in ("steer", "real"):
        e.fixed_severity = 0.0
    return e


def survive(brain, name, strength, side, n=200, seed=77, level=None):
    e = make(name, n, seed, level=LEVEL.get(name, 0.0) if level is None else level)
    r = np.random.default_rng(seed)
    when = r.integers(75, 125, n)
    step = [0]
    d = np.array(SIDES[side], float) * strength

    def shove(self):
        k = when == step[0]
        if k.any():
            q = self.qpos[k, 3:7]
            yaw = np.arctan2(
                2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2)
            )
            c, s = np.cos(yaw), np.sin(yaw)
            v = np.stack([c * d[0] - s * d[1], s * d[0] + c * d[1]], -1)
            self.qvel[k, :2] += v
            if name == "carry":
                i = 1 + self.nq + 18
                self.state[k, i : i + 2] += v  # the load is pushed too
        step[0] += 1

    e._shove = types.MethodType(shove, e)
    o = e.reset()
    bad, early = np.zeros(n, bool), np.zeros(n, bool)
    for k in range(280):
        o, _, done, _ = e.step(brain(o))
        fell = (
            done
            & np.array([s[3] for s in e.stats[-done.sum() :]] + [False] * n)[
                np.maximum(np.cumsum(done) - 1, 0)
            ]
            if done.any()
            else done
        )
        gone = done & (k < when)
        early |= gone & ~bad
        bad |= fell & (k >= when) & (k <= when + 150) & ~early
    ok = ~early
    return round(100 * (1 - bad[ok].mean())) if ok.any() else None


def load(path):
    m = PPO.load(path, device="cpu")
    n = m.observation_space.shape[0]
    return lambda o: m.predict(o[:, :n], deterministic=True)[0]


def path(name, folder="trained"):
    return f"{folder}/{FILES[name]}" if name in FILES else f"{folder}/skills/{name}.zip"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("brains", nargs="*")
    p.add_argument("--dir", default="trained")
    p.add_argument("--strengths", default="0.5,1.0,1.5,2.0")
    p.add_argument("--save")
    p.add_argument("--n", type=int, default=100)
    a = p.parse_args()
    S = [float(x) for x in a.strengths.split(",")]
    res = {}
    for b in a.brains or [
        "walk",
        "jump",
        "steer",
        "real",
        "onebrain",
        "run",
        "crawl",
        "slopes",
        "carry",
        "tricks",
    ]:
        f = load(path(b, a.dir))
        res[b] = {str(s): {k: survive(f, b, s, k, a.n) for k in SIDES} for s in S}
        print(
            f"{b:9s}",
            "   ".join(f"{s} m/s: " + "/".join(str(v) for v in res[b][str(s)].values()) for s in S),
            flush=True,
        )
    if a.save:
        json.dump(res, open(a.save, "w"), indent=1)
