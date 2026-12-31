"""Test a trained policy on brand-new random courses.

python -m robodog.walk.evaluate [policy.zip]"""

import json
import sys

import numpy as np
from stable_baselines3 import PPO

from robodog.core.env import DogEnv


def run(model, kind, level, n=100, seed=12345, secs=30):
    e = DogEnv(n, kinds=[kind], level=level, seed=seed, max_seconds=secs, noise=True)
    o = e.reset()
    first = {}
    while len(first) < n:
        a, _ = model.predict(o, deterministic=True)
        o, _, d, _ = e.step(a)
        for i, s in zip(np.flatnonzero(d), e.stats[-d.sum() :] if d.any() else []):
            first.setdefault(i, s)
    s = list(first.values())
    return dict(
        finished=sum(x[2] for x in s),
        fell=sum(x[3] for x in s),
        of=n,
        seconds=float(np.mean([x[5] for x in s if x[2]] or [0]) * 0.02),
    )


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "trained/policy.zip"
    m = PPO.load(path, device="cpu")
    res = {}
    for k in ["flat", "hurdles", "blocks", "stairs", "mixed"]:
        for d in [1.0] if k == "flat" else [0.25, 0.5, 0.75, 1.0]:
            r = run(m, k, d)
            res[f"{k}@{d}"] = r
            print(
                f"{k:8s} difficulty {d:.2f}: finished {r['finished']:3d}/{r['of']}  fell {r['fell']:3d}",
                flush=True,
            )
    json.dump(res, open(path.replace(".zip", "_eval.json"), "w"), indent=1)
