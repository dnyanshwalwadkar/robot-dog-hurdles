"""Part 2 test: how high can it jump, and is it really a jump?
  python -m robodog.jumping.evaluate_jump [policy.zip] [--runs 100] [--heights 0.2,0.3,0.4,0.5]
A run counts as finished only if the robot gets past all three obstacles without falling.
"""

import argparse
import json

import numpy as np
from stable_baselines3 import PPO

from robodog.jumping.jump import MAX_BOX, MAX_WALL, MIN_H, JumpEnv


def run(model, kind, h, n=100, seed=54321, secs=25):
    level = (h - MIN_H) / ((MAX_BOX if kind == "boxes" else MAX_WALL) - MIN_H)
    e = JumpEnv(n, kinds=[kind], level=level, seed=seed, max_seconds=secs)
    o = e.reset()
    first, best, jumped = {}, np.zeros(n), []
    while len(first) < n:
        a, _ = model.predict(o, deterministic=True)
        before = e.next.copy()
        o, _, d, _ = e.step(a)
        best = np.maximum(best, e.air)  # longest time with nothing touching the ground
        for i in np.flatnonzero((e.next > before) & ~d):
            if i not in first:
                jumped.append(best[i])
            best[i] = 0
        best[d] = 0
        for i, s in zip(np.flatnonzero(d), e.stats[-d.sum() :] if d.any() else []):
            first.setdefault(i, s)
    s = list(first.values())
    return dict(
        height=h,
        finished=int(sum(x[2] for x in s)),
        fell=int(sum(x[3] for x in s)),
        of=n,
        obstacles_cleared=len(jumped),
        airborne=round(float(np.mean(np.array(jumped) >= 0.1)), 2) if jumped else 0,
        air_seconds=round(float(np.mean(jumped)), 2) if jumped else 0,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("policy", nargs="?", default="trained/jump.zip")
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--heights", default="0.2,0.3,0.4,0.5")
    p.add_argument("--save")
    a = p.parse_args()
    m = PPO.load(a.policy, device="cpu")
    res = {}
    for kind in ("boxes", "walls"):
        for h in map(float, a.heights.split(",")):
            r = run(m, kind, h, a.runs)
            res[f"{kind}@{h}"] = r
            print(
                f"{kind} {h * 100:3.0f} cm: finished {r['finished']:3d}/{r['of']}, fell {r['fell']:3d} | cleared {r['obstacles_cleared']} obstacles, "
                f"all feet off the ground 0.1 s+ in {r['airborne'] * 100:.0f}% (average {r['air_seconds']:.2f} s)",
                flush=True,
            )
    if a.save:
        json.dump(res, open(a.save, "w"), indent=1)
