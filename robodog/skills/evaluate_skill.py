"""Test skills on new random situations.

  python -m robodog.skills.evaluate_skill steer gaps ...   (or: all)
Where it makes sense, the older brain the skill grew from takes the same test, for comparison."""

import json
import os
import sys

import numpy as np
import torch
from stable_baselines3 import PPO

torch.set_num_threads(1)
from robodog.skills import skills

DIR = "trained/skills"


def brain(path):
    m = PPO.load(path, device="cpu")
    n = m.observation_space.shape[0]
    return lambda o: m.predict(o[:, :n], deterministic=True)[
        0
    ]  # older brains ignore the extra senses


def skill(name):
    return brain(f"{DIR}/{name}.zip")


def runs(b, cls, n=200, level=1.0, kinds=None, seed=9001, secs=None, prep=None):
    """First run of each robot -> (finished %, fell %, average seconds)."""
    e = cls(n, level=level, seed=seed, kinds=kinds, **({"max_seconds": secs} if secs else {}))
    prep and prep(e)
    o = e.reset()
    first = {}
    while len(first) < n:
        o, _, d, _ = e.step(b(o))
        for i, s in zip(np.flatnonzero(d), e.stats[-d.sum() :] if d.any() else []):
            first.setdefault(i, s)
    s = list(first.values())
    return (
        round(100 * np.mean([x[2] for x in s])),
        round(100 * np.mean([x[3] for x in s])),
        round(float(np.mean([x[5] for x in s if x[2]] or [0])) * 0.02, 1),
    )


def steer(cls=skills.Steer, name="steer", prep=None, n=40):
    out = {}
    b = skill(name)
    for label, c in {
        "stand still": (0, 0, 0),
        "walk 0.5": (0.5, 0, 0),
        "walk 1.0": (1, 0, 0),
        "back 0.5": (-0.5, 0, 0),
        "sideways 0.3": (0, 0.3, 0),
        "turn 1.0": (0, 0, 1.0),
        "walk 0.6 + turn 0.8": (0.6, 0, 0.8),
    }.items():
        e = cls(n, level=1.0, seed=5, max_seconds=99)
        e.auto = False
        prep and prep(e)
        e.draw = lambda i: e.command(i, np.array(c, float))
        o = e.reset()
        V = []
        bad = np.zeros(n, bool)
        for k in range(400):
            o, _, d, _ = e.step(b(o))
            bad |= d
            if k > 100:
                p = e.qpos
                q = p[:, 3:7]
                yaw = np.arctan2(
                    2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
                    1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2),
                )
                v = e.qvel
                V.append(
                    np.stack(
                        [
                            np.cos(yaw) * v[:, 0] + np.sin(yaw) * v[:, 1],
                            -np.sin(yaw) * v[:, 0] + np.cos(yaw) * v[:, 1],
                            v[:, 5],
                        ],
                        -1,
                    )
                )
        a = np.mean(V, 0)[~bad].mean(0) if (~bad).any() else np.zeros(3)
        out[label] = dict(asked=c, got=[round(float(x), 2) for x in a], fell=int(100 * bad.mean()))
    return out


def gaps():
    f = lambda w: (w - skills.Gaps.MIN) / (skills.Gaps.MAX - skills.Gaps.MIN)
    return {
        f"{int(w * 100)} cm": dict(
            new=runs(skill("gaps"), skills.Gaps, level=f(w)),
            old=runs(brain("trained/before_push/jump.zip"), skills.Gaps, 100, level=f(w)),
        )
        for w in (0.2, 0.4, 0.6, 0.7, 0.8, 0.9)
    }


def slopes():
    out = {}
    for a in (10, 20, 28):
        out[f"{a} degree ramp"] = dict(
            new=runs(skill("slopes"), skills.Slopes, level=(a - 5) / 23, kinds=["ramps"]),
            old=runs(
                brain("trained/before_push/policy.zip"),
                skills.Slopes,
                100,
                level=(a - 5) / 23,
                kinds=["ramps"],
            ),
        )
    for g in (0.3, 0.2, 0.12):
        l = np.log(g / 0.8) / np.log(0.12 / 0.8)
        out[f"ice, grip {g}"] = dict(
            new=runs(skill("slopes"), skills.Slopes, level=l, kinds=["ice"]),
            old=runs(
                brain("trained/before_push/policy.zip"), skills.Slopes, 100, level=l, kinds=["ice"]
            ),
        )
    return out


def run():
    e = skills.Run(100, level=1.0, seed=5)
    b = skill("run")
    o = e.reset()
    V, Q, bad = [], [], np.zeros(100, bool)
    for k in range(480):
        o, _, d, _ = e.step(b(o))
        bad |= d
        if k > 200:
            V.append(e.qvel[:, 0].copy())
            Q.append(np.abs(e.qvel[:, 6:]).max(1))
    return dict(
        speed=round(float(np.mean(V, 0)[~bad].mean()), 2),
        fell=int(bad.sum()),
        joint_speed_99=round(float(np.percentile(Q, 99)), 1),
        old_speed=0.7,
    )


def getup():
    out = {}
    for name, tilt in (("tipped 54 to 180 degrees", 1.0), ("tipped 33 to 110 degrees", 0.5)):
        b = skill("getup")
        e = skills.GetUp(300, level=tilt, seed=5, max_seconds=99)
        o = e.reset()
        ok = []
        for k in range(224):
            o = e.step(b(o))[0]
            q = e.qpos
            ok.append((1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2) > 0.9) & (q[:, 2] > 0.2))
        ok = np.array(ok)
        end = ok[-25:].all(0)
        t = np.array([np.max(np.flatnonzero(~ok[:, i]), initial=0) for i in range(300)]) * 0.02
        out[name] = dict(
            standing=round(100 * end.mean()),
            median_seconds=round(float(np.median(t[end])), 1) if end.any() else None,
        )
    return out


TESTS = {k: globals()[k] for k in ("steer", "gaps", "slopes", "run", "getup")}
if __name__ == "__main__":
    from robodog.skills import skill_tests_more

    TESTS.update(skill_tests_more.TESTS)
    names = list(TESTS) if sys.argv[1:] == ["all"] else sys.argv[1:]
    f = f"{DIR}/results.json"
    res = json.load(open(f)) if os.path.exists(f) else {}
    for n in names:
        res[n] = TESTS[n]()
        print(n)
        [print("  ", k, v) for k, v in res[n].items()]
        json.dump(res, open(f, "w"), indent=1)
