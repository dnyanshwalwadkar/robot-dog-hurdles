"""One brain for every skill. Eleven specialists teach it, and a switch tells it which skill to do.

  python -m robodog.skills.all_in_one train [out.pt]        about 20 minutes
  python -m robodog.skills.all_in_one test

This is called policy distillation. The pupil moves the robot itself, so it gets into its own kinds
of trouble, and at every moment it is told what the
specialist would do there (DAgger, Ross et al., 2011). Copying only the specialists' own flawless
runs would leave it helpless after its first mistake."""

import json
import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from torch import nn

from robodog.core.env import DogEnv
from robodog.skills.skills import EXTRA, SKILLS

NAMES = (
    "walk",
    "steer",
    "gaps",
    "slopes",
    "run",
    "getup",
    "onebrain",
    "tricks",
    "carry",
    "crawl",
    "backflip",
)
SHOW = dict(
    walk="Walk over obstacles",
    steer="Steer",
    gaps="Leap across gaps",
    slopes="Slopes and ice",
    run="Run",
    getup="Get up after a fall",
    onebrain="Walk and jump, mixed course",
    tricks="Stand, spin, dance",
    carry="Carry a load",
    crawl="Crawl",
    backflip="Backflip",
)
teacher = lambda n: (
    PPO.load(
        "trained/policy.zip" if n == "walk" else f"trained/skills/{n}.zip", device="cpu"
    ).policy
)


class AllInOne(nn.Module):
    """105 senses + which skill (11 numbers) -> 12 joint corrections. 178,000 numbers, about a
    quarter of what the eleven specialists have together."""

    def __init__(self, wide=(384, 256, 128)):
        super().__init__()
        d = 97 + EXTRA + len(NAMES)
        L = []
        for w in wide:
            L += [nn.Linear(d, w), nn.ELU()]
            d = w
        self.net = nn.Sequential(*L, nn.Linear(d, 12))
        self.register_buffer("mean", torch.zeros(97 + EXTRA + len(NAMES)))
        self.register_buffer("std", torch.ones(97 + EXTRA + len(NAMES)))

    def forward(self, x):
        return self.net(((x - self.mean) / self.std).clamp(-8, 8))


def world(n, count, level=None, seed=0):
    return (
        DogEnv(count, level=level, seed=seed)
        if n == "walk"
        else SKILLS[n][0](count, level=level, seed=seed)
    )


def dress(o, i):
    x = np.zeros((len(o), 97 + EXTRA + len(NAMES)), np.float32)
    x[:, : o.shape[1]] = o
    x[:, 97 + EXTRA + i] = 1
    return x


HARD = dict(
    walk=112, onebrain=128, carry=64
)  # these need more practice robots than the others (40)


def train(out, rounds=170, steps=48):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    r = np.random.default_rng(0)
    T = [teacher(n) for n in NAMES]
    E = [world(n, HARD.get(n, 40), seed=i) for i, n in enumerate(NAMES)]
    O = []
    for e in E:
        e.level[:] = r.uniform(0.3, 1, e.num_envs)
        O.append(e.reset())
    size = 900_000
    X, Y, k, full = (
        np.zeros((size, 97 + EXTRA + len(NAMES)), np.float32),
        np.zeros((size, 12), np.float32),
        0,
        False,
    )
    net = AllInOne()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    t = time.time()
    for round_ in range(rounds):
        own = min(1.0, round_ / 8)  # at first the specialists drive, then the pupil more and more
        with torch.no_grad():
            for _ in range(steps):
                if k + 800 > size:
                    k, full = 0, True
                for i, e in enumerate(E):
                    each = e.num_envs
                    if round_ and r.random() < 0.002:
                        e.level[:] = r.uniform(0.3, 1, each)
                    want = T[i]._predict(torch.as_tensor(O[i]), True).numpy().clip(-5, 5)
                    x = dress(O[i], i)
                    X[k : k + each], Y[k : k + each] = x, want
                    k += each
                    a = np.where(
                        (np.arange(each) / each < own)[:, None],
                        net(torch.from_numpy(x)).numpy(),
                        want,
                    )
                    O[i] = e.step(a)[0]
        n = size if full else k
        if round_ == 0:
            net.mean[:] = torch.from_numpy(X[:n].mean(0))
            net.std[:] = torch.from_numpy(X[:n].std(0).clip(0.05))
            net.mean[97 + EXTRA :] = 0
            net.std[97 + EXTRA :] = 1
        for g in opt.param_groups:
            g["lr"] = 1e-3 * 0.5 * (1 + np.cos(np.pi * round_ / rounds)) + 2e-5
        L = 0
        m = 90 if round_ < rounds - 6 else 400
        for _ in range(m):
            i = r.integers(0, n, 2048)
            loss = nn.functional.smooth_l1_loss(
                net(torch.from_numpy(X[i])), torch.from_numpy(Y[i]), beta=0.5
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            L += loss.item() / m
        if round_ % 5 == 4:
            print(
                f"round {round_ + 1}/{rounds} {time.time() - t:.0f}s difference {L:.4f}", flush=True
            )
            torch.save(net.state_dict(), out)
    torch.save(net.state_dict(), out)


def load(path="trained/skills/all_in_one.pt"):
    net = AllInOne()
    net.load_state_dict(torch.load(path))
    return net.eval()


def test(net, n=100):
    """Every skill at full difficulty: how many points compared with its specialist, and how often
    each falls."""
    out = {}
    for i, name in enumerate(NAMES):
        q = {}
        T = teacher(name)
        for who, act in (
            ("specialist", lambda o: T._predict(torch.as_tensor(o), True).numpy()),
            ("one_brain", lambda o: net(torch.from_numpy(dress(o, i))).numpy()),
        ):
            e = world(name, n, 1.0, 77)
            o = e.reset()
            pts, alive, fell, done_ok = np.zeros(n), np.ones(n, bool), 0, 0
            with torch.no_grad():
                for _ in range(1200):
                    o, r, d, _ = e.step(act(o))
                    pts[alive] += r[alive]
                    if d.any():
                        s = e.stats[-int(d.sum()) :]
                        for j, x in zip(np.flatnonzero(d), s):
                            if alive[j]:
                                fell += x[3]
                                done_ok += x[2]
                    alive &= ~d
                    if not alive.any():
                        break
            q[who] = dict(
                points=float(pts.mean()),
                fell=round(100 * float(fell) / n),
                finished=round(100 * float(done_ok) / n),
            )
        out[name] = dict(
            share_of_points=round(100 * q["one_brain"]["points"] / q["specialist"]["points"]),
            **{f"{w}_{k}": v[k] for w, v in q.items() for k in ("fell", "finished")},
        )
        print(name, out[name], flush=True)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2] if len(sys.argv) > 2 else "my_all_in_one.pt")
    else:
        torch.set_num_threads(1)
        json.dump(test(load(*sys.argv[2:3])), open("trained/skills/all_in_one.json", "w"), indent=1)
