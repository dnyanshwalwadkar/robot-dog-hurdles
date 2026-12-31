"""Walk with only the senses a real robot has.

The Part 1 brain is told its exact speed, its exact position in the lane and the exact ground
height. No real robot knows those. This one gets:
  a gyro and a gravity direction, joint angles and speeds, its own last order, a heading from the
  gyro that slowly drifts, and a small depth camera
All of it noisy and late, on a robot whose weight, grip and motors are never quite the same. The
Part 1 brain is the teacher. The student has a memory,
and must work out its own speed and the ground from what it has felt and seen: that's the
"privileged teacher, sensor-only student" method.

  python -m robodog.realism.sensors_only train my_sensors.pt        about an hour
  python -m robodog.realism.sensors_only test [file.pt]"""

import json
import sys
import time

import mujoco
import numpy as np
import torch
from stable_baselines3 import PPO
from torch import nn

from robodog.core.env import DogEnv
from robodog.skills.camera import TILT, photo

W, H, EVERY = 24, 16, 5  # 24 x 16 depth pixels, 10 pictures a second
_u, _v = np.meshgrid(
    np.tan(np.radians(35)) * np.linspace(-1, 1, W), np.tan(np.radians(29)) * np.linspace(-1, 1, H)
)
_c, _s = np.cos(TILT), np.sin(TILT)
RAY = np.stack([np.ones_like(_u), -_u, -_v], -1).reshape(-1, 3) @ np.array(
    [[_c, 0, -_s], [0, 1, 0], [_s, 0, _c]]
)
KEEP = np.r_[
    3:10, 11:49
]  # what is left of the 49 body senses: no speed (0 to 2), no position in the lane (10)
NOISE = np.r_[
    [0.05] * 3, [0.03] * 3, 0.0, [0.02] * 12, [0.075] * 12, [0.0] * 14
]  # typical errors: gyro, gravity, (heading drifts instead), joints


class World(DogEnv):
    """Part 1's courses on an imperfect robot. severity 0 is the clean simulator, 1 the full mix."""

    severity = 1.0

    def __init__(self, n, **k):
        super().__init__(n, **k)
        m = self.models[0]
        self.b = m.body("base").id
        self.m0, self.i0, self.g0, self.b0, self.f0 = (
            m.body_mass[self.b],
            m.body_inertia[self.b].copy(),
            m.actuator_gainprm.copy(),
            m.actuator_biasprm.copy(),
            m.actuator_forcerange.copy(),
        )
        self.feet = [m.geom(x).id for x in ("FL", "FR", "RL", "RR")]
        self.fr0 = m.geom_friction[self.feet[0], 0]
        self.scratch = mujoco.MjData(m)
        self.late = np.zeros(n, bool)
        self.old = np.zeros((n, 12))
        self.bias = np.zeros((n, 45))
        self.drift = np.zeros((n, 2))
        self.ready = True

    def _reset_one(self, i):
        super()._reset_one(i)
        if not getattr(self, "ready", False):
            return
        r, m, s = self.rng, self.models[i], self.severity
        k = (self.m0 + s * r.uniform(-1, 2)) / self.m0
        m.body_mass[self.b] = self.m0 * k
        m.body_inertia[self.b] = self.i0 * k
        mujoco.mj_setConst(m, self.scratch)
        w = 1 - s * r.uniform(0, 0.15)
        m.actuator_gainprm[:] = self.g0 * w
        m.actuator_biasprm[:] = self.b0 * w
        m.actuator_forcerange[:] = self.f0 * w
        m.geom_friction[self.feet, 0] = self.fr0 * (1 - s * r.uniform(-0.2, 0.35))
        self.late[i] = r.random() < 0.5 * s
        self.old[i] = 0
        self.bias[i] = NOISE * s * r.normal(size=45) * 0.7
        self.drift[i] = 0, s * r.normal() * 0.01

    def step_async(self, a):
        a = np.clip(a, -5, 5).astype(float)
        super().step_async(np.where(self.late[:, None], self.old, a))
        self.old = a  # half of them act 20 ms late

    def body(self, o):
        """The 45 body senses, as a real robot would measure them."""
        s = self.severity
        self.drift[:, 0] += (
            self.drift[:, 1] * 0.02 + s * self.rng.normal(size=self.num_envs) * 0.0004
        )
        b = o[:, KEEP] + self.bias + s * NOISE * self.rng.normal(size=(self.num_envs, 45))
        b[:, 6] += 2 * self.drift[:, 0]
        return b.astype(np.float32)

    def camera(self, covered=False, who=slice(None)):
        p = self.packed[who].copy()
        p[..., 0] = np.where(covered, -100, p[..., 0])
        p = photo(self.qpos[who], p, RAY)
        return np.clip(
            p
            + self.severity
            * (
                self.rng.normal(size=p.shape) * 0.01 * (1 + p)
                + (self.rng.random(p.shape) < 0.01) * 0.5
            ),
            0,
            1,
        ).astype(np.float32)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.eye = nn.Sequential(nn.Linear(W * H, 160), nn.ELU(), nn.Linear(160, 64), nn.ELU())
        self.memory = nn.GRU(64 + 45, 224, batch_first=True)
        self.act = nn.Sequential(nn.Linear(224 + 45, 160), nn.ELU(), nn.Linear(160, 12))
        self.guess = nn.Linear(
            224, 48 + 4
        )  # guesses: ground height at 48 points, speed, place in the lane

    def forward(self, b, x, h=None):
        m, h = self.memory(torch.cat([self.eye(1 - x), b], -1), h)
        return self.act(torch.cat([m, b], -1)), self.guess(m), h


def truth(o):
    return np.concatenate([o[:, 49:], o[:, [0, 1, 2, 10]]], -1)


def train(out, N=1800, n=192, T=25):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    e = World(
        n,
        kinds=[
            "hurdles",
            "hurdles",
            "blocks",
            "stairs",
            "hurdles",
            "blocks",
            "stairs",
            "hurdles",
            "stairs",
            "flat",
        ],
        seed=3,
    )
    e.level[:] = 0.1
    e.replay_min = 0.4
    teacher, net = PPO.load("trained/robust/policy.zip", device="cpu").policy, Student()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    o, h, t0, k = e.reset(), None, time.time(), 0
    for it in range(N):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * (1 - 0.93 * it / N)
        e.severity = min(1.0, it / 400)
        h0 = None if h is None else h.detach().clone()
        B, X, Y, M, D = [], [], [], [], []
        mix = max(0, 1 - it / 250)
        for _ in range(T):
            if k % EVERY == 0:
                seen = e.camera()
            k += 1
            b = e.body(o)
            with torch.no_grad():
                a, _, h = net(torch.from_numpy(b)[:, None], torch.from_numpy(seen)[:, None], h)
                y = teacher.predict(o, deterministic=True)[0]
            B.append(b)
            X.append(seen)
            Y.append(y)
            M.append(truth(o))
            go = (
                np.where(e.rng.random((n, 1)) < mix, y, a[:, 0].numpy())
                + e.rng.normal(size=(n, 12)) * 0.05
            )
            o, _, d, _ = e.step(go)
            D.append(d.copy())
            if d.any():
                i = np.flatnonzero(d)
                h[:, torch.from_numpy(i)] = 0
                seen = seen.copy()
                seen[i] = e.camera(who=i)
        B, X, Y, M = (torch.from_numpy(np.stack(v, 1).astype(np.float32)) for v in (B, X, Y, M))
        D = np.stack(D, 1)
        for _ in range(2):
            hh, As, Ms, s = h0, [], [], 0
            for cut in [*sorted(set(np.flatnonzero(D.any(0)) + 1) - {T}), T]:
                a, m, hh = net(B[:, s:cut], X[:, s:cut], hh)
                As.append(a)
                Ms.append(m)
                hh = hh * torch.from_numpy(~D[:, cut - 1]).float()[None, :, None]
                s = cut
            loss = ((torch.cat(As, 1) - Y) ** 2).mean() + 0.3 * ((torch.cat(Ms, 1) - M) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if it % 100 == 99:
            e.stats = e.stats[-500:]
            print(
                f"{it + 1}/{N} {time.time() - t0:.0f}s loss {loss.item():.3f} level {e.level.mean():.2f} finished {100 * np.mean([s[2] for s in e.stats] or [0]):.0f}%",
                flush=True,
            )
            torch.save(net.state_dict(), out)
    torch.save(net.state_dict(), out)


def load(path="trained/skills/sensors.pt"):
    net = Student()
    net.load_state_dict(torch.load(path))
    return net


def test(net, kind, level, n=200, covered=False, severity=1.0, seed=4321):
    """-> percent finished, average error of its own speed estimate in m/s. net may also be the Part
    1 brain, fed the same real senses."""
    e = World(n, kinds=[kind], level=level, seed=seed, max_seconds=30)
    e.severity = severity
    o = e.reset()
    h, k, first, err = None, 0, {}, []
    while len(first) < n:
        if k % EVERY == 0:
            seen = e.camera(covered)
        k += 1
        b = e.body(o)
        if isinstance(net, nn.Module):
            with torch.no_grad():
                a, g, h = net(torch.from_numpy(b)[:, None], torch.from_numpy(seen)[:, None], h)
            a = a[:, 0].numpy()
            err.append(np.abs(g[:, 0, 48].numpy() - o[:, 0]) / 2)
        else:
            q = np.zeros_like(o)
            q[:, KEEP] = b
            a = net.predict(q, deterministic=True)[0]  # unknown senses read zero
        o, _, d, _ = e.step(a)
        for i, s in zip(np.flatnonzero(d), e.stats[-d.sum() :] if d.any() else []):
            first.setdefault(i, s)
        if d.any():
            i = np.flatnonzero(d)
            seen = seen.copy()
            seen[i] = e.camera(covered, i)
        if d.any() and h is not None:
            h[:, torch.from_numpy(i)] = 0
    return round(100 * np.mean([s[2] for s in first.values()])), round(
        float(np.mean(err[25:])), 3
    ) if err else None


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2] if len(sys.argv) > 2 else "my_sensors.pt")
    else:
        torch.set_num_threads(1)
        net = load(*sys.argv[2:3])
        part1 = PPO.load("trained/policy.zip", device="cpu")
        out = {}
        for k in ("hurdles", "blocks", "stairs"):
            for l in (0.5, 0.75, 1.0):
                a, err = test(net, k, l)
                out[f"{k} {l * 100:.0f}%"] = r = dict(
                    sensors_only=a,
                    camera_covered=test(net, k, l, covered=True)[0],
                    part1_brain_same_senses=test(part1, k, l)[0],
                    speed_error=err,
                )
                print(k, l, r, flush=True)
        if len(sys.argv) < 3:
            json.dump(out, open("trained/skills/sensors.json", "w"), indent=1)
