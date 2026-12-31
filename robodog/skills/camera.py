"""Skill 11: walk by sight. The robot loses its perfect ground map and gets a small depth camera on
its head instead.

The Part 1 walker (which knows the ground exactly) acts as teacher. The student sees only the camera
picture and its own joints,
and has a memory, because the ground under its back feet has already left the picture.

  python -m robodog.skills.camera train [out.pt]      python -m robodog.skills.camera test [file.pt]
"""

import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from torch import nn

from robodog.core.env import DogEnv, quat_rotmat

W, H, FAR, EVERY = 16, 12, 2.0, 5  # 16 x 12 pixels, sees 2 m, 10 pictures a second
SPOT, TILT = np.array([0.32, 0, 0.04]), np.radians(32)  # on the head, looking down 32 degrees
_u, _v = np.meshgrid(
    np.tan(np.radians(35)) * np.linspace(-1, 1, W), np.tan(np.radians(29)) * np.linspace(-1, 1, H)
)
_d = np.stack([np.ones_like(_u), -_u, -_v], -1).reshape(-1, 3)
_c, _s = np.cos(TILT), np.sin(TILT)
RAY = _d @ np.array(
    [[_c, 0, -_s], [0, 1, 0], [_s, 0, _c]]
)  # one direction per pixel, in the robot's frame


def photo(qpos, packed, RAY=RAY):
    """Depth picture for every robot: distance along each ray to the ground or a box. (E, H*W), 0 =
    touching, 1 = far."""
    R = quat_rotmat(qpos[:, 3:7])
    o = qpos[:, :3] + R @ SPOT
    d = np.einsum("nij,kj->nki", R, RAY)
    d = np.where(np.abs(d) < 1e-6, 1e-6, d)
    ground = np.where(d[..., 2] < 0, -o[:, None, 2] / d[..., 2], FAR * 9)
    B = packed[:, :, :5]
    use = (np.abs(B[..., 0] - o[:, :1]) < 3.5).any(0)
    B = B[:, use]
    if B.shape[1]:
        lo = np.stack(
            [B[..., 0] - B[..., 2], B[..., 1] - B[..., 3], np.zeros_like(B[..., 0]) - 1], -1
        )
        hi = np.stack([B[..., 0] + B[..., 2], B[..., 1] + B[..., 3], B[..., 4]], -1)
        t1 = (lo[:, None] - o[:, None, None]) / d[:, :, None]
        t2 = (hi[:, None] - o[:, None, None]) / d[:, :, None]
        a, b = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
        ground = np.minimum(ground, np.where((b > a) & (b > 0), np.maximum(a, 0), FAR * 9).min(-1))
    return (np.clip(ground, 0, FAR) / FAR).astype(np.float32)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.eye = nn.Sequential(nn.Linear(W * H, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU())
        self.memory = nn.GRU(64 + 49, 192, batch_first=True)
        self.act = nn.Sequential(nn.Linear(192 + 49, 128), nn.ELU(), nn.Linear(128, 12))
        self.map = nn.Linear(192, 48)

    def forward(self, body, pic, h=None):  # (E, T, ...)
        m, h = self.memory(torch.cat([self.eye(1 - pic), body], -1), h)
        return self.act(torch.cat([m, body], -1)), self.map(m), h


def train(out):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    n, T = 192, 25
    e = DogEnv(n, kinds=["hurdles", "blocks", "stairs"] * 3 + ["flat"], seed=3)
    e.level[:] = 0.1
    e.replay_min = 0.3
    teacher, net = PPO.load("trained/policy.zip", device="cpu").policy, Student()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    o, pic, h, t0, N = e.reset(), None, None, time.time(), 1500
    pic = photo(e.qpos, e.packed)
    k = 0
    for it in range(N):
        for g in opt.param_groups:
            g["lr"] = 1e-3 * (1 - 0.9 * it / N)
        h0 = None if h is None else h.detach().clone()
        B, X, Y, M, D = [], [], [], [], []
        mix = max(0, 1 - it / 250)  # the teacher drives at first, then the student drives itself
        for _ in range(T):
            if k % EVERY == 0:
                pic = photo(e.qpos, e.packed)
                seen = np.clip(pic + e.rng.normal(size=pic.shape) * 0.01, 0, 1).astype(np.float32)
            k += 1
            b = o[:, :49].copy()
            with torch.no_grad():
                a, _, h = net(torch.from_numpy(b)[:, None], torch.from_numpy(seen)[:, None], h)
                y = teacher.predict(o, deterministic=True)[0]
            B.append(b)
            X.append(seen)
            Y.append(y)
            M.append(o[:, 49:].copy())
            go = (
                np.where(e.rng.random((n, 1)) < mix, y, a[:, 0].numpy())
                + e.rng.normal(size=(n, 12)) * 0.08
            )
            o, _, d, _ = e.step(go)
            D.append(d.copy())
            if d.any():
                h[:, torch.from_numpy(np.flatnonzero(d))] = 0
                k = 0
        B, X, Y, M = (torch.from_numpy(np.stack(v, 1).astype(np.float32)) for v in (B, X, Y, M))
        D = np.stack(D, 1)
        for _ in range(2):  # learn from the last half second, resetting memory where a run ended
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


def test(net, kind, level, n=100, blind=False, seed=4321):
    e = DogEnv(n, kinds=[kind], level=level, seed=seed, max_seconds=30)
    o = e.reset()
    h, k, first = None, 0, {}
    while len(first) < n:
        if k % EVERY == 0:
            pic = photo(e.qpos, e.packed)
            pic = flat_view(e) if blind else pic
        k += 1
        with torch.no_grad():
            a, _, h = net(
                torch.from_numpy(o[:, :49].copy())[:, None], torch.from_numpy(pic)[:, None], h
            )
        o, _, d, _ = e.step(a[:, 0].numpy())
        for i, s in zip(np.flatnonzero(d), e.stats[-d.sum() :] if d.any() else []):
            first.setdefault(i, s)
        if d.any():
            h[:, torch.from_numpy(np.flatnonzero(d))] = 0
    return sum(s[2] for s in first.values())


def flat_view(e):
    p = e.packed.copy()
    p[..., 0] = -100
    return photo(e.qpos, p)  # a camera that shows only empty floor


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2] if len(sys.argv) > 2 else "my_camera.pt")
    else:
        net = Student()
        net.load_state_dict(
            torch.load(sys.argv[2] if len(sys.argv) > 2 else "trained/skills/camera.pt")
        )
        for k in ("hurdles", "blocks", "stairs"):
            for l in (0.5, 1.0):
                print(
                    f"{k} at {l * 100:.0f}% height: camera {test(net, k, l)}/100   camera covered {test(net, k, l, blind=True)}/100",
                    flush=True,
                )
