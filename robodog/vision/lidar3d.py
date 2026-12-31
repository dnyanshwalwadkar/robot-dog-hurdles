"""3D LiDAR: build a height map of stairs, blocks and hurdles while walking, and walk by that map.

The Part 1 brain needs the ground height around its feet. The simulator used to hand it over. Here
the robot measures it instead: a spinning
laser on its chin (like the L1 on a real Go2) gives about 11,000 points a second, and they are
merged into a map of 4 cm squares.

  python -m robodog.vision.lidar3d test
      walk by its own map, compared with being told the answer
  python -m robodog.vision.lidar3d map out.png         draw the map it built of one course"""

import json
import sys

import numpy as np

from robodog.core import courses
from robodog.core.env import DogEnv
from robodog.core.senses import SCAN_X, SCAN_Y, quat_rotmat

CELL, X0, Y0, NX, NY = 0.04, -1.6, -1.6, 360, 80  # the map: 14 x 3.2 m
SPOT = np.array([0.30, 0, 0.02])
RINGS, STEPS, FAR = 24, 48, 3.5
_e, _a = np.meshgrid(
    np.radians(np.linspace(-82, 8, RINGS)), np.radians(np.linspace(-110, 110, STEPS)), indexing="ij"
)
RAY = np.stack([np.cos(_e) * np.cos(_a), np.cos(_e) * np.sin(_a), np.sin(_e)], -1).reshape(-1, 3)


def points(qpos, packed, r, noise=0.015):
    """One turn of the laser: hit points in the robot's own frame, and which rays hit something.
    qpos (E,19), packed (E,N,5)"""
    R = quat_rotmat(qpos[:, 3:7])
    o = qpos[:, :3] + R @ SPOT
    spin = r.uniform(0, np.radians(4.6))
    c, s = np.cos(spin), np.sin(spin)
    ray = RAY @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
    d = np.einsum("nij,kj->nki", R, ray)
    d = np.where(np.abs(d) < 1e-6, 1e-6, d)
    t = np.where(d[..., 2] < 0, -o[:, None, 2] / d[..., 2], 99.0)
    B = packed[:, :, :5]
    use = (np.abs(B[..., 0] - o[:, :1]) < FAR + 1.5).any(0)
    B = B[:, use]
    if B.shape[1]:
        lo = np.stack([B[..., 0] - B[..., 2], B[..., 1] - B[..., 3], 0 * B[..., 0] - 1], -1)
        hi = np.stack([B[..., 0] + B[..., 2], B[..., 1] + B[..., 3], B[..., 4]], -1)
        a = (lo[:, None] - o[:, None, None]) / d[:, :, None]
        b = (hi[:, None] - o[:, None, None]) / d[:, :, None]
        n, f = np.minimum(a, b).max(-1), np.maximum(a, b).min(-1)
        t = np.minimum(t, np.where((f > n) & (n > 0), n, 99.0).min(-1))
    hit = (t < FAR) & (r.random(t.shape) > 0.02)
    t = t + r.normal(0, noise, t.shape)
    return SPOT + ray[None] * t[..., None], hit


class HeightMap:
    """One height per square, for E robots at once. Every new point is averaged in, and a surprise
    (something higher or lower) wins after a few looks."""

    def __init__(self, n):
        self.h = np.zeros((n, NX, NY))
        self.w = np.zeros((n, NX, NY))

    def clear(self, i):
        self.h[i] = 0
        self.w[i] = 0

    def add(self, pose, R, pts, hit):
        """pose: where the robot believes it is, (E,3). R: its tilt and heading, from the gyro"""
        for e in range(len(pose)):
            p = pts[e][hit[e]] @ R[e].T + pose[e]
            i, j = (
                np.floor((p[:, 0] - X0) / CELL).astype(int),
                np.floor((p[:, 1] - Y0) / CELL).astype(int),
            )
            k = (i >= 0) & (j >= 0) & (i < NX) & (j < NY) & (p[:, 2] < 1.2) & (p[:, 2] > -0.3)
            q, z = i[k] * NY + j[k], p[k, 2]
            if not len(q):
                continue
            o = np.lexsort((z, q))
            q, z = q[o], z[o]
            last = np.r_[q[1:] != q[:-1], True]
            u = q[last]
            same = np.repeat(np.flatnonzero(last), np.diff(np.r_[-1, np.flatnonzero(last)]))
            near = z > z[same] - 0.04
            cnt = np.bincount(q[near], minlength=NX * NY)[u]
            m = (
                np.bincount(q[near], z[near], minlength=NX * NY)[u] / cnt
            )  # the top surface in each square, not its sides
            h, w = self.h[e].reshape(-1), self.w[e].reshape(-1)
            d = m - h[u]
            new = w[u] == 0
            ok = np.abs(d) < 0.05
            up = d >= 0.05
            g = np.where(new, 1.0, np.where(ok, cnt / (cnt + w[u]), np.where(up, 0.7, 0.15)))
            h[u] += g * d
            w[u] = np.where(
                new, cnt, np.where(ok, np.minimum(w[u] + cnt, 12), np.maximum(w[u] * 0.6, 1))
            )

    def read(self, x, y):
        """Heights at (E,K) points. A square it has never seen takes the nearest one it has, looking
        back towards the robot."""
        i, j = (
            np.clip(np.floor((x - X0) / CELL).astype(int), 0, NX - 1),
            np.clip(np.floor((y - Y0) / CELL).astype(int), 0, NY - 1),
        )
        e = np.arange(len(x))[:, None]
        h, w = self.h[e, i, j], self.w[e, i, j]
        for back in range(1, 9):
            miss = w == 0
            a = np.maximum(i - back, 0)
            h, w = np.where(miss, self.h[e, a, j], h), np.where(miss, self.w[e, a, j], w)
        return h


class Mapper:
    """Odometry that drifts, a laser at 10 turns a second, and the map. seen() replaces the
    simulator's ground heights in the brain's input."""

    def __init__(self, n, seed=0):
        self.r = np.random.default_rng(seed)
        self.map = HeightMap(n)
        self.p = np.zeros((n, 3))
        self.scale = 1 + self.r.uniform(-0.04, 0.04, (n, 2))
        self.k = 0
        self.last = None
        self.err = []

    def reset(self, i, q):
        self.map.clear(i)
        self.p[i] = q[:3]
        self.last[i] = q[:3]

    def seen(self, e, o):
        q = e.qpos
        self.last = q[:, :3].copy() if self.last is None else self.last
        if self.k == 0:
            self.p[:] = q[:, :3]
        d = q[:, :3] - self.last
        self.last = q[:, :3].copy()
        self.p[:, :2] += d[:, :2] * self.scale
        self.p[:, 2] += d[:, 2] + self.r.normal(0, 0.0006, len(q))
        R = quat_rotmat(q[:, 3:7])
        if self.k % 5 == 0:
            self.map.add(self.p, R, *points(q, e.packed, self.r))
        self.k += 1
        yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
        c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        h = self.map.read(
            self.p[:, :1] + c * SCAN_X - s * SCAN_Y, self.p[:, 1:2] + s * SCAN_X + c * SCAN_Y
        )
        o = o.copy()
        true = o[:, 49:97].copy()
        o[:, 49:97] = np.clip(self.p[:, 2:3] - 0.30 - h, -1, 1) * 5
        self.err.append(np.abs(o[:, 49:97] - true).mean() / 5)
        return o


def walk(act, kind, level, n=60, how="map", seed=2024):
    """how: map (its own), told (the simulator's answer), blind (it assumes flat ground). -> percent
    finished, average height error in cm"""
    e = DogEnv(n, kinds=[kind], level=level, seed=seed, max_seconds=22)
    o = e.reset()
    m = Mapper(n, seed)
    first = {}
    while len(first) < n:
        if how == "map":
            o = m.seen(e, o)
        if how == "blind":
            o = o.copy()
            o[:, 49:97] = np.clip(np.minimum(e.qpos[:, 2:3], 0.27) - 0.30, -1, 1) * 5
        o, _, d, _ = e.step(act(o))
        for i, s in zip(np.flatnonzero(d), e.stats[-int(d.sum()) :] if d.any() else []):
            first.setdefault(int(i), s)
            m.last is not None and m.reset(i, e.qpos[i])
    return round(100 * float(np.mean([s[2] for s in first.values()]))), round(
        100 * float(np.mean(m.err)), 1
    ) if m.err else None


def draw(out, act, kind="mixed", seed=5):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e = DogEnv(1, kinds=[kind], level=1.0, seed=seed, max_seconds=30)
    o = e.reset()
    m = Mapper(1, seed)
    while True:
        o = m.seen(e, o)
        q = e.qpos.copy()
        keep, true = m.map.h[0].copy(), e.packed.copy()
        w = m.map.w[0].copy()
        o, _, d, _ = e.step(act(o))
        if d[0]:
            break
    far = min(NX, int((q[0, 0] + 1.5 - X0) / CELL))
    x, y = X0 + CELL * (np.arange(NX) + 0.5), Y0 + CELL * (np.arange(NY) + 0.5)
    T = courses.height_at(
        true, *(v.reshape(1, -1) for v in np.meshgrid(x, y, indexing="ij"))
    ).reshape(NX, NY)
    H = np.where(w > 0, keep, np.nan)
    lane = np.abs(y) < 0.85
    fig, (top, ax) = plt.subplots(
        2, 1, figsize=(12, 6), height_ratios=(1, 1.5), layout="constrained"
    )
    im = top.imshow(
        H[:far][:, lane].T,
        origin="lower",
        extent=(x[0], x[far - 1], -0.85, 0.85),
        cmap="Blues",
        vmin=0,
        vmax=0.55,
        aspect="auto",
    )
    top.set_facecolor("#f0efec")
    top.set_ylabel("metres sideways")
    top.set_title("The height map from above. Darker is higher", loc="left")
    fig.colorbar(im, ax=top, label="metres", pad=0.01)
    c = NY // 2
    ax.fill_between(x[:far], 0, T[:far, c], color="#d9d9d9", label="True ground")
    ax.plot(x[:far], H[:far, c], color="#257de0", lw=1.6, label="What the robot measured")
    ax.set_xlabel("metres along the course")
    ax.set_ylabel("height, metres")
    ax.legend(frameon=False, loc="upper left")
    [ax.spines[k].set_visible(False) for k in ("top", "right")]
    ok = (w > 0)[:far][:, lane]
    er = np.abs(H - T)[:far][:, lane][ok]
    ax.set_title(
        f"Down the middle. Half of all squares are within {100 * np.median(er):.1f} cm", loc="left"
    )
    ax.set_xlim(x[0], x[far - 1])
    fig.savefig(out, dpi=120)
    print("median error cm", 100 * np.median(er), "finished", e.stats[-1][2])


if __name__ == "__main__":
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    b = PPO.load("trained/policy.zip", device="cpu")
    act = lambda o: b.predict(o, deterministic=True)[0]
    if sys.argv[1] == "map":
        draw(sys.argv[2], act)
    else:
        out = {}
        for kind, name in (
            ("hurdles", "Hurdles, 16 cm"),
            ("blocks", "Uneven blocks, 14 cm"),
            ("stairs", "Stairs, 13 cm"),
        ):
            r = {h: walk(act, kind, 1.0, how=h) for h in ("told", "map", "blind")}
            out[name] = dict(
                told=r["told"][0], own_map=r["map"][0], blind=r["blind"][0], error_cm=r["map"][1]
            )
            print(name, out[name], flush=True)
        json.dump(out, open("trained/vision/lidar3d.json", "w"), indent=1)
